"""Reproducible ApexQuant V2 Performance Benchmark Suite.

Compares Pandas vs Polars vs NumPy feature pipelines, DuckDB vs SQLite SQL
aggregations, and VectorizedPortfolioEngine parameter grids vs BacktestEngine loops.
Reports hardware metadata, elapsed time, and tracemalloc peak allocations honestly.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
import tracemalloc
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT / "src"), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from apexquant.backtesting import VectorizedPortfolioEngine
from apexquant.core.schemas import Bar
from apexquant.data import AnalyticalDatasetStore
from indian_equity_agent.backtest import BacktestEngine
from indian_equity_agent.market_data.calendar import IST
from indian_equity_agent.strategies.trend_following import TrendFollowingStrategy


def _measure(fn) -> tuple[Any, float, float]:
    tracemalloc.start()
    t0 = time.perf_counter()
    res = fn()
    dt = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return res, round(dt, 4), round(peak / (1024 * 1024), 2)


def _generate_multi_asset_panel(n_bars: int = 5000, n_symbols: int = 10, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_bars, freq="B", tz=IST)
    frames: List[pd.DataFrame] = []
    for s_idx in range(n_symbols):
        sym = f"SYM{s_idx:02d}.NS"
        rets = rng.normal(0.0002, 0.015, n_bars)
        close = 1000.0 * np.exp(np.cumsum(rets))
        vol = rng.integers(10000, 500000, n_bars)
        frames.append(
            pd.DataFrame({
                "timestamp": dates,
                "symbol": sym,
                "open": close * 0.999,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": vol,
            })
        )
    return pd.concat(frames, ignore_index=True)


def run_all_benchmarks() -> Dict[str, Any]:
    panel = _generate_multi_asset_panel(n_bars=5000, n_symbols=10, seed=42)
    report: Dict[str, Any] = {
        "hardware": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
        },
        "dataset": {
            "total_rows": len(panel),
            "symbols": 10,
            "bars_per_symbol": 5000,
        },
        "benchmarks": {},
    }

    # 1. Pandas vs Polars vs NumPy rolling momentum/volatility
    def _bench_pandas():
        g = panel.sort_values(["symbol", "timestamp"])
        r = g.groupby("symbol")["close"].pct_change(1)
        vol = g.groupby("symbol")["close"].transform(lambda s: np.log(s / s.shift(1)).rolling(20).std())
        return float(r.notna().sum() + vol.notna().sum())

    _, pd_s, pd_mb = _measure(_bench_pandas)

    import polars as pl
    pl_df = pl.from_pandas(panel)

    def _bench_polars():
        res = pl_df.sort(["symbol", "timestamp"]).with_columns([
            (pl.col("close") / pl.col("close").shift(1).over("symbol") - 1.0).alias("ret_1"),
            (pl.col("close").log().diff().over("symbol").rolling_std(window_size=20).over("symbol")).alias("vol_20"),
        ])
        return res.height

    _, pl_s, pl_mb = _measure(_bench_polars)

    close_mat = panel.pivot(index="timestamp", columns="symbol", values="close").sort_index().to_numpy()

    def _bench_numpy():
        log_r = np.diff(np.log(close_mat), axis=0)
        return float(np.std(log_r[-20:, :], axis=0).mean())

    _, np_s, np_mb = _measure(_bench_numpy)
    report["benchmarks"]["rolling_features_50k_rows"] = {
        "pandas": {"elapsed_s": pd_s, "peak_mem_mb": pd_mb},
        "polars": {"elapsed_s": pl_s, "peak_mem_mb": pl_mb},
        "numpy_matrix": {"elapsed_s": np_s, "peak_mem_mb": np_mb},
    }

    # 2. DuckDB vs SQLite SQL Aggregation over 50k rows
    import sqlite3

    import duckdb

    def _bench_duckdb():
        con = duckdb.connect(":memory:")
        try:
            con.register("panel", panel)
            return con.execute("SELECT symbol, COUNT(*) AS n, AVG(close) AS avg_c, SUM(volume) AS tot_v FROM panel GROUP BY symbol").df()
        finally:
            con.close()

    def _bench_sqlite():
        with sqlite3.connect(":memory:") as sq:
            panel.to_sql("panel", sq, index=False, if_exists="replace")
            return pd.read_sql_query(
                "SELECT symbol, COUNT(*) AS n, AVG(close) AS avg_c, SUM(volume) AS tot_v FROM panel GROUP BY symbol", sq
            )

    _, duck_s, duck_mb = _measure(_bench_duckdb)
    _, sq_s, sq_mb = _measure(_bench_sqlite)
    report["benchmarks"]["analytical_sql_50k_rows"] = {
        "duckdb": {"elapsed_s": duck_s, "peak_mem_mb": duck_mb},
        "sqlite_memory": {"elapsed_s": sq_s, "peak_mem_mb": sq_mb},
    }

    # 3. VectorizedPortfolioEngine 6-grid sweep vs 6 Event BacktestEngine runs on 600 bars
    rng = np.random.default_rng(7)
    n_bt = 600
    t_idx = [IST.localize(datetime(2024, 1, 1, 15, 30) + timedelta(days=i)) for i in range(n_bt)]
    px = 1000.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.015, n_bt)))
    bars = [
        Bar(
            symbol="RELIANCE.NS",
            timestamp=t_idx[i],
            open=float(px[i] * 0.999),
            high=float(px[i] * 1.01),
            low=float(px[i] * 0.99),
            close=float(px[i]),
            volume=500000,
        )
        for i in range(n_bt)
    ]
    px_df = pd.DataFrame({"RELIANCE.NS": px}, index=t_idx)

    def _bench_vectorized_grid():
        vec = VectorizedPortfolioEngine()
        return vec.run_ema_crossover_grid(px_df, fast_windows=[5, 10, 15], slow_windows=[20, 40, 60])

    def _bench_event_grid():
        outs = []
        for _idx in range(6):
            eng = BacktestEngine(strategy=TrendFollowingStrategy())
            outs.append(eng.run("RELIANCE.NS", bars))
        return outs

    _, vec_s, vec_mb = _measure(_bench_vectorized_grid)
    _, ev_s, ev_mb = _measure(_bench_event_grid)
    report["benchmarks"]["backtest_6_grid_600_bars"] = {
        "vectorized_matrix": {"elapsed_s": vec_s, "peak_mem_mb": vec_mb},
        "event_loop_6x": {"elapsed_s": ev_s, "peak_mem_mb": ev_mb},
        "measured_speedup_x": round(ev_s / max(1e-4, vec_s), 2),
    }

    # 4. Analytical store Parquet write & DuckDB direct read speed
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        store = AnalyticalDatasetStore(base_dir=Path(tmp))
        saved_info, pq_w_s, pq_w_mb = _measure(lambda: store.save_dataset("bench/panel_50k", panel, version="v1"))
        pq_path = saved_info["path"]
        _, pq_r_s, pq_r_mb = _measure(lambda: store.query_parquet_file(pq_path, sql_where="volume > 250000"))
    report["benchmarks"]["parquet_50k_io"] = {
        "write_parquet_s": pq_w_s,
        "write_peak_mb": pq_w_mb,
        "duckdb_filtered_scan_s": pq_r_s,
        "scan_peak_mb": pq_r_mb,
    }
    return report


if __name__ == "__main__":
    print(json.dumps(run_all_benchmarks(), indent=2))
