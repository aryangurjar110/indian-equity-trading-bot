"""Reproducible Python vs Rust (PyO3 `apexquant_rs`) Performance & Parity Benchmark.

Measures real wall-clock timings (best-of-repeats median after warmup) and Python-heap
allocations via `tracemalloc` across ApexQuant's three identified bottleneck domains:
  1. Backtesting Engine (sensitivity loops + multi-asset EMA parameter grids)
  2. High-Volume Data Processing & Feature Engineering (100k OHLCV bars)
  3. Portfolio Calculations & NSE Statutory Cost Accounting (100k equity points + 10k trades)

Note on memory metrics: `tracemalloc` instruments Python-heap allocations only; native Rust
allocations inside `apexquant_rs` do not show in Python heap metrics unless returned as PyObjects.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
import tracemalloc
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT / "src"), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from apexquant._rust_backend import HAS_RUST_BACKEND, RUST_BACKEND_VERSION
from apexquant.backtesting import VectorizedPortfolioEngine
from apexquant.data.validation.auditor import audit_ohlcv_dataframe
from apexquant.features.feature_registry import FeatureRegistry
from indian_equity_agent.backtest import BacktestEngine
from indian_equity_agent.backtest.metrics import calculate_performance_metrics
from indian_equity_agent.indicators.price_action import extract_features
from indian_equity_agent.market_data.calendar import IST
from indian_equity_agent.market_data.mock_live_source import MockMarketDataSource
from indian_equity_agent.strategies.trend_following import TrendFollowingStrategy


def _bench(fn: Callable[[], Any], repeats: int = 3) -> Tuple[Any, float, float]:
    # Warmup run to stabilize imports / CPU caches
    last_res = fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        last_res = fn()
        times.append(time.perf_counter() - t0)
    tracemalloc.start()
    last_res = fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return last_res, round(statistics.median(times), 5), round(peak / (1024 * 1024), 3)


def run_rust_vs_python_benchmarks() -> Dict[str, Any]:
    if not HAS_RUST_BACKEND:
        raise RuntimeError("apexquant_rs must be compiled and installed before running Rust benchmarks.")

    rng = np.random.default_rng(42)

    # Dataset A: 100,000 OHLCV bars (high-volume feature & validation benchmark)
    n_hv = 100_000
    dates_hv = pd.date_range("2015-01-01", periods=n_hv, freq="h", tz=IST)
    close_hv = 1500.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.01, n_hv)))
    open_hv = close_hv * 0.999
    high_hv = np.maximum(open_hv, close_hv) * 1.008
    low_hv = np.minimum(open_hv, close_hv) * 0.992
    vol_hv = rng.integers(10_000, 500_000, n_hv).astype(float)
    df_hv = pd.DataFrame(
        {"open": open_hv, "high": high_hv, "low": low_hv, "close": close_hv, "volume": vol_hv},
        index=dates_hv,
    )

    # Dataset B: Multi-asset (5,000 bars x 50 symbols) for vectorized parameter sweeps
    px_mat = pd.DataFrame(
        {f"SYM{i:02d}.NS": 1000.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.015, 5000))) for i in range(50)},
        index=pd.date_range("2006-01-01", periods=5000, freq="B", tz=IST),
    )
    w_mat = pd.DataFrame(rng.uniform(0.0, 0.04, size=px_mat.shape), columns=px_mat.columns, index=px_mat.index)

    # Dataset C: 1,000 daily bars for chronological backtest sensitivity sweeps
    bars_1k = MockMarketDataSource(seed=42).get_historical_bars(
        "RELIANCE",
        start_date=IST.localize(datetime(2023, 1, 1)),
        end_date=IST.localize(datetime(2026, 12, 1)),
        interval="1d",
    )

    # Dataset D: 100,000-point equity & benchmark curves + 10,000 trades
    eq_100k = (500_000.0 * np.cumprod(1.0 + rng.normal(0.0002, 0.01, n_hv))).tolist()
    bm_100k = (500_000.0 * np.cumprod(1.0 + rng.normal(0.0001, 0.011, n_hv))).tolist()
    trades_10k = [{"net_pnl": float(x), "total_charges": 48.5, "turnover": 35000.0} for x in rng.normal(80.0, 450.0, 10_000)]

    report: Dict[str, Any] = {
        "hardware": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "rust_extension_version": RUST_BACKEND_VERSION,
        },
        "benchmarks": {},
    }

    # 1. BacktestEngine 6-tier cost sensitivity sweep (1k bars x 6 configs)
    strat = TrendFollowingStrategy()

    def _bt_sens(use_rust: bool):
        outs = []
        for slp in (0.0002, 0.0005, 0.0010):
            for cm in (1.0, 1.5):
                outs.append(
                    BacktestEngine(
                        strategy=strat,
                        initial_capital=500000.0,
                        slippage_pct=slp,
                        cost_multiplier=cm,
                        use_rust=use_rust,
                    ).run("RELIANCE", bars_1k)
                )
        return outs

    py_sens, py_bt_s, py_bt_mb = _bench(lambda: _bt_sens(False), repeats=3)
    rs_sens, rs_bt_s, rs_bt_mb = _bench(lambda: _bt_sens(True), repeats=3)
    bt_max_diff = max(abs(a["final_capital"] - b["final_capital"]) for a, b in zip(py_sens, rs_sens, strict=True))
    report["benchmarks"]["backtest_6x_sensitivity_1k_bars"] = {
        "python_s": py_bt_s,
        "python_heap_mb": py_bt_mb,
        "rust_s": rs_bt_s,
        "rust_heap_mb": rs_bt_mb,
        "speedup_x": round(py_bt_s / max(1e-6, rs_bt_s), 2),
        "max_final_capital_diff_inr": round(bt_max_diff, 4),
    }

    # 2. Vectorized EMA Crossover Grid (32 pairs x 50 assets x 5,000 bars = 8M asset-bars)
    fw, sw = [5, 10, 15, 20, 30], [20, 30, 40, 60, 100, 150, 200]
    vec_py = VectorizedPortfolioEngine(use_rust=False)
    vec_rs = VectorizedPortfolioEngine(use_rust=True)
    py_grid, py_g_s, py_g_mb = _bench(lambda: vec_py.run_ema_crossover_grid(px_mat, fw, sw), repeats=3)
    rs_grid, rs_g_s, rs_g_mb = _bench(lambda: vec_rs.run_ema_crossover_grid(px_mat, fw, sw), repeats=3)
    g_max_diff = max(abs(a["return_pct"] - b["return_pct"]) for a, b in zip(py_grid, rs_grid, strict=True))
    report["benchmarks"]["vectorized_ema_grid_32x50x5000"] = {
        "python_s": py_g_s,
        "python_heap_mb": py_g_mb,
        "rust_s": rs_g_s,
        "rust_heap_mb": rs_g_mb,
        "speedup_x": round(py_g_s / max(1e-6, rs_g_s), 2),
        "max_return_pct_diff": round(g_max_diff, 6),
    }

    # 3. High-Volume Indicator Extraction (`extract_features`, 22 columns x 100k bars)
    py_ext, py_ext_s, py_ext_mb = _bench(lambda: extract_features(df_hv, use_rust=False), repeats=3)
    rs_ext, rs_ext_s, rs_ext_mb = _bench(lambda: extract_features(df_hv, use_rust=True), repeats=3)
    ext_diff = float(np.nanmax(np.abs(py_ext["supertrend"].to_numpy() - rs_ext["supertrend"].to_numpy())))
    report["benchmarks"]["extract_features_22cols_100k"] = {
        "python_s": py_ext_s,
        "python_heap_mb": py_ext_mb,
        "rust_s": rs_ext_s,
        "rust_heap_mb": rs_ext_mb,
        "speedup_x": round(py_ext_s / max(1e-6, rs_ext_s), 2),
        "max_supertrend_diff": round(ext_diff, 8),
    }

    # 4. FeatureRegistry Causal Market Features (16 columns x 100k bars)
    reg_py = FeatureRegistry(use_rust=False)
    reg_rs = FeatureRegistry(use_rust=True)
    py_reg, py_r_s, py_r_mb = _bench(lambda: reg_py.compute_market_features(df_hv), repeats=3)
    rs_reg, rs_r_s, rs_r_mb = _bench(lambda: reg_rs.compute_market_features(df_hv), repeats=3)
    reg_diff = float(np.nanmax(np.abs(py_reg["realized_vol_20"].to_numpy() - rs_reg["realized_vol_20"].to_numpy())))
    report["benchmarks"]["feature_registry_16cols_100k"] = {
        "python_s": py_r_s,
        "python_heap_mb": py_r_mb,
        "rust_s": rs_r_s,
        "rust_heap_mb": rs_r_mb,
        "speedup_x": round(py_r_s / max(1e-6, rs_r_s), 2),
        "max_realized_vol_diff": round(reg_diff, 10),
    }

    # 5. OHLCV Data Validation Auditor (100k rows)
    py_aud, py_a_s, py_a_mb = _bench(lambda: audit_ohlcv_dataframe("RELIANCE.NS", df_hv, "bench", "v1", use_rust=False), repeats=3)
    rs_aud, rs_a_s, rs_a_mb = _bench(lambda: audit_ohlcv_dataframe("RELIANCE.NS", df_hv, "bench", "v1", use_rust=True), repeats=3)
    report["benchmarks"]["ohlcv_audit_100k"] = {
        "python_s": py_a_s,
        "python_heap_mb": py_a_mb,
        "rust_s": rs_a_s,
        "rust_heap_mb": rs_a_mb,
        "speedup_x": round(py_a_s / max(1e-6, rs_a_s), 2),
        "row_count_match": py_aud[1].row_count == rs_aud[1].row_count,
    }

    # 6. Portfolio Performance Metrics (100k equity points + 10k trades)
    py_pm, py_pm_s, py_pm_mb = _bench(
        lambda: calculate_performance_metrics(eq_100k, trades_10k, benchmark_curve=bm_100k, use_rust=False), repeats=3
    )
    rs_pm, rs_pm_s, rs_pm_mb = _bench(
        lambda: calculate_performance_metrics(eq_100k, trades_10k, benchmark_curve=bm_100k, use_rust=True), repeats=3
    )
    report["benchmarks"]["portfolio_metrics_100k_10k_trades"] = {
        "python_s": py_pm_s,
        "python_heap_mb": py_pm_mb,
        "rust_s": rs_pm_s,
        "rust_heap_mb": rs_pm_mb,
        "speedup_x": round(py_pm_s / max(1e-6, rs_pm_s), 2),
        "sharpe_diff": abs(py_pm["sharpe_ratio"] - rs_pm["sharpe_ratio"]),
    }

    # 7. Vectorized Weight Simulation Matrix (5,000 x 50 weights)
    py_sw, py_sw_s, py_sw_mb = _bench(lambda: vec_py.simulate_weights(px_mat, w_mat), repeats=3)
    rs_sw, rs_sw_s, rs_sw_mb = _bench(lambda: vec_rs.simulate_weights(px_mat, w_mat), repeats=3)
    report["benchmarks"]["simulate_weights_5000x50"] = {
        "python_s": py_sw_s,
        "python_heap_mb": py_sw_mb,
        "rust_s": rs_sw_s,
        "rust_heap_mb": rs_sw_mb,
        "speedup_x": round(py_sw_s / max(1e-6, rs_sw_s), 2),
        "max_equity_diff_inr": round(float(np.max(np.abs(np.asarray(py_sw["equity_curve"]) - np.asarray(rs_sw["equity_curve"])))), 6),
    }

    return report


if __name__ == "__main__":
    print(json.dumps(run_rust_vs_python_benchmarks(), indent=2))
