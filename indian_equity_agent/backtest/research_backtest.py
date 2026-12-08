"""Walk-Forward Evaluation, Purged/Embargoed CV Splits, Cost Sensitivity, and Regime Attribution."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..core.models import Bar
from ..regimes import MarketRegimeEngine
from ..strategies.base import BaseStrategy
from .engine import BacktestEngine


class ChronologicalSplitter:
    """Chronological train/validation/test and purged walk-forward split generators."""

    @staticmethod
    def train_val_test_split(
        n_rows: int,
        train_frac: float = 0.6,
        val_frac: float = 0.2,
        purge_gap: int = 5,
    ) -> Tuple[slice, slice, slice]:
        t1 = max(1, int(n_rows * train_frac))
        v0 = min(n_rows - 1, t1 + purge_gap)
        v1 = min(n_rows - 1, v0 + max(1, int(n_rows * val_frac)))
        te0 = min(n_rows, v1 + purge_gap)
        return slice(0, t1), slice(v0, v1), slice(te0, n_rows)

    @staticmethod
    def purged_walk_forward_splits(
        n_rows: int,
        n_folds: int = 4,
        train_min: int = 80,
        purge_gap: int = 5,
        embargo_gap: int = 5,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generates expanding walk-forward indices with purge & embargo intervals."""
        if n_rows <= train_min + purge_gap + n_folds:
            return []
        test_span = max(10, (n_rows - train_min - purge_gap) // n_folds)
        splits: List[Tuple[np.ndarray, np.ndarray]] = []
        for f in range(n_folds):
            test_start = train_min + f * test_span
            test_end = min(n_rows, test_start + test_span)
            train_end = max(0, test_start - purge_gap)
            if train_end < 20 or test_end <= test_start:
                continue
            train_idx = np.arange(0, train_end)
            test_idx = np.arange(test_start, test_end)
            splits.append((train_idx, test_idx))
        return splits


class BacktestResearchSuite:
    """Out-of-sample walk-forward, transaction cost sensitivity, and regime diagnostics."""

    def __init__(self, initial_capital: float = 500000.0):
        self.initial_capital = initial_capital

    def run_cost_and_slippage_sensitivity(
        self,
        strategy: BaseStrategy,
        symbol: str,
        bars: List[Bar],
        slippage_grid: Optional[List[float]] = None,
        cost_multipliers: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        """Evaluates robustness across realistic slippage and statutory fee multipliers."""
        slips = slippage_grid or [0.0002, 0.0005, 0.0010, 0.0020]
        mults = cost_multipliers or [1.0, 1.5, 2.0]
        rows: List[Dict[str, Any]] = []
        for slp in slips:
            for cm in mults:
                eng = BacktestEngine(
                    strategy=strategy,
                    initial_capital=self.initial_capital,
                    slippage_pct=slp,
                    cost_multiplier=cm,
                )
                res = eng.run(symbol=symbol, bars=bars)
                if "error" not in res:
                    rows.append({
                        "slippage_bps": round(slp * 10000, 1),
                        "cost_multiplier": cm,
                        "return_pct": res["return_pct"],
                        "net_profit": res["net_profit"],
                        "sharpe_ratio": res["sharpe_ratio"],
                        "max_drawdown_pct": res["max_drawdown_pct"],
                        "total_statutory_costs": res["total_statutory_costs"],
                    })
        return rows

    def run_walk_forward_oos(
        self,
        strategy: BaseStrategy,
        symbol: str,
        bars: List[Bar],
        n_windows: int = 3,
        warmup_bars: int = 50,
    ) -> Dict[str, Any]:
        """Runs non-overlapping chronological out-of-sample evaluation windows with prior history warmup."""
        n = len(bars)
        if n < warmup_bars + n_windows * 20:
            return {"error": "Insufficient bars for walk-forward window splitting."}

        oos_start = warmup_bars
        step = (n - oos_start) // n_windows
        windows: List[Dict[str, Any]] = []
        for w in range(n_windows):
            win_start = oos_start + w * step
            win_end = n if w == n_windows - 1 else min(n, win_start + step)
            hist_start = max(0, win_start - warmup_bars)
            slice_bars = bars[hist_start:win_end]
            eng = BacktestEngine(
                strategy=strategy,
                initial_capital=self.initial_capital,
                min_lookback=(win_start - hist_start),
            )
            res = eng.run(symbol=symbol, bars=slice_bars)
            if "error" not in res:
                windows.append({
                    "window_index": w + 1,
                    "start_date": bars[win_start].timestamp.isoformat(),
                    "end_date": bars[win_end - 1].timestamp.isoformat(),
                    "return_pct": res["return_pct"],
                    "benchmark_return_pct": res.get("benchmark_return_pct"),
                    "sharpe_ratio": res["sharpe_ratio"],
                    "max_drawdown_pct": res["max_drawdown_pct"],
                    "total_trades": res["total_trades"],
                })
        return {
            "symbol": symbol,
            "strategy_name": strategy.name,
            "windows": windows,
            "mean_oos_return_pct": round(float(np.mean([w["return_pct"] for w in windows])), 2) if windows else 0.0,
        }

    def analyze_regime_performance(
        self,
        symbol: str,
        bars: List[Bar],
        equity_curve: List[float],
        min_lookback: int = 50,
    ) -> Dict[str, Dict[str, Any]]:
        """Breaks down historical simulation bar returns across chronological regimes."""
        df = pd.DataFrame([b.model_dump() for b in bars]).set_index("timestamp")
        reg_engine = MarketRegimeEngine()
        obs = reg_engine.classify_series_chronological(df, symbol=symbol)

        eq_rets = pd.Series(equity_curve, dtype=float).pct_change().dropna().to_numpy()
        aligned_obs = obs[min_lookback:]
        m = min(len(eq_rets), len(aligned_obs))
        grouped: Dict[str, List[float]] = {}
        for idx in range(m):
            lbl: str = str(aligned_obs[idx].regime_label)
            grouped.setdefault(lbl, []).append(float(eq_rets[idx]))

        summary: Dict[str, Dict[str, Any]] = {}
        for lbl, rlist in grouped.items():
            arr = np.asarray(rlist, dtype=float)
            sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            summary[lbl] = {
                "bars": int(len(arr)),
                "mean_bar_return_bps": round(float(np.mean(arr)) * 10000, 3),
                "bar_volatility_bps": round(sd * 10000, 3),
                "positive_bar_pct": round(float(np.mean(arr > 0)) * 100, 1),
            }
        return summary
