"""VectorBT-inspired vectorized matrix backtesting & parameter sweep engine."""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .._rust_backend import (
    HAS_RUST_BACKEND,
    run_ema_crossover_grid_rust,
    simulate_weights_rust,
)


class VectorizedPortfolioEngine:
    """High-speed Rust/NumPy matrix portfolio evaluator across multi-asset and parameter grids.

    Strictly enforces causality: weight decided at bar t earns close-to-close return (t -> t+1)
    or open-to-open return shifted by 1 period without any same-bar execution leakage.
    """

    def __init__(
        self,
        initial_capital: float = 500000.0,
        one_way_cost_and_slippage_bps: float = 8.0,
        periods_per_year: int = 252,
        risk_free_rate_annual: float = 0.065,
        use_rust: bool = True,
    ):
        self.initial_capital = float(initial_capital)
        self.fee_rate = float(one_way_cost_and_slippage_bps) / 10000.0
        self.periods_per_year = int(periods_per_year)
        self.risk_free_rate_annual = float(risk_free_rate_annual)
        self.use_rust = bool(use_rust)

    def simulate_weights(
        self,
        close_prices: pd.DataFrame,
        target_weights: pd.DataFrame,
    ) -> Dict[str, Any]:
        """Simulates aligned (T x N) prices and (T x N) target weights cleanly in Rust or NumPy."""
        px = close_prices.astype(float).sort_index()
        w = target_weights.reindex_like(px).fillna(0.0).astype(float)

        if self.use_rust and HAS_RUST_BACKEND and not px.empty:
            return simulate_weights_rust(
                close_mat=px.to_numpy(dtype=np.float64),
                weight_mat=w.to_numpy(dtype=np.float64),
                initial_capital=self.initial_capital,
                fee_rate=self.fee_rate,
                periods_per_year=self.periods_per_year,
                risk_free_rate_annual=self.risk_free_rate_annual,
            )

        return self._simulate_weights_py(px, w)

    def _simulate_weights_py(
        self,
        px: pd.DataFrame,
        w: pd.DataFrame,
    ) -> Dict[str, Any]:
        """Pure NumPy/Pandas fallback for (T x N) vectorized portfolio simulation."""
        # Normalize row exposure if weights sum > 1.0
        row_sum = w.abs().sum(axis=1).replace(0.0, 1.0)
        scale = np.minimum(1.0, 1.0 / row_sum.to_numpy())[:, None]
        w_mat = w.to_numpy() * scale

        px_mat = px.to_numpy()
        # Asset simple returns r_t = C_t / C_{t-1} - 1; r_0 = 0
        asset_rets = np.zeros_like(px_mat, dtype=float)
        denom = np.where(px_mat[:-1] > 0, px_mat[:-1], np.nan)
        asset_rets[1:] = np.nan_to_num((px_mat[1:] - px_mat[:-1]) / denom, nan=0.0)

        # Strictly causal lag: weights chosen at close t-1 hold over return t
        held_w = np.zeros_like(w_mat, dtype=float)
        held_w[1:] = w_mat[:-1]

        turnover = np.zeros(len(px_mat), dtype=float)
        turnover[1:] = np.sum(np.abs(held_w[1:] - held_w[:-1]), axis=1)

        port_gross_ret = np.sum(held_w * asset_rets, axis=1)
        port_net_ret = port_gross_ret - (turnover * self.fee_rate)
        # Keep equity strictly >= 0 on extreme negative swings
        growth = np.cumprod(np.maximum(0.0, 1.0 + port_net_ret))
        equity = self.initial_capital * growth

        final_eq = float(equity[-1]) if len(equity) else self.initial_capital
        ret_pct = ((final_eq - self.initial_capital) / self.initial_capital) * 100.0
        peaks = np.maximum.accumulate(equity)
        dd = np.where(peaks > 0, (equity - peaks) / peaks, 0.0)
        max_dd_pct = abs(float(np.min(dd))) * 100.0 if len(dd) else 0.0

        std = float(np.std(port_net_ret[1:], ddof=1)) if len(port_net_ret) > 2 else 0.0
        rf_per = (1.0 + self.risk_free_rate_annual) ** (1.0 / self.periods_per_year) - 1.0
        ann_factor = math.sqrt(self.periods_per_year)
        mean_ret = float(np.mean(port_net_ret[1:])) if len(port_net_ret) > 1 else 0.0
        sharpe = ((mean_ret - rf_per) / std * ann_factor) if std > 1e-10 else 0.0

        return {
            "epistemic_status": "HISTORICAL_SIMULATION",
            "initial_capital": round(self.initial_capital, 2),
            "final_capital": round(final_eq, 2),
            "return_pct": round(ret_pct, 2),
            "max_drawdown_pct": round(max_dd_pct, 2),
            "annualized_volatility_pct": round(std * ann_factor * 100.0, 2),
            "sharpe_ratio": round(sharpe, 2),
            "total_turnover_multiple": round(float(np.sum(turnover)), 2),
            "equity_curve": np.round(equity, 2).tolist(),
        }

    def run_ema_crossover_grid(
        self,
        close_prices: pd.DataFrame,
        fast_windows: List[int],
        slow_windows: List[int],
    ) -> List[Dict[str, Any]]:
        """Runs a full (fast x slow) vectorized parameter sweep across N assets."""
        px = close_prices.astype(float).sort_index()
        if self.use_rust and HAS_RUST_BACKEND and not px.empty:
            return run_ema_crossover_grid_rust(
                close_mat=px.to_numpy(dtype=np.float64),
                fast_windows=fast_windows,
                slow_windows=slow_windows,
                initial_capital=self.initial_capital,
                fee_rate=self.fee_rate,
                periods_per_year=self.periods_per_year,
                risk_free_rate_annual=self.risk_free_rate_annual,
            )

        results: List[Dict[str, Any]] = []
        n_assets = max(1, px.shape[1])
        per_asset_w = 1.0 / n_assets
        for f in fast_windows:
            ema_f = px.ewm(span=f, adjust=False).mean()
            for s in slow_windows:
                if f >= s:
                    continue
                ema_s = px.ewm(span=s, adjust=False).mean()
                sig = (ema_f > ema_s).astype(float) * per_asset_w
                sim = self._simulate_weights_py(px, sig)
                results.append({
                    "fast_window": f,
                    "slow_window": s,
                    "return_pct": sim["return_pct"],
                    "sharpe_ratio": sim["sharpe_ratio"],
                    "max_drawdown_pct": sim["max_drawdown_pct"],
                    "total_turnover_multiple": sim["total_turnover_multiple"],
                })
        return sorted(results, key=lambda r: float(r["sharpe_ratio"]), reverse=True)
