"""Event-driven multi-asset portfolio backtest engine with strict causal slicing."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from indian_equity_agent.backtest.metrics import calculate_performance_metrics

from ..core.schemas import Bar, CorporateActionRecord, ProductType
from .accounting import MultiAssetPortfolioLedger
from .event_clock import EventClock

WeightStrategyFn = Callable[[datetime, Dict[str, pd.DataFrame], MultiAssetPortfolioLedger], Dict[str, float]]


class MultiAssetEventBacktester:
    """Chronological N-asset simulator supporting next_open fills, corporate actions, and index benchmark."""

    def __init__(
        self,
        initial_capital: float = 500000.0,
        slippage_pct: float = 0.0005,
        cost_multiplier: float = 1.0,
        max_position_weight: float = 0.40,
        max_portfolio_exposure: float = 0.95,
        max_bar_participation_pct: float = 0.05,
        warmup_bars: int = 30,
    ):
        self.initial_capital = initial_capital
        self.slippage_pct = slippage_pct
        self.cost_multiplier = cost_multiplier
        self.max_position_weight = max_position_weight
        self.max_portfolio_exposure = max_portfolio_exposure
        self.max_bar_participation_pct = max_bar_participation_pct
        self.warmup_bars = warmup_bars

    def run(
        self,
        bars_by_symbol: Dict[str, List[Bar]],
        weight_strategy_fn: WeightStrategyFn,
        corporate_actions: Optional[List[CorporateActionRecord]] = None,
        benchmark_series: Optional[pd.Series] = None,
        product: ProductType = ProductType.CNC,
    ) -> Dict[str, Any]:
        """Runs multi-asset next-bar-open chronological simulation cleanly without future leakage."""
        clock = EventClock(bars_by_symbol)
        if len(clock) < self.warmup_bars + 3:
            return {"error": f"Insufficient aligned timestamps ({len(clock)}) for multi-asset backtest."}

        ledger = MultiAssetPortfolioLedger(
            initial_capital=self.initial_capital,
            slippage_pct=self.slippage_pct,
            cost_multiplier=self.cost_multiplier,
        )

        # Index corporate actions by (ex_date.date(), symbol)
        action_index: Dict[tuple[date, str], List[CorporateActionRecord]] = defaultdict(list)
        for act in corporate_actions or []:
            action_index[(act.ex_date.date(), act.symbol)].append(act)

        hist_rows: Dict[str, List[Dict[str, Any]]] = {sym: [] for sym in bars_by_symbol}
        pending_weights: Dict[str, float] = {}
        equity_curve: List[float] = [self.initial_capital]
        timestamps_out: List[datetime] = []

        applied_actions = set()
        for step_idx, (ts, slice_bars) in enumerate(clock.iter_slices()):
            # 1. Process corporate actions at start of ex-date before opening fills
            for sym in slice_bars:
                key = (ts.date(), sym)
                if key in action_index and key not in applied_actions:
                    applied_actions.add(key)
                    for act in action_index[key]:
                        ledger.apply_corporate_action(act)

            # 2. Fill pending weights decided at previous close using current bar OPEN
            if pending_weights and step_idx >= self.warmup_bars:
                # Update marks to open first for accurate portfolio valuation
                for sym, bar in slice_bars.items():
                    ledger.update_price(sym, bar.open)
                total_eq = ledger.total_equity
                # Sell down overweights first to free cash cleanly before buying underweights
                raw_sum = sum(max(0.0, min(self.max_position_weight, w)) for w in pending_weights.values())
                scale = min(1.0, self.max_portfolio_exposure / raw_sum) if raw_sum > 0 else 1.0
                target_shares_map: Dict[str, int] = {}
                for sym, bar in slice_bars.items():
                    w = max(0.0, min(self.max_position_weight, pending_weights.get(sym, 0.0))) * scale
                    target_shares_map[sym] = int((total_eq * w) // bar.open) if bar.open > 0 else 0

                # Sells before buys
                for sym, t_sh in target_shares_map.items():
                    h_curr = ledger.holdings.get(sym)
                    curr_sh = h_curr.shares if h_curr is not None else 0
                    if t_sh < curr_sh:
                        bar = slice_bars[sym]
                        ledger.execute_target_shares(
                            ts, sym, t_sh, bar.open, bar.volume, self.max_bar_participation_pct, product
                        )
                for sym, t_sh in target_shares_map.items():
                    h_curr = ledger.holdings.get(sym)
                    curr_sh = h_curr.shares if h_curr is not None else 0
                    if t_sh > curr_sh:
                        bar = slice_bars[sym]
                        ledger.execute_target_shares(
                            ts, sym, t_sh, bar.open, bar.volume, self.max_bar_participation_pct, product
                        )
                pending_weights = {}

            # 3. Update close marks & strictly append current bar ONLY to causal history
            for sym, bar in slice_bars.items():
                ledger.update_price(sym, bar.close)
                hist_rows[sym].append(bar.model_dump())

            if step_idx >= self.warmup_bars:
                history_dfs = {
                    sym: pd.DataFrame(rows).set_index("timestamp")
                    for sym, rows in hist_rows.items()
                    if rows
                }
                pending_weights = weight_strategy_fn(ts, history_dfs, ledger)
                equity_curve.append(round(ledger.total_equity, 2))
                timestamps_out.append(ts)

        # Build benchmark curve if provided, else equal-weight buy-and-hold over active slice closes
        bm_curve: Optional[List[float]] = None
        if benchmark_series is not None and not benchmark_series.empty and timestamps_out:
            aligned_bm = benchmark_series.reindex(timestamps_out, method="ffill").dropna()
            if len(aligned_bm) == len(timestamps_out) and float(aligned_bm.iloc[0]) > 0:
                base = float(aligned_bm.iloc[0])
                bm_curve = [self.initial_capital] + [round(self.initial_capital * (float(v) / base), 2) for v in aligned_bm]

        trades_for_metrics = [
            {
                "net_pnl": f.realized_pnl_inr,
                "total_charges": f.charges_inr,
                "turnover": f.shares * f.fill_price,
            }
            for f in ledger.fills
            if f.side == "SELL"
        ]
        metrics = calculate_performance_metrics(
            equity_curve=equity_curve,
            trades=trades_for_metrics,
            periods_per_year=252,
            benchmark_curve=bm_curve,
        )
        metrics["ledger"] = ledger.summary()
        metrics["symbols"] = sorted(bars_by_symbol.keys())
        metrics["equity_curve"] = equity_curve
        return metrics
