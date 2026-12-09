"""Walk-Forward Event-Driven Backtesting Engine for Indian Equities.

Prevents look-ahead bias by computing indicators strictly on observed history
[:i+1] at each chronological step, supporting realistic next-bar-open or
current-close execution assumptions, benchmark buy-and-hold tracking,
partial-fill liquidity ceilings, and accurate Long/Short statutory costs.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Literal, Optional

import pandas as pd

from ..core.models import (
    Bar,
    Instrument,
    Order,
    OrderSide,
    OrderType,
    ProductType,
    StrategySignal,
)
from ..execution.cost_calculator import IndianCostCalculator
from ..execution.paper_broker import PaperBroker
from ..indicators.price_action import extract_features
from ..monitoring.exit_manager import ExitManager
from ..risk.engine import RiskEngine
from ..risk.kill_switch import KillSwitch
from ..strategies.base import BaseStrategy
from .metrics import calculate_performance_metrics

logger = logging.getLogger("indian_equity_agent.backtest")


class BacktestEngine:
    """Chronological backtest runner enforcing strict point-in-time feature slicing."""

    def __init__(
        self,
        strategy: BaseStrategy,
        initial_capital: float = 500000.0,
        slippage_pct: float = 0.0005,
        min_lookback: int = 50,
        execution_timing: Literal["next_open", "close"] = "next_open",
        max_bar_participation_pct: float = 0.05,
        cost_multiplier: float = 1.0,
        use_rust: bool = True,
    ):
        self.strategy = strategy
        self.initial_capital = initial_capital
        self.slippage_pct = slippage_pct
        self.min_lookback = min_lookback
        self.execution_timing = execution_timing
        self.max_bar_participation_pct = max_bar_participation_pct
        self.cost_multiplier = cost_multiplier
        self.use_rust = bool(use_rust)
        self.cost_calculator = IndianCostCalculator(use_rust=self.use_rust)

    @staticmethod
    def _infer_periods_per_year(bars: List[Bar]) -> int:
        if len(bars) < 2:
            return 252
        dt_sec = max(60.0, abs((bars[1].timestamp - bars[0].timestamp).total_seconds()))
        if dt_sec >= 80000:
            return 252
        bars_per_day = max(1, int(round((375 * 60) / dt_sec)))
        return 252 * bars_per_day

    def _compute_scaled_costs(
        self,
        quantity: int,
        entry_price: float,
        exit_price: float,
        is_short: bool,
        product: ProductType,
    ) -> Dict[str, Any]:
        costs = self.cost_calculator.calculate_roundtrip_costs(
            quantity=quantity,
            entry_price=entry_price,
            exit_price=exit_price,
            is_short=is_short,
            product=product,
        )
        if self.cost_multiplier != 1.0:
            raw_charges = costs["total_charges"]
            scaled_charges = round(raw_charges * self.cost_multiplier, 2)
            costs["raw_total_charges"] = raw_charges
            costs["total_charges"] = scaled_charges
            costs["net_pnl"] = round(costs["gross_pnl"] - scaled_charges, 2)
        costs["is_short"] = is_short
        return costs

    def run(
        self,
        symbol: str,
        bars: List[Bar],
        instrument: Optional[Instrument] = None,
    ) -> Dict[str, Any]:
        """Executes chronological walk-forward simulation without future-bar access."""
        if len(bars) < self.min_lookback + 5:
            return {"error": f"Insufficient bars ({len(bars)}) for backtesting."}

        broker = PaperBroker(initial_capital=self.initial_capital, slippage_pct=self.slippage_pct)
        # Historical simulation must NEVER read or mutate production data/kill_switch_state.json
        risk_engine = RiskEngine(kill_switch=KillSwitch(persist=False))
        exit_manager = ExitManager()

        records = [b.model_dump() for b in bars]
        raw_df = pd.DataFrame(records)
        raw_df.set_index("timestamp", inplace=True)
        # All indicators in extract_features() are strictly causal (no bfill / centering);
        # slicing causal_feat_df.iloc[: i + 1] preserves O(N) runtime with zero look-ahead.
        causal_feat_df = extract_features(raw_df, use_rust=self.use_rust)

        periods_per_year = self._infer_periods_per_year(bars)
        is_daily = len(bars) > 1 and (bars[1].timestamp - bars[0].timestamp).total_seconds() >= 80000
        product_type = ProductType.CNC if is_daily else ProductType.MIS

        from apexquant._rust_backend import (
            HAS_RUST_BACKEND,
            extract_builtin_strategy_signals,
            run_chronological_trade_sim_rust,
        )

        from ..config import settings as _cfg
        from ..market_data.calendar import IndianMarketCalendar

        if self.use_rust and HAS_RUST_BACKEND and instrument is None:
            sig_pack = extract_builtin_strategy_signals(self.strategy, causal_feat_df)
            if sig_pack is not None:
                actions, sl_arr, tgt_arr = sig_pack
                is_sq = (
                    [IndianMarketCalendar.is_squareoff_time(b.timestamp) for b in bars]
                    if product_type == ProductType.MIS
                    else [False] * len(bars)
                )
                rs_res = run_chronological_trade_sim_rust(
                    open_arr=raw_df["open"].to_numpy(dtype=float),
                    close_arr=raw_df["close"].to_numpy(dtype=float),
                    volumes_arr=raw_df["volume"].to_numpy(dtype=int),
                    is_squareoff=is_sq,
                    actions=actions,
                    signal_sl=sl_arr,
                    signal_tgt=tgt_arr,
                    initial_capital=self.initial_capital,
                    min_lookback=self.min_lookback,
                    slippage_pct=self.slippage_pct,
                    cost_multiplier=self.cost_multiplier,
                    execution_timing_next_open=(self.execution_timing == "next_open"),
                    is_mis=(product_type == ProductType.MIS),
                    periods_per_year=periods_per_year,
                    risk_free_rate_annual=0.065,
                    max_risk_pct=risk_engine.position_sizer.max_risk_pct,
                    max_position_pct=risk_engine.position_sizer.max_position_pct,
                    max_volume_pct=risk_engine.position_sizer.max_volume_pct,
                    max_bar_participation_pct=self.max_bar_participation_pct,
                    max_portfolio_exposure_pct=_cfg.risk.max_portfolio_exposure_pct,
                    max_daily_loss_pct=_cfg.risk.max_daily_loss_pct,
                    max_drawdown_pct=_cfg.risk.max_drawdown_pct,
                    breakeven_trigger_r=exit_manager.breakeven_trigger_r,
                    min_net_profit_buffer_inr=exit_manager.min_net_profit_buffer_inr,
                    tick_size=risk_engine.position_sizer.tick_size,
                    cost_rate_kwargs=self.cost_calculator._cost_rate_kwargs(),
                )
                rs_res["symbol"] = symbol
                rs_res["strategy_name"] = self.strategy.name
                return rs_res

        equity_curve: List[float] = [self.initial_capital]
        bm_base_price = float(bars[self.min_lookback - 1].close)
        benchmark_curve: List[float] = [self.initial_capital]
        trade_logs: List[Dict[str, Any]] = []

        pending_signal: Optional[StrategySignal] = None
        partial_fills_count = 0

        for i in range(self.min_lookback, len(bars)):
            curr_bar = bars[i]

            if pending_signal is not None and self.execution_timing == "next_open":
                fill_ref = curr_bar.open
                portfolio_state = broker.get_portfolio_state()
                if symbol not in portfolio_state.positions or portfolio_state.positions[symbol].quantity == 0:
                    qty, _, _ = risk_engine.position_sizer.calculate_quantity(
                        symbol=symbol,
                        entry_price=fill_ref,
                        stop_loss_price=pending_signal.suggested_stop_loss,
                        portfolio=portfolio_state,
                        bar_volume=curr_bar.volume,
                        product=product_type,
                    )
                    if curr_bar.volume > 0:
                        liq_cap = max(1, math.floor(curr_bar.volume * self.max_bar_participation_pct))
                        if qty > liq_cap:
                            qty = liq_cap
                            partial_fills_count += 1
                    if qty > 0:
                        order = Order(
                            order_id=f"BT_{i}",
                            symbol=symbol,
                            side=OrderSide.BUY if pending_signal.action == "BUY" else OrderSide.SELL,
                            order_type=OrderType.MARKET,
                            product=product_type,
                            quantity=qty,
                            price=fill_ref,
                            stop_loss=pending_signal.suggested_stop_loss,
                            target_price=pending_signal.suggested_target,
                        )
                        rd = risk_engine.evaluate_order(order, portfolio_state, instrument=instrument, skip_market_hours=True)
                        if rd.approved:
                            broker.place_order(order)
                pending_signal = None

            portfolio_state = broker.get_portfolio_state()
            active_pos = portfolio_state.positions.get(symbol)

            if active_pos and active_pos.quantity != 0:
                broker.update_market_price(symbol, curr_bar.close)
                exit_order = exit_manager.evaluate_position_exits(
                    position=active_pos,
                    current_price=curr_bar.close,
                    current_time=curr_bar.timestamp,
                )
                if exit_order:
                    pos_qty = abs(active_pos.quantity)
                    pos_entry = active_pos.average_entry_price
                    is_long = active_pos.quantity > 0
                    prod = active_pos.product
                    filled_exit = broker.place_order(exit_order)
                    t_costs = self._compute_scaled_costs(
                        quantity=pos_qty,
                        entry_price=pos_entry,
                        exit_price=filled_exit.average_fill_price,
                        is_short=(not is_long),
                        product=prod,
                    )
                    if self.cost_multiplier != 1.0 and "raw_total_charges" in t_costs:
                        broker.cash -= round(t_costs["total_charges"] - t_costs["raw_total_charges"], 2)
                    trade_logs.append(t_costs)

            # Slice strictly observed prefix [: i + 1]
            feat_slice = causal_feat_df.iloc[: i + 1]

            portfolio_state = broker.get_portfolio_state()
            if symbol not in portfolio_state.positions or portfolio_state.positions[symbol].quantity == 0:
                signal: StrategySignal = self.strategy.generate_signal(symbol, feat_slice)
                if signal.action in ("BUY", "SELL"):
                    if self.execution_timing == "next_open":
                        pending_signal = signal
                    else:
                        qty, _, _ = risk_engine.position_sizer.calculate_quantity(
                            symbol=symbol,
                            entry_price=curr_bar.close,
                            stop_loss_price=signal.suggested_stop_loss,
                            portfolio=portfolio_state,
                            bar_volume=curr_bar.volume,
                            product=product_type,
                        )
                        if qty > 0:
                            order = Order(
                                order_id=f"BT_{i}",
                                symbol=symbol,
                                side=OrderSide.BUY if signal.action == "BUY" else OrderSide.SELL,
                                order_type=OrderType.MARKET,
                                product=product_type,
                                quantity=qty,
                                price=curr_bar.close,
                                stop_loss=signal.suggested_stop_loss,
                                target_price=signal.suggested_target,
                            )
                            rd = risk_engine.evaluate_order(order, portfolio_state, instrument=instrument, skip_market_hours=True)
                            if rd.approved:
                                broker.place_order(order)

            current_portfolio = broker.get_portfolio_state()
            equity_curve.append(current_portfolio.total_portfolio_value)
            benchmark_curve.append(
                round(self.initial_capital * (float(curr_bar.close) / bm_base_price), 2)
                if bm_base_price > 0
                else self.initial_capital
            )

        final_pos = broker.get_positions().get(symbol)
        if final_pos and final_pos.quantity != 0:
            final_qty = abs(final_pos.quantity)
            final_entry = final_pos.average_entry_price
            final_long = final_pos.quantity > 0
            final_prod = final_pos.product
            exit_order = Order(
                order_id="BT_FINAL_EXIT",
                symbol=symbol,
                side=OrderSide.SELL if final_long else OrderSide.BUY,
                product=final_prod,
                quantity=final_qty,
                price=bars[-1].close,
            )
            filled_final = broker.place_order(exit_order)
            f_costs = self._compute_scaled_costs(
                quantity=final_qty,
                entry_price=final_entry,
                exit_price=filled_final.average_fill_price,
                is_short=(not final_long),
                product=final_prod,
            )
            if self.cost_multiplier != 1.0 and "raw_total_charges" in f_costs:
                broker.cash -= round(f_costs["total_charges"] - f_costs["raw_total_charges"], 2)
            trade_logs.append(f_costs)
            if equity_curve:
                equity_curve[-1] = round(float(broker.get_portfolio_state().total_portfolio_value), 2)
            else:
                equity_curve.append(broker.get_portfolio_state().total_portfolio_value)
                benchmark_curve.append(benchmark_curve[-1])

        metrics = calculate_performance_metrics(
            equity_curve=equity_curve,
            trades=trade_logs,
            periods_per_year=periods_per_year,
            benchmark_curve=benchmark_curve,
            use_rust=self.use_rust,
        )
        metrics["symbol"] = symbol
        metrics["strategy_name"] = self.strategy.name
        metrics["bars_tested"] = len(bars)
        metrics["execution_timing"] = self.execution_timing
        metrics["partial_fills_capped"] = partial_fills_count
        metrics["equity_curve"] = [round(float(x), 2) for x in equity_curve]
        metrics["benchmark_curve"] = benchmark_curve
        metrics["trade_logs"] = trade_logs
        return metrics
