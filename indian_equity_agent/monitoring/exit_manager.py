"""Position Exit and Trailing Stop-Loss Manager for Indian Equities.

Enforces:
1. Hard stop-loss execution
2. Profit target execution
3. Trailing stop-loss ratcheting (breakeven locks & ATR trailing)
4. Mandatory 15:15 IST intraday auto square-off
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Optional

from ..core.models import (
    Order,
    OrderSide,
    OrderType,
    Position,
    ProductType,
)
from ..execution.cost_calculator import IndianCostCalculator
from ..market_data.calendar import IndianMarketCalendar

logger = logging.getLogger("indian_equity_agent.monitoring.exit_manager")


class ExitManager:
    """Monitors positions for stop-loss, target, trailing exits, and EOD squareoff with fee-awareness."""

    def __init__(
        self,
        breakeven_trigger_r: float = 1.5,
        cost_calculator: Optional[IndianCostCalculator] = None,
        min_net_profit_buffer_inr: float = 0.5,
    ):
        self.breakeven_trigger_r = breakeven_trigger_r
        self.cost_calculator = cost_calculator or IndianCostCalculator()
        self.min_net_profit_buffer_inr = min_net_profit_buffer_inr

    def evaluate_position_exits(
        self,
        position: Position,
        current_price: float,
        atr: Optional[float] = None,
        force_eod_squareoff: bool = False,
        current_time: Optional[datetime] = None,
        bar_open: Optional[float] = None,
        bar_high: Optional[float] = None,
        bar_low: Optional[float] = None,
    ) -> Optional[Order]:
        """Evaluates whether an exit order must be generated for the given position.

        Supports optional intrabar OHLC evaluation (bar_open, bar_high, bar_low):
        - Conservative worst-case priority: hard stop-loss is evaluated before profit target
          when both bracket bounds fall within the same bar's [bar_low, bar_high] range.
        - Gap-aware fills: if bar_open gaps past stop-loss or target, fill reference uses
          bar_open rather than the interior trigger level.
        - Trailing breakeven/profit ratcheting evaluates strictly at current_price (bar close)
          to maintain causal safety.
        """
        if position.quantity == 0:
            return None

        is_long = position.quantity > 0
        qty = abs(position.quantity)
        exit_side = OrderSide.SELL if is_long else OrderSide.BUY

        eff_open = float(bar_open) if bar_open is not None and bar_open > 0 else float(current_price)
        eff_high = float(bar_high) if bar_high is not None and bar_high > 0 else float(current_price)
        eff_low = float(bar_low) if bar_low is not None and bar_low > 0 else float(current_price)

        def _roundtrip(px: float) -> dict:
            return self.cost_calculator.calculate_roundtrip_costs(
                quantity=qty,
                entry_price=position.average_entry_price,
                exit_price=px,
                is_short=not is_long,
                product=position.product,
            )

        # 1. Hard Stop-Loss Hit (evaluated conservatively BEFORE target and EOD close)
        sl_trigger_price: Optional[float] = None
        if is_long and position.stop_loss > 0:
            if eff_open <= position.stop_loss:
                sl_trigger_price = eff_open
            elif eff_low <= position.stop_loss or current_price <= position.stop_loss:
                sl_trigger_price = position.stop_loss
        elif not is_long and position.stop_loss > 0:
            if eff_open >= position.stop_loss:
                sl_trigger_price = eff_open
            elif eff_high >= position.stop_loss or current_price >= position.stop_loss:
                sl_trigger_price = position.stop_loss

        if sl_trigger_price is not None:
            sl_costs = _roundtrip(sl_trigger_price)
            logger.info(
                f"🛑 Stop-Loss Hit for {position.symbol} {'Long' if is_long else 'Short'}: "
                f"FillRef ₹{sl_trigger_price:.2f} | SL ₹{position.stop_loss:.2f} (Net PnL: ₹{sl_costs['net_pnl']:.2f})"
            )
            return Order(
                order_id=f"SL_EXIT_{uuid.uuid4().hex[:8]}",
                symbol=position.symbol,
                side=exit_side,
                order_type=OrderType.MARKET,
                product=position.product,
                quantity=qty,
                price=sl_trigger_price,
            )

        # 2. Target Hit (Fee-Aware Net Profit Gate, evaluated BEFORE EOD close if target reached intrabar)
        tgt_trigger_price: Optional[float] = None
        if is_long and position.target_price > 0:
            if eff_open >= position.target_price:
                tgt_trigger_price = eff_open
            elif eff_high >= position.target_price or current_price >= position.target_price:
                tgt_trigger_price = position.target_price
        elif not is_long and position.target_price > 0:
            if eff_open <= position.target_price:
                tgt_trigger_price = eff_open
            elif eff_low <= position.target_price or current_price <= position.target_price:
                tgt_trigger_price = position.target_price

        if tgt_trigger_price is not None:
            tgt_costs = _roundtrip(tgt_trigger_price)
            if tgt_costs["net_pnl"] < self.min_net_profit_buffer_inr:
                logger.info(
                    f"⏳ Target touched for {position.symbol} (Gross ₹{tgt_costs['gross_pnl']:+.2f}), "
                    f"but roundtrip fees (₹{tgt_costs['total_charges']:.2f}) "
                    f"leave Net P&L ₹{tgt_costs['net_pnl']:+.2f} < ₹{self.min_net_profit_buffer_inr:.2f}. "
                    f"Holding position to prevent net loss after brokerage."
                )
            else:
                logger.info(
                    f"🎯 Profit Target Hit for {position.symbol} ({'Long' if is_long else 'Short'}): "
                    f"FillRef ₹{tgt_trigger_price:.2f} | Net Profit: ₹{tgt_costs['net_pnl']:+.2f} "
                    f"(after ₹{tgt_costs['total_charges']:.2f} Groww charges)"
                )
                return Order(
                    order_id=f"TGT_EXIT_{uuid.uuid4().hex[:8]}",
                    symbol=position.symbol,
                    side=exit_side,
                    order_type=OrderType.MARKET,
                    product=position.product,
                    quantity=qty,
                    price=tgt_trigger_price,
                )

        # Calculate exact roundtrip charges and net P&L at bar close for EOD squareoff / trailing SL
        costs = _roundtrip(current_price)
        net_pnl = costs["net_pnl"]
        total_charges = costs["total_charges"]
        be_pts = costs["breakeven_points_per_share"]

        # 3. Mandatory Intraday EOD Square-off (at or after 15:15 IST for MIS)
        eval_time = current_time or IndianMarketCalendar.now_ist()
        if (force_eod_squareoff or IndianMarketCalendar.is_squareoff_time(eval_time)) and position.product == ProductType.MIS:
            logger.warning(
                f"⏰ Mandatory Intraday Square-off triggered at {eval_time.strftime('%H:%M:%S')} "
                f"for {position.symbol} (Net P&L: ₹{net_pnl:+.2f})"
            )
            return Order(
                order_id=f"EOD_EXIT_{uuid.uuid4().hex[:8]}",
                symbol=position.symbol,
                side=exit_side,
                order_type=OrderType.MARKET,
                product=position.product,
                quantity=qty,
                price=current_price,
            )

        # 4. Trailing Stop-Loss Ratcheting (Fee-Covered Breakeven & Profit Lock strictly on bar close)
        initial_risk = abs(position.average_entry_price - position.stop_loss) if position.stop_loss > 0 else 0.0
        if is_long and initial_risk > 0:
            gain = current_price - position.average_entry_price
            if gain >= self.breakeven_trigger_r * initial_risk:
                fee_safe_sl = round(position.average_entry_price + max(be_pts + max(0.05, 0.05 * initial_risk), gain * 0.60), 2)
                if fee_safe_sl > position.stop_loss:
                    logger.info(f"🔒 Moving SL to Fee-Covered Breakeven+ for {position.symbol} Long: Old SL ₹{position.stop_loss:.2f} -> New SL ₹{fee_safe_sl:.2f} (Covers ₹{total_charges:.2f} charges + locks profit)")
                    position.stop_loss = fee_safe_sl
        elif not is_long and initial_risk > 0:
            gain = position.average_entry_price - current_price
            if gain >= self.breakeven_trigger_r * initial_risk:
                fee_safe_sl = round(position.average_entry_price - max(be_pts + max(0.05, 0.05 * initial_risk), gain * 0.60), 2)
                if position.stop_loss == 0 or fee_safe_sl < position.stop_loss:
                    logger.info(f"🔒 Moving SL to Fee-Covered Breakeven+ for {position.symbol} Short: Old SL ₹{position.stop_loss:.2f} -> New SL ₹{fee_safe_sl:.2f} (Covers ₹{total_charges:.2f} charges + locks profit)")
                    position.stop_loss = fee_safe_sl

        return None
