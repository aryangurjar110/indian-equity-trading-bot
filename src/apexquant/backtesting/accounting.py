"""Deterministic multi-asset portfolio accounting ledger with corporate actions & statutory fees."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

from indian_equity_agent.execution.cost_calculator import IndianCostCalculator

from ..core.schemas import CorporateActionRecord, OrderSide, ProductType


@dataclass
class AssetHolding:
    symbol: str
    shares: int = 0
    avg_cost: float = 0.0
    last_price: float = 0.0

    @property
    def market_value(self) -> float:
        return float(self.shares) * float(self.last_price)


@dataclass
class LedgerFillRecord:
    timestamp: datetime
    symbol: str
    side: str
    shares: int
    fill_price: float
    charges_inr: float
    realized_pnl_inr: float


class MultiAssetPortfolioLedger:
    """Exact cash, holdings, corporate action, and NSE statutory charge accounting."""

    def __init__(
        self,
        initial_capital: float = 500000.0,
        slippage_pct: float = 0.0005,
        cost_multiplier: float = 1.0,
        cost_calculator: Optional[IndianCostCalculator] = None,
    ):
        self.initial_capital = float(initial_capital)
        self.cash = float(initial_capital)
        self.slippage_pct = float(slippage_pct)
        self.cost_multiplier = float(cost_multiplier)
        self.cost_calc = cost_calculator or IndianCostCalculator()
        self.holdings: Dict[str, AssetHolding] = {}
        self.fills: List[LedgerFillRecord] = []
        self.dividends_received: float = 0.0
        self.total_charges_paid: float = 0.0
        self.total_turnover: float = 0.0
        self.realized_pnl: float = 0.0
        self.partial_fills_capped: int = 0

    def update_price(self, symbol: str, price: float) -> None:
        if price <= 0:
            return
        if symbol not in self.holdings:
            self.holdings[symbol] = AssetHolding(symbol=symbol, last_price=float(price))
        else:
            self.holdings[symbol].last_price = float(price)

    @property
    def market_value_total(self) -> float:
        return sum(h.market_value for h in self.holdings.values() if h.shares != 0)

    @property
    def total_equity(self) -> float:
        return max(0.0, self.cash + self.market_value_total)

    def apply_corporate_action(self, action: CorporateActionRecord) -> float:
        """Applies split, bonus, or dividend ex-date adjustment to holdings/cash; returns cash delta."""
        h = self.holdings.get(action.symbol)
        if not h or h.shares <= 0 or action.ratio_or_amount <= 0:
            return 0.0
        if action.action_type == "SPLIT":
            ratio = float(action.ratio_or_amount)
            h.shares = int(round(h.shares * ratio))
            h.avg_cost = h.avg_cost / ratio
            if h.last_price > 0:
                h.last_price = h.last_price / ratio
            return 0.0
        if action.action_type == "BONUS":
            mult = 1.0 + float(action.ratio_or_amount)
            h.shares = int(round(h.shares * mult))
            h.avg_cost = h.avg_cost / mult
            if h.last_price > 0:
                h.last_price = h.last_price / mult
            return 0.0
        if action.action_type == "DIVIDEND":
            cash_div = round(float(h.shares) * float(action.ratio_or_amount), 2)
            self.cash += cash_div
            self.dividends_received += cash_div
            return cash_div
        return 0.0

    def execute_target_shares(
        self,
        timestamp: datetime,
        symbol: str,
        target_shares: int,
        ref_price: float,
        bar_volume: int = 0,
        max_bar_participation_pct: float = 0.05,
        product: ProductType = ProductType.CNC,
    ) -> Optional[LedgerFillRecord]:
        """Executes long-side rebalance toward target_shares respecting cash & liquidity bounds."""
        target_shares = max(0, int(target_shares))
        self.update_price(symbol, ref_price)
        curr_h = self.holdings[symbol]
        delta = target_shares - curr_h.shares
        if delta == 0 or ref_price <= 0:
            return None

        qty = abs(delta)
        if bar_volume > 0 and max_bar_participation_pct > 0:
            cap = max(1, math.floor(bar_volume * max_bar_participation_pct))
            if qty > cap:
                qty = cap
                self.partial_fills_capped += 1

        side = OrderSide.BUY if delta > 0 else OrderSide.SELL
        slip_price = round(
            ref_price * (1.0 + self.slippage_pct if side == OrderSide.BUY else 1.0 - self.slippage_pct),
            4,
        )

        if side == OrderSide.BUY:
            # Cap buy shares cleanly to available cash after fees
            max_affordable = int(self.cash // (slip_price * 1.005))
            qty = min(qty, max(0, max_affordable))
            if qty <= 0:
                return None
            leg_costs = self.cost_calc.calculate_single_leg_costs(side, qty, slip_price, product=product)
            charges = round(float(leg_costs["total_charges"]) * self.cost_multiplier, 2)
            outlay = (qty * slip_price) + charges
            if outlay > self.cash:
                return None

            new_total_shares = curr_h.shares + qty
            curr_h.avg_cost = ((curr_h.shares * curr_h.avg_cost) + (qty * slip_price)) / new_total_shares
            curr_h.shares = new_total_shares
            curr_h.last_price = ref_price
            self.cash -= outlay
            pnl_realized = 0.0
        else:
            qty = min(qty, curr_h.shares)
            if qty <= 0:
                return None
            leg_costs = self.cost_calc.calculate_single_leg_costs(side, qty, slip_price, product=product)
            charges = round(float(leg_costs["total_charges"]) * self.cost_multiplier, 2)
            proceeds = (qty * slip_price) - charges
            pnl_realized = round((slip_price - curr_h.avg_cost) * qty - charges, 2)
            curr_h.shares -= qty
            if curr_h.shares == 0:
                curr_h.avg_cost = 0.0
            curr_h.last_price = ref_price
            self.cash += proceeds
            self.realized_pnl += pnl_realized

        self.total_charges_paid += charges
        self.total_turnover += qty * slip_price
        fill = LedgerFillRecord(
            timestamp=timestamp,
            symbol=symbol,
            side=side.value,
            shares=qty,
            fill_price=slip_price,
            charges_inr=charges,
            realized_pnl_inr=pnl_realized,
        )
        self.fills.append(fill)
        return fill

    def summary(self) -> Dict[str, Any]:
        return {
            "initial_capital": round(self.initial_capital, 2),
            "final_equity": round(self.total_equity, 2),
            "cash": round(self.cash, 2),
            "market_value": round(self.market_value_total, 2),
            "realized_pnl": round(self.realized_pnl, 2),
            "dividends_received": round(self.dividends_received, 2),
            "total_charges_paid": round(self.total_charges_paid, 2),
            "total_turnover": round(self.total_turnover, 2),
            "fill_count": len(self.fills),
            "partial_fills_capped": self.partial_fills_capped,
        }
