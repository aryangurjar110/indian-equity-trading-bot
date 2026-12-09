"""Broker-compatible order validation, payload construction, lifecycle normalization, and reconciliation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from ...core.models import (
    Instrument,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    PortfolioState,
    ProductType,
)


def clean_nse_symbol(symbol: str) -> str:
    """Normalizes .NS/.BO decorated tickers into bare Groww NSE trading symbols."""
    return symbol.replace(".NS", "").replace(".BO", "").strip().upper()


def snap_to_tick(price: float, tick_size: float = 0.05) -> float:
    """Rounds an INR price strictly to valid NSE exchange tick increments."""
    if price <= 0 or tick_size <= 0:
        return round(max(0.0, price), 2)
    steps = round(price / tick_size)
    return round(steps * tick_size, 2)


def map_order_type_to_groww(order_type: OrderType) -> str:
    """Maps ApexQuant OrderType enum exactly to official GrowwAPI constants."""
    if order_type == OrderType.MARKET:
        return "MARKET"
    if order_type == OrderType.LIMIT:
        return "LIMIT"
    if order_type == OrderType.SL:
        return "SL"
    if order_type == OrderType.SL_M:
        return "SL_M"
    return "LIMIT"


def map_groww_status(raw_status: str) -> OrderStatus:
    """Maps raw Groww status strings (COMPLETE/EXECUTED/OPEN/REJECTED/CANCELLED) into OrderStatus."""
    st = (raw_status or "").strip().upper()
    if st in ("COMPLETE", "COMPLETED", "FILLED", "EXECUTED"):
        return OrderStatus.FILLED
    if st in ("REJECTED", "FAILED"):
        return OrderStatus.REJECTED
    if st in ("CANCELLED", "CANCELED", "EXPIRED"):
        return OrderStatus.CANCELLED
    if st in ("OPEN", "PENDING", "TRIGGER_PENDING", "NEW", "AMO_REQ_RECEIVED", "PARTIALLY_FILLED"):
        return OrderStatus.OPEN
    return OrderStatus.SUBMITTED


class OrderValidationResult(BaseModel):
    """Structured result from pre-submission Groww order validation."""

    valid: bool
    normalized_symbol: str
    exchange: str = "NSE"
    segment: str = "CASH"
    groww_order_type: str = "MARKET"
    groww_product: str = "CNC"
    validity: str = "DAY"
    snapped_price: float = 0.0
    snapped_trigger_price: Optional[float] = None
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    sdk_payload: Dict[str, Any] = Field(default_factory=dict)


class GrowwOrderValidator:
    """Validates orders against NSE tick rules, lot sizes, price requirements, and SEBI protections."""

    SUPPORTED_EXCHANGES = ("NSE", "BSE")
    SUPPORTED_VALIDITY = ("DAY", "IOC")

    @classmethod
    def validate_and_build(
        cls,
        order: Order,
        *,
        exchange: str = "NSE",
        segment: str = "CASH",
        validity: str = "DAY",
        instrument: Optional[Instrument] = None,
        order_reference_id: Optional[str] = None,
        enforce_mpp_warning: bool = True,
    ) -> OrderValidationResult:
        errors: List[str] = []
        warnings: List[str] = []

        sym = clean_nse_symbol(order.symbol)
        exch = (exchange or "NSE").strip().upper()
        val = (validity or "DAY").strip().upper()
        seg = (segment or "CASH").strip().upper()
        tick = instrument.tick_size if (instrument and instrument.tick_size > 0) else 0.05
        lot_size = instrument.lot_size if (instrument and instrument.lot_size >= 1) else 1

        if not sym or len(sym) > 30:
            errors.append("Invalid trading symbol.")
        if exch not in cls.SUPPORTED_EXCHANGES:
            errors.append(f"Unsupported equity exchange '{exch}'; expected NSE or BSE.")
        if val not in cls.SUPPORTED_VALIDITY:
            errors.append(f"Unsupported validity '{val}'; expected DAY or IOC.")
        if instrument is not None and not instrument.is_tradable:
            errors.append(f"Instrument '{sym}' is marked non-tradable.")
        if order.quantity <= 0:
            errors.append(f"Order quantity must be positive (got {order.quantity}).")
        elif order.quantity % lot_size != 0:
            errors.append(f"Quantity {order.quantity} must be a multiple of lot_size={lot_size}.")

        groww_otype = map_order_type_to_groww(order.order_type)
        groww_prod = "MIS" if order.product == ProductType.MIS else "CNC"
        groww_tx = "BUY" if order.side == OrderSide.BUY else "SELL"

        snapped_price = snap_to_tick(order.price, tick) if order.price > 0 else 0.0
        snapped_trig = snap_to_tick(order.trigger_price, tick) if order.trigger_price > 0 else None

        if groww_otype in ("LIMIT", "SL") and snapped_price <= 0:
            errors.append(f"{groww_otype} orders require a positive limit price.")
        if groww_otype in ("SL", "SL_M") and (snapped_trig is None or snapped_trig <= 0):
            errors.append(f"{groww_otype} orders require a positive trigger_price.")
        if groww_otype == "MARKET" and enforce_mpp_warning:
            warnings.append(
                "SEBI Market Price Protection advisory: consider LIMIT with collar buffer instead of pure MARKET during volatile auctions."
            )

        if instrument and snapped_price > 0 and instrument.upper_circuit > 0 and snapped_price > instrument.upper_circuit:
            errors.append(f"Limit price ₹{snapped_price:.2f} exceeds upper circuit ₹{instrument.upper_circuit:.2f}.")
        if instrument and snapped_price > 0 and instrument.lower_circuit > 0 and snapped_price < instrument.lower_circuit:
            errors.append(f"Limit price ₹{snapped_price:.2f} is below lower circuit ₹{instrument.lower_circuit:.2f}.")

        if order_reference_id and not (8 <= len(order_reference_id) <= 20):
            errors.append("order_reference_id must be between 8 and 20 characters for GrowwAPI.")

        sdk_payload: Dict[str, Any] = {
            "validity": val,
            "exchange": exch,
            "order_type": groww_otype,
            "product": groww_prod,
            "quantity": int(order.quantity),
            "segment": seg,
            "trading_symbol": sym,
            "transaction_type": groww_tx,
            "price": snapped_price if groww_otype in ("LIMIT", "SL") else 0.0,
        }
        if snapped_trig is not None and groww_otype in ("SL", "SL_M"):
            sdk_payload["trigger_price"] = snapped_trig
        if order_reference_id:
            sdk_payload["order_reference_id"] = order_reference_id

        return OrderValidationResult(
            valid=len(errors) == 0,
            normalized_symbol=sym,
            exchange=exch,
            segment=seg,
            groww_order_type=groww_otype,
            groww_product=groww_prod,
            validity=val,
            snapped_price=snapped_price,
            snapped_trigger_price=snapped_trig,
            errors=errors,
            warnings=warnings,
            sdk_payload=sdk_payload,
        )


def normalize_groww_order_record(raw: Dict[str, Any]) -> Tuple[Order, Dict[str, Any]]:
    """Parses a raw Groww order dict into canonical Order model + extra broker lifecycle metadata."""
    tx = str(raw.get("transaction_type") or "BUY").upper()
    side = OrderSide.BUY if tx == "BUY" else OrderSide.SELL
    raw_status = str(raw.get("order_status") or raw.get("status") or "")
    qty = max(1, int(float(raw.get("quantity") or 1)))
    filled_qty = int(float(raw.get("filled_quantity") or 0))
    avg_fill = float(raw.get("average_fill_price") or raw.get("average_price") or raw.get("avg_price") or 0.0)
    ord_price = float(raw.get("price") or avg_fill or 0.0)
    trig_price = float(raw.get("trigger_price") or 0.0)
    otype_raw = str(raw.get("order_type") or "MARKET").upper()

    if otype_raw == "MARKET":
        otype = OrderType.MARKET
    elif otype_raw == "SL":
        otype = OrderType.SL
    elif otype_raw in ("SL_M", "SL-M"):
        otype = OrderType.SL_M
    else:
        otype = OrderType.LIMIT

    prod_raw = str(raw.get("product") or "MIS").upper()
    prod = ProductType.CNC if prod_raw == "CNC" else ProductType.MIS
    reason = raw.get("order_rejection_reason") or raw.get("rejection_reason") or raw.get("remark")
    status = map_groww_status(raw_status)
    oid = str(raw.get("groww_order_id") or raw.get("order_id") or "")

    order = Order(
        order_id=oid,
        symbol=str(raw.get("trading_symbol") or raw.get("symbol") or ""),
        side=side,
        order_type=otype,
        product=prod,
        quantity=qty,
        price=ord_price,
        trigger_price=trig_price,
        status=status,
        rejection_reason=str(reason) if reason else None,
        filled_quantity=filled_qty,
        average_fill_price=avg_fill,
        filled_at=datetime.now(timezone.utc) if status == OrderStatus.FILLED else None,
    )
    meta = {
        "groww_order_id": oid,
        "order_reference_id": str(raw.get("order_reference_id") or ""),
        "raw_status": raw_status,
        "remaining_quantity": max(0, qty - filled_qty),
        "exchange": str(raw.get("exchange") or "NSE"),
        "segment": str(raw.get("segment") or "CASH"),
        "validity": str(raw.get("validity") or "DAY"),
        "is_partial_fill": 0 < filled_qty < qty,
    }
    return order, meta


def reconcile_orders_against_broker(
    local_orders: List[Order],
    broker_orders: List[Order],
    portfolio: PortfolioState,
) -> Dict[str, Any]:
    """Compares local submitted orders against authoritative Groww order/position state."""
    broker_by_id = {str(o.order_id): o for o in broker_orders if o.order_id}
    updated = 0
    partially_filled = 0
    missing_from_broker: List[str] = []
    status_transitions: List[Dict[str, str]] = []

    for loc in local_orders:
        oid = str(loc.order_id)
        if oid in broker_by_id:
            rem = broker_by_id[oid]
            if rem.status != loc.status or rem.filled_quantity != loc.filled_quantity:
                status_transitions.append(
                    {
                        "order_id": oid,
                        "symbol": rem.symbol or loc.symbol,
                        "from_status": str(loc.status.value if hasattr(loc.status, "value") else loc.status),
                        "to_status": str(rem.status.value if hasattr(rem.status, "value") else rem.status),
                        "filled_quantity": str(rem.filled_quantity),
                    }
                )
                loc.status = rem.status
                loc.filled_quantity = rem.filled_quantity
                loc.average_fill_price = rem.average_fill_price
                loc.rejection_reason = rem.rejection_reason
                if rem.status == OrderStatus.FILLED and not loc.filled_at:
                    loc.filled_at = datetime.now(timezone.utc)
                updated += 1
            if 0 < rem.filled_quantity < rem.quantity:
                partially_filled += 1
        elif loc.status in (OrderStatus.SUBMITTED, OrderStatus.OPEN):
            missing_from_broker.append(oid)

    return {
        "reconciled_at_utc": datetime.now(timezone.utc).isoformat(),
        "broker_orders_count": len(broker_orders),
        "local_orders_checked": len(local_orders),
        "updated_orders": updated,
        "partially_filled_orders": partially_filled,
        "missing_from_broker": missing_from_broker,
        "status_transitions": status_transitions,
        "live_positions_count": len(portfolio.positions),
    }
