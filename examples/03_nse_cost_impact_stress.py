"""Example 03: Indian Statutory NSE/Groww Cost Erosion Demonstration.

Shows exact STT, NSE turnover charges, SEBI fee, stamp duty, GST, and brokerage breakdown
across Delivery (CNC) vs Intraday (MIS) and illustrates break-even gross alpha hurdles.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from indian_equity_agent.core.models import ProductType
from indian_equity_agent.execution.cost_calculator import IndianCostCalculator


def main() -> None:
    calc = IndianCostCalculator()
    notional = 50_000.0
    entry_price = 1_250.0
    qty = int(notional // entry_price)

    summary = {}
    for label, product in (("NSE_CNC_Delivery", ProductType.CNC), ("NSE_MIS_Intraday", ProductType.MIS)):
        # Evaluate roundtrip where gross stock return is exactly +0.35%
        exit_price = round(entry_price * 1.0035, 2)
        charges = calc.calculate_roundtrip_costs(
            quantity=qty,
            entry_price=entry_price,
            exit_price=exit_price,
            is_short=False,
            product=product,
        )
        gross_pnl = (exit_price - entry_price) * qty
        net_pnl = gross_pnl - float(charges["total_charges"])
        summary[label] = {
            "quantity": qty,
            "entry_price_inr": entry_price,
            "exit_price_inr": exit_price,
            "gross_return_pct": 0.35,
            "gross_pnl_inr": round(gross_pnl, 2),
            "statutory_plus_brokerage_inr": float(charges["total_charges"]),
            "drag_pct_of_notional": round(float(charges["total_charges"]) / (qty * entry_price) * 100.0, 4),
            "net_pnl_inr": round(net_pnl, 2),
            "cost_breakdown": {
                "brokerage": charges.get("brokerage", 0.0),
                "stt": charges.get("stt", 0.0),
                "exchange_charges": charges.get("exchange_charges", 0.0),
                "stamp_duty": charges.get("stamp_duty", 0.0),
                "gst": charges.get("gst", 0.0),
                "sebi_charges": charges.get("sebi_charges", 0.0),
            },
        }

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
