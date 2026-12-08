"""Point-in-time Indian equity universe modeling to detect and mitigate survivorship bias."""

from __future__ import annotations

from datetime import date
from typing import Dict, List, Optional

from pydantic import BaseModel

from ..core.symbols import format_nse_symbol


class UniverseConstituent(BaseModel):
    """Represents an NSE equity with listing/delisting lifecycle bounds."""

    symbol: str
    company_name: str
    sector: str
    listing_date: date
    delisting_date: Optional[date] = None
    status: str = "ACTIVE"  # ACTIVE | DELISTED | MERGED
    successor_symbol: Optional[str] = None
    notes: str = ""


class PointInTimeUniverse:
    """Queries equity constituents valid on historical dates and reports survivorship gaps."""

    def __init__(self, constituents: Optional[List[UniverseConstituent]] = None):
        self._constituents: Dict[str, UniverseConstituent] = {}
        for item in constituents or default_indian_universe_records():
            self.register(item)

    def register(self, record: UniverseConstituent) -> None:
        sym = format_nse_symbol(record.symbol)
        self._constituents[sym] = record.model_copy(update={"symbol": sym})

    def constituents_at(self, as_of: date, sector: Optional[str] = None) -> List[UniverseConstituent]:
        """Returns ONLY symbols actively listed on `as_of` (listing_date <= as_of < delisting_date)."""
        out: List[UniverseConstituent] = []
        for item in self._constituents.values():
            if item.listing_date > as_of:
                continue
            if item.delisting_date is not None and as_of >= item.delisting_date:
                continue
            if sector and item.sector.lower() != sector.lower():
                continue
            out.append(item)
        return sorted(out, key=lambda x: x.symbol)

    def survivorship_audit(self, start_date: date, end_date: date) -> Dict[str, object]:
        """Quantifies merged/delisted and late-IPO symbols affecting [start_date, end_date]."""
        delisted_during = [
            c.symbol
            for c in self._constituents.values()
            if c.delisting_date is not None and start_date <= c.delisting_date <= end_date
        ]
        late_listings = [
            c.symbol
            for c in self._constituents.values()
            if start_date < c.listing_date <= end_date
        ]
        active_end = len(self.constituents_at(end_date))
        warnings: List[str] = []
        if delisted_during:
            warnings.append(
                f"{len(delisted_during)} constituents merged/delisted within window ({delisted_during}); "
                "using active-only lists introduces survivorship bias."
            )
        if late_listings:
            warnings.append(f"{len(late_listings)} symbols listed after window start ({late_listings}).")
        return {
            "total_registered": len(self._constituents),
            "active_at_end": active_end,
            "delisted_or_merged_in_window": delisted_during,
            "late_listings_in_window": late_listings,
            "warnings": warnings,
        }


def default_indian_universe_records() -> List[UniverseConstituent]:
    """Reference Indian equity universe including historical corporate transition examples."""
    return [
        UniverseConstituent(
            symbol="RELIANCE.NS", company_name="Reliance Industries Ltd", sector="Energy",
            listing_date=date(1995, 1, 1),
        ),
        UniverseConstituent(
            symbol="TCS.NS", company_name="Tata Consultancy Services Ltd", sector="IT",
            listing_date=date(2004, 8, 25),
        ),
        UniverseConstituent(
            symbol="INFY.NS", company_name="Infosys Ltd", sector="IT",
            listing_date=date(1995, 2, 1),
        ),
        UniverseConstituent(
            symbol="HDFCBANK.NS", company_name="HDFC Bank Ltd", sector="Financials",
            listing_date=date(1995, 11, 8),
        ),
        UniverseConstituent(
            symbol="ICICIBANK.NS", company_name="ICICI Bank Ltd", sector="Financials",
            listing_date=date(1997, 9, 17),
        ),
        UniverseConstituent(
            symbol="SBIN.NS", company_name="State Bank of India", sector="Financials",
            listing_date=date(1995, 1, 1),
        ),
        UniverseConstituent(
            symbol="HDFC.NS", company_name="Housing Development Finance Corp Ltd", sector="Financials",
            listing_date=date(1995, 1, 1), delisting_date=date(2023, 7, 13), status="MERGED",
            successor_symbol="HDFCBANK.NS", notes="Merged into HDFC Bank Ltd effective July 2023.",
        ),
        UniverseConstituent(
            symbol="MINDTREE.NS", company_name="Mindtree Ltd", sector="IT",
            listing_date=date(2007, 3, 7), delisting_date=date(2022, 11, 24), status="MERGED",
            successor_symbol="LTIM.NS", notes="Merged with L&T Infotech into LTIMindtree.",
        ),
        UniverseConstituent(
            symbol="IRFC.NS", company_name="Indian Railway Finance Corp Ltd", sector="Financials",
            listing_date=date(2021, 1, 29), notes="Post-2021 IPO listing.",
        ),
    ]
