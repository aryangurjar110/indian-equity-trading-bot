"""Corporate action adjustments (splits, bonuses, dividends) for Indian equities."""

from __future__ import annotations

from datetime import datetime
from typing import Iterable, Tuple

import numpy as np
import pandas as pd

from ..core.schemas import CorporateActionRecord


def adjust_ohlcv_for_actions(
    df: pd.DataFrame,
    actions: Iterable[CorporateActionRecord],
    adjust_dividends: bool = True,
) -> Tuple[pd.DataFrame, bool]:
    """Adjusts historical OHLC prices and volume backward from corporate action ex-dates.

    Uses standard backward adjustment so prices prior to an ex-date remain continuous:
      - SPLIT (ratio r, e.g., 2.0 for 2-for-1 split): prices /= r, volume *= r
      - BONUS (ratio b, e.g., 1.0 for 1:1 bonus): factor = 1 + b, prices /= factor, volume *= factor
      - DIVIDEND (cash D in INR): proportional factor = max(0.05, (C_prev - D) / C_prev)

    Returns (adjusted_dataframe, was_adjusted_flag).
    """
    if df.empty:
        return df.copy(), False

    work = df.copy().sort_index()
    if "adj_factor" not in work.columns:
        work["adj_factor"] = 1.0

    idx = work.index
    idx_tz = getattr(idx, "tz", None)
    sorted_actions = sorted(list(actions), key=lambda a: a.ex_date, reverse=True)
    applied = False

    for act in sorted_actions:
        if act.ratio_or_amount <= 0:
            continue
        ex_ts = pd.Timestamp(act.ex_date)
        if idx_tz is not None and ex_ts.tzinfo is None:
            ex_ts = ex_ts.tz_localize(idx_tz)
        elif idx_tz is not None:
            ex_ts = ex_ts.tz_convert(idx_tz)
        else:
            ex_ts = ex_ts.tz_localize(None)

        prior_mask = idx < ex_ts
        if not bool(np.any(prior_mask)):
            continue

        factor = 1.0
        vol_mult = 1.0
        if act.action_type == "SPLIT":
            factor = 1.0 / float(act.ratio_or_amount)
            vol_mult = float(act.ratio_or_amount)
        elif act.action_type == "BONUS":
            mult = 1.0 + float(act.ratio_or_amount)
            factor = 1.0 / mult
            vol_mult = mult
        elif act.action_type == "DIVIDEND" and adjust_dividends:
            prior_closes = work.loc[prior_mask, "close"].astype(float)
            if not prior_closes.empty:
                prev_close = float(prior_closes.iloc[-1])
                if prev_close > act.ratio_or_amount > 0:
                    factor = max(0.05, (prev_close - float(act.ratio_or_amount)) / prev_close)

        if abs(factor - 1.0) > 1e-9 or abs(vol_mult - 1.0) > 1e-9:
            for col in ("open", "high", "low", "close"):
                if col in work.columns:
                    work.loc[prior_mask, col] = work.loc[prior_mask, col].astype(float) * factor
            if vol_mult != 1.0 and "volume" in work.columns:
                work.loc[prior_mask, "volume"] = np.round(work.loc[prior_mask, "volume"].astype(float) * vol_mult).astype(int)
            work.loc[prior_mask, "adj_factor"] = work.loc[prior_mask, "adj_factor"].astype(float) * factor
            applied = True

    return work, applied


def match_action_ex_date(action_dt: datetime, bar_dt: datetime) -> bool:
    """Returns True when action ex-date calendar day matches the simulated bar date."""
    return action_dt.date() == bar_dt.date()
