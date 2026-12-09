"""Point-in-time O(N log E) corporate & macro event feature attachment."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from datetime import timedelta
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from ..core.schemas import MarketEventRecord


def _to_ns_epoch(ts: pd.Timestamp, ref_tz: object) -> int:
    t = pd.Timestamp(ts)
    if ref_tz is not None and t.tzinfo is None:
        t = t.tz_localize(ref_tz)  # type: ignore[arg-type]
    elif ref_tz is not None:
        t = t.tz_convert(ref_tz)  # type: ignore[arg-type]
    elif ref_tz is None and t.tzinfo is not None:
        t = t.tz_convert("Asia/Kolkata").tz_localize(None)
    elif ref_tz is None:
        t = t.tz_localize(None)
    if hasattr(t, "as_unit"):
        t = t.as_unit("ns")
    return int(t.value)


def attach_point_in_time_events(
    df: pd.DataFrame,
    events: List[MarketEventRecord],
    lookback_days: int = 5,
    novelty_days: int = 30,
) -> pd.DataFrame:
    """Joins classified event signals at bar t strictly for `publication_timestamp <= t` using binary search."""
    out = pd.DataFrame(index=df.index)
    out["event_count_5d"] = 0.0
    out["event_sentiment_mean_5d"] = 0.0
    out["event_sentiment_disagreement_5d"] = 0.0
    out["event_source_reliability_mean"] = 0.0
    out["event_novelty_score"] = 0.0
    out["earnings_surprise_latest"] = np.nan

    if not events or df.empty:
        return out

    idx = df.index
    idx_tz = getattr(idx, "tz", None)

    normalized: List[Tuple[int, MarketEventRecord]] = sorted(
        ((_to_ns_epoch(pd.Timestamp(ev.publication_timestamp), idx_tz), ev) for ev in events),
        key=lambda pair: pair[0],
    )
    pub_ns = [p for p, _ in normalized]
    ev_objs = [e for _, e in normalized]

    lb_ns = int(timedelta(days=lookback_days).total_seconds() * 1_000_000_000)
    nov_ns = int(timedelta(days=novelty_days).total_seconds() * 1_000_000_000)

    n = len(idx)
    c_count = np.zeros(n, dtype=float)
    c_sent = np.zeros(n, dtype=float)
    c_dis = np.zeros(n, dtype=float)
    c_rel = np.zeros(n, dtype=float)
    c_nov = np.zeros(n, dtype=float)
    c_surp = np.full(n, np.nan, dtype=float)

    for i, bar_ts in enumerate(idx):
        b_ns = _to_ns_epoch(pd.Timestamp(bar_ts), idx_tz)
        # Window strictly in (b_ns - lb_ns, b_ns]
        hi = bisect_right(pub_ns, b_ns)
        lo = bisect_right(pub_ns, b_ns - lb_ns)

        # Latest observed earnings surprise <= b_ns
        for k in range(hi - 1, -1, -1):
            surp: Optional[float] = ev_objs[k].earnings_surprise_pct
            if surp is not None:
                c_surp[i] = float(surp)
                break

        if hi <= lo:
            continue

        window_evs = ev_objs[lo:hi]
        c_count[i] = float(len(window_evs))
        weights = np.array([max(0.1, ev.source_reliability) for ev in window_evs], dtype=float)
        sents = np.array([ev.sentiment_score for ev in window_evs], dtype=float)
        c_sent[i] = float(np.average(sents, weights=weights))
        c_dis[i] = float(np.std(sents, ddof=1)) if len(sents) > 1 else 0.0
        c_rel[i] = float(np.mean(weights))

        latest_cat = window_evs[-1].event_category
        nov_lo = bisect_left(pub_ns, b_ns - nov_ns)
        strict_prior_hi = bisect_left(pub_ns, b_ns)
        prior_same = sum(1 for ev in ev_objs[nov_lo:strict_prior_hi] if ev.event_category == latest_cat)
        c_nov[i] = round(1.0 / (1.0 + prior_same), 4)

    out["event_count_5d"] = c_count
    out["event_sentiment_mean_5d"] = c_sent
    out["event_sentiment_disagreement_5d"] = c_dis
    out["event_source_reliability_mean"] = c_rel
    out["event_novelty_score"] = c_nov
    out["earnings_surprise_latest"] = c_surp
    return out
