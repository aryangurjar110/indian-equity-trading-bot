"""OHLCV quality auditor detecting duplicates, missing cells, OHLC violations, staleness, and outlier jumps."""

from __future__ import annotations

from datetime import datetime
from typing import Iterable, List, Optional, Tuple
import numpy as np
import pandas as pd

from indian_equity_agent.market_data.calendar import IndianMarketCalendar
from ..._rust_backend import HAS_RUST_BACKEND, get_rust_module
from ...core.schemas import CorporateActionRecord, DataQualityReport


def audit_ohlcv_dataframe(
    symbol: str,
    df: pd.DataFrame,
    provider: str,
    dataset_version: str,
    expected_rows: Optional[int] = None,
    stale_threshold_seconds: float = 86400.0 * 3,
    reference_time: Optional[datetime] = None,
    outlier_jump_pct: float = 0.22,
    known_actions: Optional[Iterable[CorporateActionRecord]] = None,
    use_rust: bool = True,
) -> Tuple[pd.DataFrame, DataQualityReport]:
    """Audits and normalizes OHLCV frames without fabricating missing rows."""
    warnings: List[str] = []
    if df.empty:
        report = DataQualityReport(
            symbol=symbol,
            dataset_version=dataset_version,
            provider=provider,
            row_count=0,
            source_completeness_pct=0.0,
            is_stale=True,
            warnings=["Empty dataset retrieved from provider"],
        )
        return df.copy(), report

    work = df.copy()
    work.index = pd.to_datetime(work.index)
    if work.index.tz is None:
        work.index = work.index.tz_localize("Asia/Kolkata")
    else:
        work.index = work.index.tz_convert("Asia/Kolkata")

    non_mono = (
        int((work.index.to_series().diff().dropna() < pd.Timedelta(0)).sum())
        if len(work) > 1
        else 0
    )
    dup_count = int(work.index.duplicated().sum())
    if dup_count > 0:
        warnings.append(f"Detected and removed {dup_count} duplicate timestamp rows.")
        work = work[~work.index.duplicated(keep="last")]

    if not work.index.is_monotonic_increasing:
        work = work.sort_index()
        warnings.append("Input timestamps were non-monotonic; sorted chronologically.")

    numeric_cols = [c for c in ("open", "high", "low", "close", "volume") if c in work.columns]
    rs_mod = get_rust_module()
    if (
        use_rust
        and HAS_RUST_BACKEND
        and rs_mod is not None
        and len(numeric_cols) == 5
        and not work.empty
    ):
        ts_ns = work.index.as_unit("ns").asi8
        audit_res = rs_mod.audit_ohlcv_arrays_rs(
            np.ascontiguousarray(ts_ns, dtype=np.int64),
            np.ascontiguousarray(work["open"], dtype=np.float64),
            np.ascontiguousarray(work["high"], dtype=np.float64),
            np.ascontiguousarray(work["low"], dtype=np.float64),
            np.ascontiguousarray(work["close"], dtype=np.float64),
            np.ascontiguousarray(work["volume"], dtype=np.float64),
            float(outlier_jump_pct),
        )
        missing_count = int(audit_res["missing_cell_count"])
        total_cells = max(1, len(work) * len(numeric_cols))
        missing_pct = round(missing_count / total_cells * 100.0, 2)
        if missing_count > 0:
            warnings.append(f"Found {missing_count} missing OHLCV cells ({missing_pct}%).")

        invalid_arr = np.asarray(audit_res["invalid_mask"], dtype=bool)
        invalid_count = int(invalid_arr.sum())
        # Map jump indices back cleanly to original work index before filtering
        jump_orig_positions = [int(idx) for idx in audit_res["jump_indices"]]
        jump_timestamps = [work.index[idx] for idx in jump_orig_positions]
        if invalid_count > 0:
            warnings.append(f"Excluded {invalid_count} rows failing OHLC structural integrity invariants.")
            work = work.iloc[~invalid_arr]

        action_dates = {a.ex_date.date() for a in (known_actions or [])}
        unexplained = [ts for ts in jump_timestamps if ts.date() not in action_dates]
        outlier_jump_count = len(unexplained)
        if outlier_jump_count > 0:
            warnings.append(
                f"Detected {outlier_jump_count} unexplained adjacent close jumps > {outlier_jump_pct*100:.0f}% "
                "(check for unadjusted splits/bonuses or corrupted vendor bars)."
            )
    else:
        missing_count = int(work[numeric_cols].isna().sum().sum())
        total_cells = max(1, len(work) * len(numeric_cols))
        missing_pct = round(missing_count / total_cells * 100.0, 2)
        if missing_count > 0:
            warnings.append(f"Found {missing_count} missing OHLCV cells ({missing_pct}%).")

        invalid_mask = (
            work[numeric_cols].isna().any(axis=1)
            | (work["open"] <= 0)
            | (work["high"] <= 0)
            | (work["low"] <= 0)
            | (work["close"] <= 0)
            | (work["high"] < work["low"])
            | (work["high"] < work[["open", "close"]].max(axis=1))
            | (work["low"] > work[["open", "close"]].min(axis=1))
            | (work["volume"] < 0)
        )
        invalid_count = int(invalid_mask.fillna(True).sum())
        if invalid_count > 0:
            warnings.append(f"Excluded {invalid_count} rows failing OHLC structural integrity invariants.")
            work = work[~invalid_mask.fillna(True)]

        # Unexplained single-bar jump audit (distinguishing likely unadjusted splits or corrupted ticks)
        action_dates = {a.ex_date.date() for a in (known_actions or [])}
        outlier_jump_count = 0
        if len(work) > 1:
            pct_moves = work["close"].astype(float).pct_change(fill_method=None).abs()
            jump_idx = pct_moves[pct_moves > outlier_jump_pct].index
            unexplained = [ts for ts in jump_idx if ts.date() not in action_dates]
            outlier_jump_count = len(unexplained)
            if outlier_jump_count > 0:
                warnings.append(
                    f"Detected {outlier_jump_count} unexplained adjacent close jumps > {outlier_jump_pct*100:.0f}% "
                    "(check for unadjusted splits/bonuses or corrupted vendor bars)."
                )

    ref_dt = IndianMarketCalendar.to_ist(reference_time or IndianMarketCalendar.now_ist())
    stale_age: Optional[float] = None
    is_stale = False
    if not work.empty:
        last_ts = work.index[-1].to_pydatetime()
        stale_age = round((ref_dt - last_ts).total_seconds(), 2)
        if stale_age > stale_threshold_seconds:
            is_stale = True
            warnings.append(f"Latest observation is {stale_age:.0f}s old (> threshold {stale_threshold_seconds:.0f}s).")

    # If caller omitted expected_rows on daily series, approximate NSE trading days in span
    inferred_expected = expected_rows
    if inferred_expected is None and len(work) >= 2:
        span_days = pd.date_range(work.index[0].date(), work.index[-1].date(), freq="D")
        dt_gap = (work.index[1] - work.index[0]).total_seconds()
        if dt_gap >= 80000:
            inferred_expected = sum(1 for d in span_days if IndianMarketCalendar.is_trading_day(d.date()))

    completeness = 100.0
    if inferred_expected and inferred_expected > 0:
        completeness = round(min(100.0, (len(work) / inferred_expected) * 100.0), 2)

    report = DataQualityReport(
        symbol=symbol,
        dataset_version=dataset_version,
        provider=provider,
        row_count=int(len(work)),
        missing_value_count=missing_count,
        missingness_pct=missing_pct,
        duplicate_timestamp_count=dup_count,
        invalid_ohlc_count=invalid_count,
        outlier_jump_count=outlier_jump_count,
        non_monotonic_timestamp_count=non_mono,
        stale_age_seconds=stale_age,
        is_stale=is_stale,
        source_completeness_pct=completeness,
        warnings=warnings,
    )
    return work, report
