"""Causal Quantitative Feature Engineering Engine for Indian Equities.

All features are computed strictly from historical data observed up to and including
bar timestamp `t` (zero look-ahead leakage). Missing fundamentals/events stay NaN
or explicit unpopulated indicators rather than being fabricated.
"""

from __future__ import annotations

import math
from datetime import timedelta
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from ..core.research_models import MarketEventRecord
from ..data_platform.catalog import FundamentalSnapshot
from ..indicators.technical import compute_atr, compute_rsi, compute_sma, compute_vwap

FEATURE_VERSION = "quant-features-v1.0"

FEATURE_CATALOG: Dict[str, str] = {
    "ret_1": "1-bar simple return (Close_t / Close_{t-1} - 1).",
    "log_ret_1": "1-bar logarithmic return ln(Close_t / Close_{t-1}).",
    "ret_5": "5-bar cumulative simple return.",
    "ret_20": "20-bar cumulative simple return (momentum proxy).",
    "realized_vol_20": "Trailing 20-bar log-return std dev annualized by sqrt(periods_per_year).",
    "rolling_vol_60": "Trailing 60-bar log-return std dev annualized.",
    "parkinson_vol_20": "Range-based Parkinson volatility sqrt(mean(ln(H/L)^2) / (4*ln(2))) annualized.",
    "volume_z_20": "Volume anomaly z-score relative to trailing 20-bar mean and std.",
    "drawdown_20": "Current drawdown from trailing 20-bar rolling high (<= 0).",
    "rupee_turnover": "Bar dollar/rupee turnover Close_t * Volume_t.",
    "amihud_illiq_20": "Trailing 20-bar Amihud illiquidity proxy mean(|ret_1| / (turnover / 1e6)).",
    "index_ret_1": "Benchmark index 1-bar return aligned strictly at or prior to bar timestamp.",
    "relative_strength_20": "Stock 20-bar return minus benchmark index 20-bar return.",
    "rolling_beta_60": "Causal trailing 60-bar CAPM market beta Cov(r_i, r_m) / Var(r_m).",
    "event_count_5d": "Count of point-in-time verified/published events with pub_ts in (t-5d, t].",
    "event_sentiment_mean_5d": "Reliability-weighted mean event sentiment score published <= t.",
    "event_sentiment_disagreement_5d": "Std dev of sentiment scores across events in (t-5d, t].",
    "event_novelty_score": "Inverse frequency novelty (1 / (1 + count of same category in prior 30d)).",
    "earnings_surprise_latest": "Latest earnings surprise % published <= t (NaN if none).",
}


class QuantFeatureEngine:
    """Point-in-time feature builder separating market, fundamental, event, and contextual factors."""

    def __init__(self, periods_per_year: int = 252):
        self.periods_per_year = periods_per_year

    def compute_market_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Computes strictly causal price, volatility, drawdown, and liquidity features."""
        out = df.copy()
        c = out["close"].astype(float)
        h = out["high"].astype(float)
        l = out["low"].astype(float)
        v = out["volume"].astype(float)

        out["ret_1"] = c.pct_change(1)
        out["log_ret_1"] = np.log(c / c.shift(1))
        out["ret_5"] = c.pct_change(5)
        out["ret_20"] = c.pct_change(20)

        ann = math.sqrt(self.periods_per_year)
        out["realized_vol_20"] = out["log_ret_1"].rolling(20, min_periods=10).std() * ann
        out["rolling_vol_60"] = out["log_ret_1"].rolling(60, min_periods=20).std() * ann

        hl_ratio = np.log((h / l.replace(0, np.nan)).clip(lower=1.0))
        park_sq = (hl_ratio ** 2) / (4.0 * math.log(2.0))
        out["parkinson_vol_20"] = np.sqrt(park_sq.rolling(20, min_periods=10).mean()) * ann

        vol_mean = v.rolling(20, min_periods=10).mean()
        vol_std = v.rolling(20, min_periods=10).std().replace(0, np.nan)
        out["volume_z_20"] = (v - vol_mean) / vol_std

        roll_high = c.rolling(20, min_periods=1).max()
        out["drawdown_20"] = (c / roll_high.replace(0, np.nan)) - 1.0

        out["rupee_turnover"] = c * v
        turnover_m = (out["rupee_turnover"] / 1e6).replace(0, np.nan)
        out["amihud_illiq_20"] = (out["ret_1"].abs() / turnover_m).rolling(20, min_periods=5).mean()

        out["rsi_14"] = compute_rsi(c, 14)
        out["atr_14"] = compute_atr(h, l, c, 14)
        out["sma_20"] = compute_sma(c, 20)
        out["vwap"] = compute_vwap(out)
        return out

    def attach_contextual_features(
        self,
        feat_df: pd.DataFrame,
        benchmark_close: Optional[pd.Series] = None,
        sector_close: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """Aligns benchmark index & sector returns causally (merge_asof backward only)."""
        out = feat_df.copy()
        if benchmark_close is not None and not benchmark_close.empty:
            bm = benchmark_close.sort_index().astype(float)
            bm_df = pd.DataFrame({
                "index_close": bm,
                "index_ret_1": bm.pct_change(1),
                "index_ret_20": bm.pct_change(20),
                "index_vol_20": np.log(bm / bm.shift(1)).rolling(20, min_periods=10).std() * math.sqrt(self.periods_per_year),
            })
            aligned = bm_df.reindex(out.index, method="ffill")
            for col in aligned.columns:
                out[col] = aligned[col]
            out["relative_strength_20"] = out["ret_20"] - out["index_ret_20"]

            cov = out["ret_1"].rolling(60, min_periods=20).cov(out["index_ret_1"])
            var_m = out["index_ret_1"].rolling(60, min_periods=20).var().replace(0, np.nan)
            out["rolling_beta_60"] = cov / var_m
        else:
            out["index_ret_1"] = np.nan
            out["index_ret_20"] = np.nan
            out["index_vol_20"] = np.nan
            out["relative_strength_20"] = np.nan
            out["rolling_beta_60"] = np.nan

        if sector_close is not None and not sector_close.empty:
            sec = sector_close.sort_index().astype(float)
            sec_ret20 = sec.pct_change(20).reindex(out.index, method="ffill")
            out["sector_ret_20"] = sec_ret20
            out["relative_to_sector_20"] = out["ret_20"] - sec_ret20
        else:
            out["sector_ret_20"] = np.nan
            out["relative_to_sector_20"] = np.nan
        return out

    def attach_fundamental_features(
        self,
        feat_df: pd.DataFrame,
        fundamental: Optional[FundamentalSnapshot] = None,
    ) -> pd.DataFrame:
        """Attaches observed fundamentals only for timestamps >= observation time (never back-dated)."""
        out = feat_df.copy()
        cols = ["fund_pe", "fund_pb", "fund_profit_margin", "fund_rev_growth", "fund_roe", "fund_available"]
        for col in cols:
            out[col] = np.nan
        out["fund_available"] = 0.0

        if fundamental and fundamental.available:
            obs_ts = pd.Timestamp(fundamental.observed_at)
            idx = out.index
            if getattr(idx, "tz", None) is not None and obs_ts.tzinfo is None:
                obs_ts = obs_ts.tz_localize(idx.tz)
            elif getattr(idx, "tz", None) is not None:
                obs_ts = obs_ts.tz_convert(idx.tz)
            else:
                obs_ts = obs_ts.tz_localize(None)

            mask = idx >= obs_ts
            out.loc[mask, "fund_pe"] = fundamental.pe_ratio if fundamental.pe_ratio is not None else np.nan
            out.loc[mask, "fund_pb"] = fundamental.pb_ratio if fundamental.pb_ratio is not None else np.nan
            out.loc[mask, "fund_profit_margin"] = fundamental.profit_margin if fundamental.profit_margin is not None else np.nan
            out.loc[mask, "fund_rev_growth"] = fundamental.revenue_growth_yoy if fundamental.revenue_growth_yoy is not None else np.nan
            out.loc[mask, "fund_roe"] = fundamental.roe if fundamental.roe is not None else np.nan
            out.loc[mask, "fund_available"] = 1.0
        return out

    def attach_event_features(
        self,
        feat_df: pd.DataFrame,
        events: List[MarketEventRecord],
        lookback_days: int = 5,
    ) -> pd.DataFrame:
        """Joins event features using strictly `publication_timestamp <= t` to avoid look-ahead leakage."""
        out = feat_df.copy()
        out["event_count_5d"] = 0.0
        out["event_sentiment_mean_5d"] = 0.0
        out["event_sentiment_disagreement_5d"] = 0.0
        out["event_source_reliability_mean"] = 0.0
        out["event_novelty_score"] = 0.0
        out["earnings_surprise_latest"] = np.nan

        if not events or out.empty:
            return out

        idx = out.index
        idx_tz = getattr(idx, "tz", None)
        normalized: List[Tuple[pd.Timestamp, MarketEventRecord]] = []
        for ev in events:
            pts = pd.Timestamp(ev.publication_timestamp)
            if idx_tz is not None and pts.tzinfo is None:
                pts = pts.tz_localize(idx_tz)
            elif idx_tz is not None:
                pts = pts.tz_convert(idx_tz)
            else:
                pts = pts.tz_localize(None)
            normalized.append((pts, ev))

        normalized.sort(key=lambda x: x[0])
        lb_delta = timedelta(days=lookback_days)
        nov_delta = timedelta(days=30)

        for i, bar_ts in enumerate(idx):
            b_ts = pd.Timestamp(bar_ts)
            window_evs = [ev for pts, ev in normalized if (b_ts - lb_delta) < pts <= b_ts]
            if not window_evs:
                continue
            out.iat[i, out.columns.get_loc("event_count_5d")] = float(len(window_evs))
            weights = np.array([max(0.1, ev.source_reliability) for ev in window_evs], dtype=float)
            sents = np.array([ev.sentiment_score for ev in window_evs], dtype=float)
            out.iat[i, out.columns.get_loc("event_sentiment_mean_5d")] = float(np.average(sents, weights=weights))
            out.iat[i, out.columns.get_loc("event_sentiment_disagreement_5d")] = float(np.std(sents, ddof=1)) if len(sents) > 1 else 0.0
            out.iat[i, out.columns.get_loc("event_source_reliability_mean")] = float(np.mean(weights))

            latest_ev = window_evs[-1]
            prior_same_cat = sum(
                1
                for pts, ev in normalized
                if (b_ts - nov_delta) <= pts < b_ts and ev.event_category == latest_ev.event_category
            )
            out.iat[i, out.columns.get_loc("event_novelty_score")] = round(1.0 / (1.0 + prior_same_cat), 4)

            surprises = [ev.earnings_surprise_pct for pts, ev in normalized if pts <= b_ts and ev.earnings_surprise_pct is not None]
            if surprises:
                out.iat[i, out.columns.get_loc("earnings_surprise_latest")] = float(surprises[-1])

        return out

    def build_feature_matrix(
        self,
        df: pd.DataFrame,
        benchmark_close: Optional[pd.Series] = None,
        sector_close: Optional[pd.Series] = None,
        fundamental: Optional[FundamentalSnapshot] = None,
        events: Optional[List[MarketEventRecord]] = None,
    ) -> pd.DataFrame:
        """Constructs complete causal quantitative feature table for modeling & research."""
        f = self.compute_market_features(df)
        f = self.attach_contextual_features(f, benchmark_close=benchmark_close, sector_close=sector_close)
        f = self.attach_fundamental_features(f, fundamental=fundamental)
        f = self.attach_event_features(f, events=events or [])
        return f
