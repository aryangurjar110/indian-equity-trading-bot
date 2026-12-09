"""Declarative Feature Registry tracking metadata, dependencies, missing policies, and causal checks."""

from __future__ import annotations

import math
from typing import Dict, List, Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from indian_equity_agent.data_platform.catalog import FundamentalSnapshot

from .._rust_backend import HAS_RUST_BACKEND, compute_market_features_rust_df
from ..core.schemas import MarketEventRecord
from ..core.versioning import hash_dict
from .events import attach_point_in_time_events
from .price import compute_price_features
from .volatility import compute_volatility_features
from .volume import compute_volume_features

FEATURE_VERSION = "quant-features-v2.0"


class FeatureDefinition(BaseModel):
    """Formal specification for a registered quantitative feature."""

    name: str
    group: Literal["price", "volume", "volatility", "contextual", "fundamentals", "events"]
    definition: str
    inputs: List[str]
    dependencies: List[str] = Field(default_factory=list)
    warmup_bars: int = Field(default=0, ge=0)
    missing_policy: Literal["nan_preserve", "zero_when_unobserved", "causal_ffill_only"] = "nan_preserve"
    strict_causal: bool = True
    version: str = FEATURE_VERSION


class FeatureRegistry:
    """Central catalog and causal feature matrix assembler for Indian equities research."""

    def __init__(self, periods_per_year: int = 252, use_rust: bool = True):
        self.periods_per_year = periods_per_year
        self.use_rust = bool(use_rust)
        self._definitions: Dict[str, FeatureDefinition] = {}
        self._register_defaults()

    def register(self, spec: FeatureDefinition) -> None:
        self._definitions[spec.name] = spec

    def list_features(self) -> List[FeatureDefinition]:
        return list(self._definitions.values())

    def get_catalog(self) -> Dict[str, str]:
        return {name: d.definition for name, d in self._definitions.items()}

    def version_hash(self) -> str:
        payload = {name: spec.model_dump() for name, spec in sorted(self._definitions.items())}
        return hash_dict(payload)[:16]

    def _register_defaults(self) -> None:
        specs = [
            FeatureDefinition(name="ret_1", group="price", definition="1-bar simple return (Close_t / Close_{t-1} - 1).", inputs=["close"], warmup_bars=1),
            FeatureDefinition(name="log_ret_1", group="price", definition="1-bar log return ln(Close_t / Close_{t-1}).", inputs=["close"], warmup_bars=1),
            FeatureDefinition(name="ret_5", group="price", definition="5-bar cumulative simple return.", inputs=["close"], warmup_bars=5),
            FeatureDefinition(name="ret_20", group="price", definition="20-bar cumulative simple return.", inputs=["close"], warmup_bars=20),
            FeatureDefinition(name="drawdown_20", group="price", definition="Current drawdown from trailing 20-bar high (<= 0).", inputs=["close"], warmup_bars=1),
            FeatureDefinition(name="rsi_14", group="price", definition="14-period causal Wilder RSI.", inputs=["close"], warmup_bars=14),
            FeatureDefinition(name="sma_20", group="price", definition="20-period causal simple moving average.", inputs=["close"], warmup_bars=20),
            FeatureDefinition(name="realized_vol_20", group="volatility", definition="Trailing 20-bar log-return std dev annualized by sqrt(periods_per_year).", inputs=["close"], dependencies=["log_ret_1"], warmup_bars=10),
            FeatureDefinition(name="rolling_vol_60", group="volatility", definition="Trailing 60-bar log-return std dev annualized.", inputs=["close"], dependencies=["log_ret_1"], warmup_bars=20),
            FeatureDefinition(name="parkinson_vol_20", group="volatility", definition="Range-based Parkinson volatility over trailing 20 bars.", inputs=["high", "low"], warmup_bars=10),
            FeatureDefinition(name="garman_klass_vol_20", group="volatility", definition="Range + open-close Garman-Klass volatility over trailing 20 bars.", inputs=["open", "high", "low", "close"], warmup_bars=10),
            FeatureDefinition(name="atr_14", group="volatility", definition="14-period Average True Range.", inputs=["high", "low", "close"], warmup_bars=14),
            FeatureDefinition(name="volume_z_20", group="volume", definition="Volume z-score relative to trailing 20-bar mean and std.", inputs=["volume"], warmup_bars=10),
            FeatureDefinition(name="rupee_turnover", group="volume", definition="Bar INR traded turnover (Close_t * Volume_t).", inputs=["close", "volume"], warmup_bars=0),
            FeatureDefinition(name="amihud_illiq_20", group="volume", definition="Trailing 20-bar Amihud illiquidity mean(|ret_1| / (turnover / 1e6)).", inputs=["close", "volume"], dependencies=["ret_1", "rupee_turnover"], warmup_bars=5),
            FeatureDefinition(name="vwap", group="volume", definition="Intraday cumulative session VWAP.", inputs=["high", "low", "close", "volume"], warmup_bars=1),
            FeatureDefinition(name="index_ret_1", group="contextual", definition="Benchmark index 1-bar return aligned strictly via causal forward-fill.", inputs=["benchmark_close"], missing_policy="causal_ffill_only", warmup_bars=1),
            FeatureDefinition(name="relative_strength_20", group="contextual", definition="Stock 20-bar return minus benchmark index 20-bar return.", inputs=["close", "benchmark_close"], dependencies=["ret_20"], warmup_bars=20),
            FeatureDefinition(name="rolling_beta_60", group="contextual", definition="Causal trailing 60-bar CAPM market beta Cov(r_i, r_m) / Var(r_m).", inputs=["close", "benchmark_close"], dependencies=["ret_1", "index_ret_1"], warmup_bars=20),
            FeatureDefinition(name="event_count_5d", group="events", definition="Count of events with publication_timestamp in (t-5d, t].", inputs=["market_events"], missing_policy="zero_when_unobserved"),
            FeatureDefinition(name="event_sentiment_mean_5d", group="events", definition="Reliability-weighted mean event sentiment published <= t.", inputs=["market_events"], missing_policy="zero_when_unobserved"),
            FeatureDefinition(name="event_sentiment_disagreement_5d", group="events", definition="Std dev of sentiment scores across events in (t-5d, t].", inputs=["market_events"], missing_policy="zero_when_unobserved"),
            FeatureDefinition(name="event_novelty_score", group="events", definition="1 / (1 + prior 30d same-category events before t).", inputs=["market_events"], missing_policy="zero_when_unobserved"),
            FeatureDefinition(name="earnings_surprise_latest", group="events", definition="Latest observed earnings surprise % published <= t (NaN if none).", inputs=["market_events"], missing_policy="nan_preserve"),
        ]
        for s in specs:
            self.register(s)

    def compute_market_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Computes price, volatility, and liquidity features in topological dependency order."""
        out = df.copy()
        if out.empty:
            for part in (
                compute_price_features(out),
                compute_volatility_features(out, periods_per_year=self.periods_per_year),
                compute_volume_features(out),
            ):
                for col in part.columns:
                    out[col] = part[col]
            return out

        if self.use_rust and HAS_RUST_BACKEND:
            part = compute_market_features_rust_df(out, periods_per_year=self.periods_per_year)
            for col in part.columns:
                out[col] = part[col]
            return out

        for part in (
            compute_price_features(out),
            compute_volatility_features(out, periods_per_year=self.periods_per_year),
            compute_volume_features(out),
        ):
            for col in part.columns:
                out[col] = part[col]
        return out

    def attach_contextual_features(
        self,
        feat_df: pd.DataFrame,
        benchmark_close: Optional[pd.Series] = None,
        sector_close: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """Aligns benchmark index & sector returns causally (ffill past values only)."""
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
            for col in ("index_ret_1", "index_ret_20", "index_vol_20", "relative_strength_20", "rolling_beta_60"):
                out[col] = np.nan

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
        """Attaches observed fundamentals strictly for index timestamps >= observation timestamp."""
        out = feat_df.copy()
        for col in ("fund_pe", "fund_pb", "fund_profit_margin", "fund_rev_growth", "fund_roe"):
            out[col] = np.nan
        out["fund_available"] = 0.0

        if fundamental and fundamental.available:
            obs_ts = pd.Timestamp(fundamental.observed_at)
            idx = out.index
            idx_tz = getattr(idx, "tz", None)
            if idx_tz is not None and obs_ts.tzinfo is None:
                obs_ts = obs_ts.tz_localize(idx_tz)
            elif idx_tz is not None:
                obs_ts = obs_ts.tz_convert(idx_tz)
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
        """Joins point-in-time events via O(N log E) binary search without future publication leaks."""
        out = feat_df.copy()
        ev_df = attach_point_in_time_events(out, events=events, lookback_days=lookback_days)
        for col in ev_df.columns:
            out[col] = ev_df[col]
        return out

    def build_feature_matrix(
        self,
        df: pd.DataFrame,
        benchmark_close: Optional[pd.Series] = None,
        sector_close: Optional[pd.Series] = None,
        fundamental: Optional[FundamentalSnapshot] = None,
        events: Optional[List[MarketEventRecord]] = None,
    ) -> pd.DataFrame:
        """Constructs complete causal quantitative feature matrix across all domains."""
        f = self.compute_market_features(df)
        f = self.attach_contextual_features(f, benchmark_close=benchmark_close, sector_close=sector_close)
        f = self.attach_fundamental_features(f, fundamental=fundamental)
        f = self.attach_event_features(f, events=events or [])
        return f
