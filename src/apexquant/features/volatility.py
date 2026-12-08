"""Causal realized, Parkinson, Garman-Klass range-based, and ATR volatility features."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from indian_equity_agent.indicators.technical import compute_atr


def compute_volatility_features(df: pd.DataFrame, periods_per_year: int = 252) -> pd.DataFrame:
    """Computes strictly causal volatility estimators without backward fill leakage."""
    out = pd.DataFrame(index=df.index)
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    low_s = df["low"].astype(float)
    c = df["close"].astype(float)

    ann = math.sqrt(max(1, periods_per_year))
    log_ret = np.log(c / c.shift(1))
    out["realized_vol_20"] = log_ret.rolling(20, min_periods=10).std() * ann
    out["rolling_vol_60"] = log_ret.rolling(60, min_periods=20).std() * ann

    hl_ratio = np.log((h / low_s.replace(0, np.nan)).clip(lower=1.0))
    park_sq = (hl_ratio ** 2) / (4.0 * math.log(2.0))
    out["parkinson_vol_20"] = np.sqrt(park_sq.rolling(20, min_periods=10).mean()) * ann

    # Causal Garman-Klass range estimator
    co_ratio = np.log((c / o.replace(0, np.nan)).clip(lower=1e-6))
    gk_var = 0.5 * (hl_ratio ** 2) - (2.0 * math.log(2.0) - 1.0) * (co_ratio ** 2)
    out["garman_klass_vol_20"] = np.sqrt(gk_var.clip(lower=0.0).rolling(20, min_periods=10).mean()) * ann

    out["atr_14"] = compute_atr(h, low_s, c, 14)
    return out
