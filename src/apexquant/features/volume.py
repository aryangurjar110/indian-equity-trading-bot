"""Causal volume anomaly, turnover, VWAP, and Amihud illiquidity features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from indian_equity_agent.indicators.technical import compute_vwap


def compute_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """Computes strictly causal turnover, volume z-score, VWAP, and Amihud illiquidity."""
    out = pd.DataFrame(index=df.index)
    c = df["close"].astype(float)
    v = df["volume"].astype(float)
    ret_1 = c.pct_change(1)

    vol_mean = v.rolling(20, min_periods=10).mean()
    vol_std = v.rolling(20, min_periods=10).std().replace(0, np.nan)
    out["volume_z_20"] = (v - vol_mean) / vol_std

    out["rupee_turnover"] = c * v
    turnover_m = (out["rupee_turnover"] / 1e6).replace(0, np.nan)
    out["amihud_illiq_20"] = (ret_1.abs() / turnover_m).rolling(20, min_periods=5).mean()
    out["vwap"] = compute_vwap(df)
    return out
