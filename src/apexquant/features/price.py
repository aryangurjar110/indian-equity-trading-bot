"""Causal price, momentum, drawdown, and trend features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from indian_equity_agent.indicators.technical import compute_rsi, compute_sma


def compute_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Computes strictly causal close-based returns, drawdowns, SMA, and RSI."""
    out = pd.DataFrame(index=df.index)
    c = df["close"].astype(float)
    out["ret_1"] = c.pct_change(1)
    out["log_ret_1"] = np.log(c / c.shift(1))
    out["ret_5"] = c.pct_change(5)
    out["ret_20"] = c.pct_change(20)
    roll_high = c.rolling(20, min_periods=1).max()
    out["drawdown_20"] = (c / roll_high.replace(0, np.nan)) - 1.0
    out["rsi_14"] = compute_rsi(c, 14)
    out["sma_20"] = compute_sma(c, 20)
    return out
