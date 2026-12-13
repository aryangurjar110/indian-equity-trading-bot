"""ApexQuant V2 Phase 8 Property-Based Tests powered by Hypothesis."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from apexquant.backtesting import VectorizedPortfolioEngine
from apexquant.core.schemas import CorporateActionRecord, ProductType
from apexquant.core.symbols import format_nse_symbol, normalize_symbol
from apexquant.market.corporate_actions import adjust_ohlcv_for_actions
from indian_equity_agent.execution.cost_calculator import IndianCostCalculator
from indian_equity_agent.market_data.calendar import IST


@hyp_settings(max_examples=40, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(
    qty=st.integers(min_value=1, max_value=2000),
    p_in=st.floats(min_value=10.0, max_value=15000.0, allow_nan=False, allow_infinity=False),
    p_out=st.floats(min_value=10.0, max_value=15000.0, allow_nan=False, allow_infinity=False),
    is_mis=st.booleans(),
    is_short=st.booleans(),
)
def test_property_indian_statutory_cost_accounting(qty, p_in, p_out, is_mis, is_short):
    calc = IndianCostCalculator()
    prod = ProductType.MIS if is_mis else ProductType.CNC
    res = calc.calculate_roundtrip_costs(qty, round(p_in, 2), round(p_out, 2), is_short=is_short, product=prod)
    assert res["total_charges"] >= 0.0
    assert res["brokerage"] >= 0.0
    assert res["gst"] >= 0.0
    assert res["net_pnl"] == pytest.approx(round(res["gross_pnl"] - res["total_charges"], 2), abs=0.05)
    assert res["total_charges"] == pytest.approx(
        round(res["brokerage"] + res.get("dp_charges", 0.0) + res["total_taxes"], 2), abs=0.05
    )


@hyp_settings(max_examples=40, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(raw=st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 ", min_size=1, max_size=12))
def test_property_symbol_normalization_idempotent(raw):
    clean = normalize_symbol(raw)
    if not clean:
        return
    nse = format_nse_symbol(clean)
    assert nse.endswith(".NS")
    assert normalize_symbol(nse) == clean
    assert format_nse_symbol(nse) == nse


@hyp_settings(max_examples=25, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(
    prices=st.lists(
        st.floats(min_value=50.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
        min_size=20,
        max_size=60,
    )
)
def test_property_zero_weight_flat_equity_invariant(prices):
    idx = pd.date_range("2025-01-01", periods=len(prices), freq="D", tz=IST)
    px = pd.DataFrame({"RELIANCE.NS": prices}, index=idx)
    w = pd.DataFrame({"RELIANCE.NS": np.zeros(len(prices))}, index=idx)
    vec = VectorizedPortfolioEngine(initial_capital=100000.0, one_way_cost_and_slippage_bps=10.0)
    res = vec.simulate_weights(px, w)
    assert res["final_capital"] == pytest.approx(100000.0, abs=1e-6)
    assert res["max_drawdown_pct"] == 0.0


@hyp_settings(max_examples=25, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(split_ratio=st.floats(min_value=1.5, max_value=10.0, allow_nan=False, allow_infinity=False))
def test_property_split_adjustment_preserves_ohlc_ordering(split_ratio):
    dates = pd.to_datetime([
        IST.localize(datetime(2025, 6, 1, 15, 30)),
        IST.localize(datetime(2025, 6, 2, 15, 30)),
        IST.localize(datetime(2025, 6, 3, 15, 30)),
    ])
    df = pd.DataFrame(
        {
            "open": [1000.0, 1010.0, 1000.0 / split_ratio],
            "high": [1020.0, 1030.0, 1020.0 / split_ratio],
            "low": [990.0, 1005.0, 990.0 / split_ratio],
            "close": [1010.0, 1020.0, 1010.0 / split_ratio],
            "volume": [1000, 1000, int(1000 * split_ratio)],
        },
        index=dates,
    )
    act = CorporateActionRecord(
        symbol="RELIANCE.NS",
        action_type="SPLIT",
        ex_date=dates[2].to_pydatetime(),
        ratio_or_amount=split_ratio,
    )
    adj, applied = adjust_ohlcv_for_actions(df, [act], adjust_dividends=False)
    assert applied is True
    assert all(adj["high"] >= adj[["open", "close"]].max(axis=1) - 1e-9)
    assert all(adj["low"] <= adj[["open", "close"]].min(axis=1) + 1e-9)
