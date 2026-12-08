"""ApexQuant V2 Phase 5 Tests: Multi-Asset Ledger, Corporate Actions, Differential Event vs Vectorized Parity."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from apexquant.backtesting import (
    MultiAssetEventBacktester,
    MultiAssetPortfolioLedger,
    VectorizedPortfolioEngine,
)
from apexquant.core.schemas import Bar, CorporateActionRecord
from indian_equity_agent.market_data.calendar import IST
from indian_equity_agent.market_data.mock_live_source import MockMarketDataSource


def test_multi_asset_ledger_corporate_actions_and_accounting():
    ledger = MultiAssetPortfolioLedger(initial_capital=100000.0, slippage_pct=0.0, cost_multiplier=0.0)
    t0 = IST.localize(datetime(2025, 4, 1, 9, 15))
    fill = ledger.execute_target_shares(t0, "RELIANCE.NS", 10, ref_price=2000.0)
    assert fill is not None
    assert ledger.cash == pytest.approx(80000.0)
    assert ledger.holdings["RELIANCE.NS"].shares == 10
    assert ledger.total_equity == pytest.approx(100000.0)

    # 2:1 Split preserves exact equity
    ledger.apply_corporate_action(
        CorporateActionRecord(symbol="RELIANCE.NS", action_type="SPLIT", ex_date=t0 + timedelta(days=1), ratio_or_amount=2.0)
    )
    assert ledger.holdings["RELIANCE.NS"].shares == 20
    assert ledger.holdings["RELIANCE.NS"].avg_cost == pytest.approx(1000.0)
    assert ledger.holdings["RELIANCE.NS"].last_price == pytest.approx(1000.0)
    assert ledger.total_equity == pytest.approx(100000.0)

    # ₹15 dividend credits 20 * 15 = ₹300 cash
    div_cash = ledger.apply_corporate_action(
        CorporateActionRecord(symbol="RELIANCE.NS", action_type="DIVIDEND", ex_date=t0 + timedelta(days=2), ratio_or_amount=15.0)
    )
    assert div_cash == pytest.approx(300.0)
    assert ledger.cash == pytest.approx(80300.0)
    assert ledger.dividends_received == pytest.approx(300.0)


def test_event_backtester_and_vectorized_parity_and_zero_leakage():
    src = MockMarketDataSource(seed=99)
    end_dt = IST.localize(datetime(2026, 4, 15, 15, 30))
    start_dt = end_dt - timedelta(days=220)
    bars_a = src.get_historical_bars("RELIANCE.NS", start_date=start_dt, end_date=end_dt, interval="1d")
    bars_b = src.get_historical_bars("TCS.NS", start_date=start_dt, end_date=end_dt, interval="1d")

    df_a = pd.DataFrame([b.model_dump() for b in bars_a]).set_index("timestamp")
    df_b = pd.DataFrame([b.model_dump() for b in bars_b]).set_index("timestamp")
    close_mat = pd.concat([df_a["close"].rename("RELIANCE.NS"), df_b["close"].rename("TCS.NS")], axis=1).dropna()

    vec = VectorizedPortfolioEngine(initial_capital=500000.0, one_way_cost_and_slippage_bps=0.0)
    sweep = vec.run_ema_crossover_grid(close_mat, fast_windows=[5, 10], slow_windows=[20, 40])
    assert len(sweep) == 4

    # Parity check on single-asset continuous next_open/close trend signal (zero fee baseline)
    single_bars = [
        Bar(
            symbol="RELIANCE.NS",
            timestamp=b.timestamp,
            open=b.close,
            high=max(b.close, b.high),
            low=min(b.close, b.low),
            close=b.close,
            volume=10000000,
        )
        for b in bars_a
    ]

    def _ema_weights(ts, hist, _ledger):
        df = hist["RELIANCE.NS"]
        f = df["close"].ewm(span=5, adjust=False).mean().iloc[-1]
        s = df["close"].ewm(span=20, adjust=False).mean().iloc[-1]
        return {"RELIANCE.NS": 0.90 if f > s else 0.0}

    ev_bt = MultiAssetEventBacktester(
        initial_capital=500000.0,
        slippage_pct=0.0,
        cost_multiplier=0.0,
        max_position_weight=1.0,
        max_bar_participation_pct=1.0,
        warmup_bars=30,
    )
    ev_res = ev_bt.run({"RELIANCE.NS": single_bars}, _ema_weights)

    single_px = pd.DataFrame({"RELIANCE.NS": [b.close for b in single_bars]}, index=[b.timestamp for b in single_bars])
    sig_df = pd.DataFrame(
        {
            "RELIANCE.NS": np.where(
                single_px["RELIANCE.NS"].ewm(span=5, adjust=False).mean()
                > single_px["RELIANCE.NS"].ewm(span=20, adjust=False).mean(),
                0.90,
                0.0,
            )
        },
        index=single_px.index,
    )
    # Zero weights cleanly during warmup
    sig_df.iloc[:30] = 0.0
    vec_res = vec.simulate_weights(single_px.iloc[30:], sig_df.iloc[30:])
    assert abs(ev_res["return_pct"] - vec_res["return_pct"]) < 0.75

    # Future leakage check: alter final 15 bars -> earlier fills stay identical
    corrupt_bars = [b.model_copy() for b in single_bars]
    for k in range(len(corrupt_bars) - 15, len(corrupt_bars)):
        corrupt_bars[k].close *= 3.0
        corrupt_bars[k].open *= 3.0
        corrupt_bars[k].high *= 3.0
        corrupt_bars[k].low *= 3.0
    ev_corrupt = ev_bt.run({"RELIANCE.NS": corrupt_bars}, _ema_weights)
    cutoff_ts = single_bars[-16].timestamp
    orig_early = [round(x, 2) for x in ev_res["equity_curve"][:-15]]
    corr_early = [round(x, 2) for x in ev_corrupt["equity_curve"][:-15]]
    assert orig_early == corr_early
    assert cutoff_ts is not None
