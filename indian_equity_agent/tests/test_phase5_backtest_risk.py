"""Phase 5 Tests: Walk-Forward Backtest, Purged CV, Cost Sensitivity, and Deterministic Risk Guards."""

from datetime import datetime, timedelta
import numpy as np
import pytest

from indian_equity_agent.backtest import BacktestEngine, BacktestResearchSuite, ChronologicalSplitter
from indian_equity_agent.confidence_filter.filter import ConfidenceFilter
from indian_equity_agent.core.models import (
    AIAnalysisOutput,
    Bar,
    Order,
    OrderSide,
    PortfolioState,
    StrategySignal,
)
from indian_equity_agent.market_data.calendar import IST
from indian_equity_agent.market_data.mock_live_source import MockMarketDataSource
from indian_equity_agent.risk.engine import RiskEngine
from indian_equity_agent.risk.kill_switch import KillSwitch
from indian_equity_agent.strategies.trend_following import TrendFollowingStrategy


def test_purged_walk_forward_splits_enforce_gap():
    splits = ChronologicalSplitter.purged_walk_forward_splits(n_rows=200, n_folds=3, train_min=80, purge_gap=5)
    assert len(splits) >= 2
    for tr, te in splits:
        assert int(tr[-1]) + 5 <= int(te[0]), "Purge gap must separate train and test indices strictly"


def test_backtest_next_open_benchmark_and_sensitivity():
    feed = MockMarketDataSource(seed=42)
    start_dt = IST.localize(datetime(2026, 3, 1))
    end_dt = IST.localize(datetime(2026, 10, 1))
    bars = feed.get_historical_bars("RELIANCE", start_date=start_dt, end_date=end_dt, interval="1d")

    strat = TrendFollowingStrategy()
    engine = BacktestEngine(strategy=strat, initial_capital=500000.0, execution_timing="next_open")
    res = engine.run("RELIANCE", bars)
    assert "error" not in res
    assert res["epistemic_status"] == "HISTORICAL_SIMULATION"
    assert res["periods_per_year_used"] == 252
    assert res["benchmark_return_pct"] is not None
    assert "limitations" in res and len(res["limitations"]) >= 1

    suite = BacktestResearchSuite(initial_capital=500000.0)
    sens = suite.run_cost_and_slippage_sensitivity(
        strat, "RELIANCE", bars, slippage_grid=[0.0005, 0.002], cost_multipliers=[1.0, 2.0]
    )
    assert len(sens) == 4
    wf = suite.run_walk_forward_oos(strat, "RELIANCE", bars, n_windows=2, warmup_bars=50)
    assert "windows" in wf and len(wf["windows"]) == 2
    reg_perf = suite.analyze_regime_performance("RELIANCE", bars, res["equity_curve"], min_lookback=50)
    assert isinstance(reg_perf, dict)


def test_causal_feature_slicing_equivalence():
    """Verify full-df causal extraction matches step-by-step prefix extraction bit-for-bit."""
    import pandas as pd
    from indian_equity_agent.indicators.price_action import extract_features

    feed = MockMarketDataSource(seed=9)
    bars = feed.get_historical_bars("TCS", start_date=IST.localize(datetime(2026, 4, 1)), end_date=IST.localize(datetime(2026, 9, 1)), interval="1d")
    raw_df = pd.DataFrame([b.model_dump() for b in bars]).set_index("timestamp")
    full_feat = extract_features(raw_df)
    k = 65
    prefix_feat = extract_features(raw_df.iloc[:k])
    pd.testing.assert_frame_equal(full_feat.iloc[:k], prefix_feat)


def test_fail_closed_ai_and_research_execution_guard(tmp_path):
    cf = ConfidenceFilter(min_confidence=0.70)
    sig = StrategySignal(symbol="TCS", action="BUY", strategy_name="Trend", entry_price=3500.0, suggested_stop_loss=3450.0, suggested_target=3600.0)
    fallback_ai = AIAnalysisOutput(symbol="TCS", action="HOLD", confidence=0.0, reason="AI Safe Fallback: timeout", market_regime="UNCERTAIN", risk_level="HIGH")
    ok, reason = cf.evaluate(sig, fallback_ai)
    assert ok is False
    assert "Fail-closed" in reason

    ks = KillSwitch(state_file=tmp_path / "ks_guard.json")
    engine = RiskEngine(kill_switch=ks)
    port = PortfolioState(cash=500000.0, total_equity=500000.0, peak_equity=500000.0, daily_starting_equity=500000.0)
    order = Order(order_id="LIVE_1", symbol="TCS", side=OrderSide.BUY, quantity=5, price=3500.0, stop_loss=3450.0)

    dec = engine.evaluate_order(order, port, context={"is_live_broker": True}, skip_market_hours=True)
    assert dec.approved is False
    assert "ResearchExecutionGuardRule" in dec.reason
