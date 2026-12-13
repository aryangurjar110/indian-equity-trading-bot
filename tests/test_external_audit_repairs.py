"""Comprehensive regression tests verifying repairs for all mathematical, statistical,
backtest-realism, security, AEE containment, and hygiene bugs flagged in external audit.
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from starlette.requests import Request
from starlette.responses import JSONResponse

from apexquant.aee.contracts import BudgetPolicy, PatchEdit
from apexquant.aee.security import AEESecurityGuard
from apexquant.api.credentials import EncryptedCredentialVault
from apexquant.api.security import RateLimitMiddleware, check_write_origin_authorized
from apexquant.core.config import settings
from apexquant.data.storage import AnalyticalDatasetStore, MetadataStore
from apexquant.falsify import ApexQuantFalsifyEngine
from apexquant.research.validation import ChronologicalSplitter
from indian_equity_agent.backtest.metrics import calculate_performance_metrics
from indian_equity_agent.core.models import Order, OrderSide, OrderType, Position, ProductType
from indian_equity_agent.data_platform import MarketDataPipeline
from indian_equity_agent.execution.cost_calculator import IndianCostCalculator
from indian_equity_agent.execution.paper_broker import PaperBroker
from indian_equity_agent.market_data.calendar import IST
from indian_equity_agent.market_data.mock_live_source import MockMarketDataSource
from indian_equity_agent.monitoring.exit_manager import ExitManager
from indian_equity_agent.research import ExperimentTracker, StatisticalResearchEngine
from indian_equity_agent.risk.engine import RiskEngine
from indian_equity_agent.risk.kill_switch import KillSwitch
from indian_equity_agent.strategies.evolution import StrategyEvolutionEngine


def test_paper_broker_daily_session_reset_and_net_pnl_risk_accounting():
    """PaperBroker must reset daily limits across IST session boundaries and accrue net P&L (incl. charges)."""
    broker = PaperBroker(initial_capital=100000.0, slippage_pct=0.0)
    risk = RiskEngine(kill_switch=KillSwitch(persist=False))

    day1 = IST.localize(datetime(2025, 4, 1, 10, 0))
    day2 = IST.localize(datetime(2025, 4, 2, 10, 0))

    assert broker.sync_session(day1) is False

    # Trade 1 on Day 1: lose > 2% net of capital (Buy 50 @ 1000, Sell 50 @ 950 -> gross -2500 = -2.5%)
    buy_ord = Order(
        order_id="D1_B",
        symbol="INFY",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        product=ProductType.CNC,
        quantity=50,
        price=1000.0,
        stop_loss=940.0,
    )
    broker.place_order(buy_ord)
    sell_ord = Order(
        order_id="D1_S",
        symbol="INFY",
        side=OrderSide.SELL,
        order_type=OrderType.MARKET,
        product=ProductType.CNC,
        quantity=50,
        price=950.0,
    )
    broker.place_order(sell_ord)

    p1 = broker.get_portfolio_state()
    expected_costs = broker.cost_calculator.calculate_roundtrip_costs(
        quantity=50, entry_price=1000.0, exit_price=950.0, product=ProductType.CNC
    )
    # Daily realized P&L must reflect net_pnl (gross - charges), NOT gross_pnl alone
    assert p1.daily_realized_pnl == pytest.approx(expected_costs["net_pnl"], abs=1e-6)
    assert p1.daily_realized_pnl < expected_costs["gross_pnl"]

    # Day 1 new entry blocked by MaxDailyLossRule (>2% loss)
    blocked_ord = Order(
        order_id="D1_B2",
        symbol="INFY",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        product=ProductType.CNC,
        quantity=5,
        price=950.0,
        stop_loss=900.0,
    )
    d1_res = risk.evaluate_order(blocked_ord, p1, skip_market_hours=True, trigger_kill_switch_on_breach=False)
    assert d1_res.approved is False
    assert "MaxDailyLossRule" in d1_res.reason

    # Crossing into Day 2 session resets daily_realized_pnl and daily_starting_equity
    assert broker.sync_session(day2) is True
    p2 = broker.get_portfolio_state()
    assert p2.daily_realized_pnl == 0.0
    assert p2.daily_starting_equity == pytest.approx(p2.total_equity, abs=1e-6)
    d2_res = risk.evaluate_order(blocked_ord, p2, skip_market_hours=True, trigger_kill_switch_on_breach=False)
    assert "MaxDailyLossRule" not in d2_res.reason


def test_intrabar_ohcl_stop_loss_and_gap_open_fills():
    """ExitManager must catch intrabar low/high bracket hits and gap-open stops even when close recovers."""
    mgr = ExitManager()
    pos = Position(
        symbol="RELIANCE",
        quantity=10,
        average_entry_price=1000.0,
        current_price=1005.0,
        stop_loss=980.0,
        target_price=1050.0,
        product=ProductType.CNC,
    )
    ts = IST.localize(datetime(2025, 5, 2, 15, 30))

    # Without OHLC bounds (only recovering close=1005), no exit fires
    assert mgr.evaluate_position_exits(pos, current_price=1005.0, current_time=ts) is None

    # With bar_low piercing SL=980 intrabar (even though close=1005), SL exit triggers at stop_loss=980
    sl_exit = mgr.evaluate_position_exits(
        pos, current_price=1005.0, current_time=ts, bar_open=1002.0, bar_high=1010.0, bar_low=975.0
    )
    assert sl_exit is not None
    assert sl_exit.price == 980.0

    # With bar_open gapping below SL=980, fill occurs conservatively at gap open (960)
    gap_exit = mgr.evaluate_position_exits(
        pos, current_price=1005.0, current_time=ts, bar_open=960.0, bar_high=1010.0, bar_low=955.0
    )
    assert gap_exit is not None
    assert gap_exit.price == 960.0


def test_sortino_tdd_and_exposure_matched_benchmark_parity():
    """Verify textbook Target Downside Deviation Sortino and exposure-matched benchmark parity."""
    rng = np.random.default_rng(123)
    eq = [500000.0]
    exps = []
    bm = [500000.0]
    for _ in range(120):
        rb = float(rng.normal(0.001, 0.012))
        bm.append(bm[-1] * (1.0 + rb))
        w = 0.08
        exps.append(w)
        eq.append(eq[-1] * (1.0 + w * rb))

    py_m = calculate_performance_metrics(eq, [], periods_per_year=252, benchmark_curve=bm, bar_exposures=exps, use_rust=False)
    rs_m = calculate_performance_metrics(eq, [], periods_per_year=252, benchmark_curve=bm, bar_exposures=exps, use_rust=True)

    # Analytical Target Downside Deviation check
    rets = pd.Series(eq).pct_change().dropna().to_numpy()
    rf_per = (1.0 + 0.065) ** (1.0 / 252.0) - 1.0
    expected_tdd = math.sqrt(float(np.mean(np.minimum(0.0, rets - rf_per) ** 2)))
    expected_sortino = round((float(np.mean(rets)) - rf_per) / expected_tdd * math.sqrt(252.0), 2)

    assert py_m["sortino_ratio"] == pytest.approx(expected_sortino, abs=0.02)
    assert rs_m["sortino_ratio"] == pytest.approx(py_m["sortino_ratio"], abs=1e-6)
    assert py_m["average_exposure_pct"] == pytest.approx(8.0, abs=1e-6)
    assert rs_m["average_exposure_pct"] == pytest.approx(8.0, abs=1e-6)
    assert py_m["exposure_matched_benchmark_return_pct"] == pytest.approx(py_m["return_pct"], abs=0.05)
    assert rs_m["exposure_matched_benchmark_return_pct"] == pytest.approx(py_m["exposure_matched_benchmark_return_pct"], abs=1e-6)
    assert rs_m["deployed_capital_sharpe_ratio"] == pytest.approx(py_m["deployed_capital_sharpe_ratio"], abs=1e-6)


def test_cnc_dp_charges_for_300_inr_delivery_sale_rust_and_python():
    """CNC delivery sell must apply CDSL+Groww DP charges (20 base + 18% GST) while MIS remains 0."""
    py_c = IndianCostCalculator(use_rust=False)
    rs_c = IndianCostCalculator(use_rust=True)

    # Small ₹300 CNC roundtrip: 2 shares @ 150 -> 155
    py_rt = py_c.calculate_roundtrip_costs(quantity=2, buy_price=150.0, sell_price=155.0, product=ProductType.CNC)
    rs_rt = rs_c.calculate_roundtrip_costs(quantity=2, buy_price=150.0, sell_price=155.0, product=ProductType.CNC)
    assert py_rt["dp_charges"] == 20.0
    assert rs_rt["dp_charges"] == 20.0
    assert py_rt["total_charges"] == pytest.approx(rs_rt["total_charges"], abs=1e-6)
    assert py_rt["net_pnl"] < 0.0  # ₹10 gross gain is wiped out by ~₹24+ DP + statutory charges

    # MIS has zero DP fee
    mis_sell = rs_c.calculate_single_leg_costs(OrderSide.SELL, 2, 155.0, ProductType.MIS)
    assert mis_sell["dp_charges"] == 0.0


def test_kill_switch_and_web_api_reject_empty_and_weak_reset_tokens(tmp_path: Path):
    """KillSwitch must reject empty/weak tokens and app.py must not silently supply default confirmation."""
    ks = KillSwitch(state_file=tmp_path / "ks.json", persist=True)
    ks.trigger("Testing safety gate")
    assert ks.is_active is True

    for bad_tok in ("", "   ", "RESET", "CONFIRMED", "WRONG"):
        assert ks.reset(bad_tok) is False
        assert ks.is_active is True

    assert ks.reset("AUTHORIZE_RESET_CONFIRMED") is True
    assert ks.is_active is False

    # Check ASGI route /api/kill-switch rejects blank token
    import importlib

    web_app = importlib.import_module("indian_equity_agent.web.app")

    old_ks = web_app.shared_kill_switch
    web_app.shared_kill_switch = KillSwitch(state_file=tmp_path / "ks_web.json", persist=True)
    web_app.shared_kill_switch.trigger("API halt test")
    try:
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc:
            web_app.manage_kill_switch(web_app.KillSwitchRequest(action="reset", token=""))
        assert exc.value.status_code == 400
        assert web_app.shared_kill_switch.is_active is True
    finally:
        web_app.shared_kill_switch = old_ks


@pytest.mark.anyio
async def test_proxy_forwarded_write_blocked_without_api_token(monkeypatch: pytest.MonkeyPatch):
    """Reverse-proxied writes appearing from 127.0.0.1 with external X-Forwarded-For must be blocked when no token is set."""
    monkeypatch.setattr(settings.security, "api_auth_token", "")
    monkeypatch.delenv("APEXQUANT_REQUIRE_API_TOKEN", raising=False)

    assert check_write_origin_authorized("POST", "127.0.0.1", forwarded_header="203.0.113.45") is not None

    async def _ok_app(request):
        return JSONResponse({"ok": True})

    mw = RateLimitMiddleware(app=None, max_requests_per_minute=60)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/kill-switch",
        "client": ("127.0.0.1", 54321),
        "headers": [(b"x-forwarded-for", b"198.51.100.22")],
    }
    req = Request(scope)
    resp = await mw.dispatch(req, _ok_app)
    assert resp.status_code == 401


def test_credential_vault_isolates_key_outside_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Default vault key must live outside data/ directory separate from encrypted credentials."""
    fake_home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    vault = EncryptedCredentialVault()
    assert vault.vault_path.parent == settings.data_dir
    assert vault.key_path.parent != settings.data_dir
    assert vault.key_path == fake_home / ".apexquant" / ".vault.key"


def test_aee_security_protects_validation_backtest_rust_and_tests(tmp_path: Path):
    """AEE security guard must prohibit patching falsify, research, backtesting, rust, tests, and benchmarks."""
    budget = BudgetPolicy()
    for path in (
        "src/apexquant/falsify/engine.py",
        "src/apexquant/research/statistics.py",
        "src/apexquant/backtesting/vectorized.py",
        "indian_equity_agent/backtest/engine.py",
        "indian_equity_agent/research/statistics.py",
        "rust/apexquant_rs/src/backtest.rs",
        "tests/test_rust_equivalence_and_parity.py",
        "benchmarks/benchmark_rust_vs_python.py",
    ):
        ok, msg = AEESecurityGuard.validate_patch_targets(
            tmp_path,
            [PatchEdit(file_path=path, target_snippet="a", replacement_snippet="b")],
            budget,
        )
        assert ok is False, f"{path} should be protected against AEE edits"
        assert "protected" in msg.lower()


def test_strategy_evolution_enforces_sample_size_floor(tmp_path: Path):
    """A single lucky trade must never inflate allocation weight above 1.00."""
    evo = StrategyEvolutionEngine(
        state_file=tmp_path / "evo.json",
        history_file=tmp_path / "journal.json",
    )
    evo.record_completed_trade(
        symbol="RELIANCE",
        strategy_key="trend_following",
        side="BUY",
        quantity=10,
        entry_price=1000.0,
        exit_price=1100.0,
        pnl=1000.0,
        exit_reason="TARGET",
    )
    assert evo.get_strategy_weight("trend_following") == 1.0
    evo.record_completed_trade(
        symbol="RELIANCE",
        strategy_key="trend_following",
        side="BUY",
        quantity=10,
        entry_price=1000.0,
        exit_price=1100.0,
        pnl=1000.0,
        exit_reason="TARGET",
    )
    assert evo.get_strategy_weight("trend_following") == 1.0


def test_falsify_date_purging_and_split_verdicts_across_multi_symbol_panel(tmp_path: Path):
    """Purged date splits must separate unique dates by >= purge_dates; FALSIFY separates Rule vs ML verdicts."""
    dates = pd.date_range("2024-01-01", periods=100, freq="B").tolist()
    panel_dates = np.repeat(dates, 5)
    splits = ChronologicalSplitter.purged_date_walk_forward_splits(
        dates=panel_dates, n_folds=3, train_min_dates=40, purge_dates=6
    )
    assert len(splits) >= 2
    for tr_idx, te_idx in splits:
        tr_max = pd.Timestamp(max(panel_dates[tr_idx]))
        te_min = pd.Timestamp(min(panel_dates[te_idx]))
        tr_u_end = dates.index(tr_max)
        te_u_start = dates.index(te_min)
        assert (te_u_start - tr_u_end) > 6

    store = MetadataStore(db_path=tmp_path / "m.db")
    ana = AnalyticalDatasetStore(base_dir=tmp_path / "a")
    src = MockMarketDataSource(seed=42)
    pipe = MarketDataPipeline(
        providers={"mock_synthetic": src, "yfinance": src},
        metadata_store=store,
        analytical_store=ana,
    )
    eng = ApexQuantFalsifyEngine(
        data_pipeline=pipe,
        stats_engine=StatisticalResearchEngine(),
        experiment_tracker=ExperimentTracker(metadata_store=store),
        metadata_store=store,
    )
    batch = eng.run_autonomous_batch(
        symbols=["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"],
        days=280,
        horizon_bars=5,
        use_mock=True,
        seed=42,
        n_folds=3,
        n_permutations=15,
        max_hypotheses=2,
        persist=False,
    )
    assert len(batch.reports) == 2
    for r in batch.reports:
        assert r.rule_signal_verdict != ""
        assert r.ml_classifier_verdict in ("BEATS_BASELINE", "FAILS_BASELINE", "REJECTED_LEAKAGE")
        assert r.statistical_summary["ols_granularity"] == "equal_weight_daily_cross_section"
        assert "ols_holm_adjusted_p" in r.statistical_summary
        assert any("Small-universe breadth limitation" in lim for lim in r.limitations)
