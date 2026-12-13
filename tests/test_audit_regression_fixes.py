"""Regression tests proving every confirmed engineering, data, statistical, and simulation defect fix."""

from __future__ import annotations

import random
from datetime import datetime, time
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from apexquant.core.schemas import EpistemicStatus, EventCategory, MarketEventRecord
from apexquant.features.events import attach_point_in_time_events
from indian_equity_agent.ai_engine.gemini_analyst import GeminiMarketAnalyst
from indian_equity_agent.market_data.calendar import IST
from indian_equity_agent.market_data.mock_live_source import MockMarketDataSource
from indian_equity_agent.market_data.yfinance_source import YFinanceSource


def test_yfinance_cache_key_isolates_date_windows_and_limits():
    """[CONFIRMED-02] Distinct start/end windows or limits must never hit stale cache entries."""
    src = YFinanceSource(cache_ttl_seconds=60)

    def _hist_df(base_price: float, start_str: str) -> pd.DataFrame:
        idx = pd.date_range(start_str, periods=25, freq="B", tz=IST)
        return pd.DataFrame(
            {
                "Open": [base_price] * 25,
                "High": [base_price + 2.0] * 25,
                "Low": [base_price - 2.0] * 25,
                "Close": [base_price + 1.0] * 25,
                "Volume": [100000] * 25,
            },
            index=idx,
        )

    mock_download = MagicMock(
        side_effect=[
            _hist_df(100.0, "2024-01-01"),
            _hist_df(250.0, "2025-01-01"),
        ]
    )

    with patch("indian_equity_agent.market_data.yfinance_source.yf.download", mock_download):
        bars_2024 = src.get_historical_bars(
            "RELIANCE.NS",
            start_date=IST.localize(datetime(2024, 1, 1)),
            end_date=IST.localize(datetime(2024, 2, 15)),
            interval="1d",
        )
        bars_2025 = src.get_historical_bars(
            "RELIANCE.NS",
            start_date=IST.localize(datetime(2025, 1, 1)),
            end_date=IST.localize(datetime(2025, 2, 15)),
            interval="1d",
        )
        # Repeat identical 2025 query -> should hit cache without third network call
        bars_2025_cached = src.get_historical_bars(
            "RELIANCE.NS",
            start_date=IST.localize(datetime(2025, 1, 1)),
            end_date=IST.localize(datetime(2025, 2, 15)),
            interval="1d",
        )

    assert len(bars_2024) == 25
    assert len(bars_2025) == 25
    assert bars_2024[0].close != bars_2025[0].close
    assert bars_2024[0].timestamp.year == 2024
    assert bars_2025[0].timestamp.year == 2025
    assert len(bars_2025_cached) == 25
    assert mock_download.call_count == 2


def test_mock_source_rng_isolation_symbol_anchor_limit_and_nse_hours():
    """[CONFIRMED-03] MockMarketDataSource isolates PRNG, strips .NS/.BO, honors limit, and keeps 15m session bounds."""
    random.seed(9999)
    expected_next = random.random()  # noqa: S311

    random.seed(9999)
    src = MockMarketDataSource(seed=42)
    src.get_historical_bars("RELIANCE.NS", interval="1d", limit=30)
    actual_next = random.random()  # noqa: S311
    assert actual_next == expected_next, "MockMarketDataSource must not mutate global random PRNG state"

    bars_daily = MockMarketDataSource(seed=7).get_historical_bars("RELIANCE.NS", interval="1d", limit=200)
    assert len(bars_daily) == 200
    assert bars_daily[0].open > 2000.0, ".NS suffix should map to RELIANCE ~2950 baseline rather than default 1000"

    start_dt = IST.localize(datetime(2026, 8, 20, 0, 0))
    end_dt = IST.localize(datetime(2026, 8, 25, 23, 59))
    bars_15m = MockMarketDataSource(seed=7).get_historical_bars("TCS.NS", start_date=start_dt, end_date=end_dt, interval="15m")
    assert len(bars_15m) > 20
    for b in bars_15m:
        t = b.timestamp.time()
        assert time(9, 15) <= t <= time(15, 30), f"Intraday bar outside NSE session hours: {b.timestamp}"


def test_pit_events_tz_naive_and_aware_alignment():
    """[CONFIRMED-04] Point-in-time event attachment aligns tz-naive bars cleanly against IST-aware events."""
    idx_naive = pd.date_range("2025-07-01 09:15", periods=6, freq="D")
    df = pd.DataFrame({"close": [100.0 + i for i in range(6)]}, index=idx_naive)
    # Event occurs at 12:00 IST on 2025-07-03 -> must NOT appear on 09:15 of 2025-07-03 or earlier!
    ev = MarketEventRecord(
        event_id="EV_TZ_1",
        company_id="RELIANCE",
        symbol="RELIANCE.NS",
        event_category=EventCategory.EARNINGS_SURPRISE,
        source="nse_exchange",
        event_timestamp=IST.localize(datetime(2025, 7, 3, 12, 0)),
        publication_timestamp=IST.localize(datetime(2025, 7, 3, 12, 0)),
        event_description="Strong quarterly beat",
        sentiment_score=0.8,
        extraction_confidence=0.9,
        source_reliability=0.95,
        epistemic_status=EpistemicStatus.OBSERVED_MARKET_DATA,
    )
    out = attach_point_in_time_events(df, [ev], lookback_days=5)
    assert out.iloc[0]["event_count_5d"] == 0.0
    assert out.iloc[2]["event_count_5d"] == 0.0  # 2025-07-03 09:15 < 12:00
    assert out.iloc[3]["event_count_5d"] == 1.0  # 2025-07-04 09:15 >= 2025-07-03 12:00


def test_gemini_analyst_lazy_client_init_avoids_import_stall():
    """Lazy GenAI client initialization avoids synchronous SSL loading during object construction."""
    from types import SimpleNamespace

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text='{"symbol": "INFY", "action": "HOLD", "confidence": 0.4, "reason": "Neutral", "market_regime": "SIDEWAYS", "risk_level": "MEDIUM", "invalidating_conditions": []}'
    )
    analyst = GeminiMarketAnalyst(api_key="dummy-key-not-used-online")
    assert analyst._client is None
    analyst._client = mock_client
    out = analyst.analyze("INFY", {"close": 1800.0})
    assert out.action == "HOLD"
    assert mock_client.models.generate_content.call_count == 1


def test_platt_calibration_evaluates_strictly_out_of_sample_holdout(tmp_path):
    """[CONFIRMED-01] Validation classification/calibration metrics must exclude the [:half] slice used to fit Platt scaling."""
    import numpy as np

    from indian_equity_agent.models import (
        LogisticRegressionModel,
        MajorityClassBaseline,
        QuantModelRegistry,
    )
    from indian_equity_agent.storage import MetadataStore

    rng = np.random.default_rng(7)
    n = 200
    X = pd.DataFrame({"f_sig": rng.normal(0, 1, n), "f_noise": rng.normal(0, 1, n)})
    probs = 1.0 / (1.0 + np.exp(-1.8 * X["f_sig"]))
    y = pd.Series((rng.uniform(0, 1, n) < probs).astype(int))

    X_tr, y_tr = X.iloc[:120], y.iloc[:120]
    X_va, y_va = X.iloc[120:], y.iloc[120:]  # 80 rows -> half=40 fit, 40 evaluated OOS

    reg = QuantModelRegistry(metadata_store=MetadataStore(db_path=tmp_path / "cal.db"), artifact_dir=tmp_path / "art")
    meta, cal = reg.train_and_evaluate_chronological(
        model=LogisticRegressionModel(seed=7),
        baseline_model=MajorityClassBaseline(seed=7),
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        dataset_version="ds_cal_test",
        feature_version="f_v1",
        training_period="train",
        validation_period="val",
        calibrate_probs=True,
    )
    assert cal is not None
    # Default purge_gap=5 leaves (80 - 5)//2 = 37 calibration rows, 5 purged, and 38 strictly OOS eval rows
    assert meta.metrics["eval_sample_count"] == 38.0
    assert "raw_full_val_roc_auc" in meta.metrics

    meta_unpurged, cal_unpurged = reg.train_and_evaluate_chronological(
        model=LogisticRegressionModel(seed=7),
        baseline_model=MajorityClassBaseline(seed=7),
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        dataset_version="ds_cal_test_0p",
        feature_version="f_v1",
        training_period="train",
        validation_period="val",
        calibrate_probs=True,
        purge_gap=0,
    )
    assert cal_unpurged is not None
    assert meta_unpurged.metrics["eval_sample_count"] == 40.0


def test_kmeans_causal_out_of_sample_invariance():
    """[CONFIRMED-05] predict_kmeans_causal must never shift historical regime assignments when future rows arrive."""
    import numpy as np

    from indian_equity_agent.regimes import MarketRegimeEngine

    rng = np.random.default_rng(13)
    X_tr = rng.normal(0.0, 0.01, size=(60, 2))
    X_oos_1 = rng.normal(0.0, 0.02, size=(25, 2))
    X_oos_2 = np.vstack([X_oos_1, rng.normal(0.5, 0.25, size=(30, 2))])

    eng = MarketRegimeEngine(random_seed=42)
    km = eng.fit_kmeans_regimes(X_tr, k=3)
    pred1 = eng.predict_kmeans_causal(km, X_oos_1)
    pred2 = eng.predict_kmeans_causal(km, X_oos_2)
    assert np.array_equal(pred1, pred2[:25])


def test_backtest_no_duplicate_final_benchmark_bar():
    """[CONFIRMED-06a] Forced final-bar exit updates final equity in place without adding duplicate benchmark points."""
    from indian_equity_agent.backtest.engine import BacktestEngine
    from indian_equity_agent.strategies.trend_following import TrendFollowingStrategy

    bars = MockMarketDataSource(seed=42).get_historical_bars("RELIANCE", interval="1d", limit=140)
    engine = BacktestEngine(strategy=TrendFollowingStrategy(), initial_capital=500000.0, min_lookback=50)
    res = engine.run("RELIANCE", bars)
    expected_len = (len(bars) - 50) + 1
    assert len(res["equity_curve"]) == expected_len
    assert len(res["benchmark_curve"]) == expected_len


def test_paper_broker_rejects_underfunded_short_orders():
    """[CONFIRMED-07] PaperBroker must reject short SELL orders lacking sufficient cash/margin."""
    from indian_equity_agent.core.models import Order, OrderSide, OrderStatus, ProductType
    from indian_equity_agent.execution.paper_broker import PaperBroker

    broker = PaperBroker(initial_capital=1000.0)
    short_ord = Order(
        order_id="SHORT_BIG_1",
        symbol="RELIANCE.NS",
        side=OrderSide.SELL,
        product=ProductType.MIS,
        quantity=10,
        price=2500.0,  # Notional ₹25,000 -> MIS margin ₹5,000 > ₹1,000 cash
    )
    res = broker.place_order(short_ord)
    assert res.status == OrderStatus.REJECTED
    assert "Insufficient short margin" in (res.rejection_reason or "")
    assert "RELIANCE.NS" not in broker.get_positions()


def test_yfinance_preserves_index_caret_symbols():
    """Index tickers starting with '^' must never get '.NS' appended by YFinanceSource."""
    src = YFinanceSource()
    assert src._format_symbol("^NSEI") == "^NSEI"
    assert src._format_symbol("^NSEBANK") == "^NSEBANK"
    assert src._format_symbol("RELIANCE") == "RELIANCE.NS"


def test_backtest_engine_isolates_kill_switch_from_disk(tmp_path, monkeypatch):
    """[CONFIRMED-10] BacktestEngine must never read or mutate production kill_switch_state.json on disk."""
    from indian_equity_agent.backtest.engine import BacktestEngine
    from indian_equity_agent.config import settings
    from indian_equity_agent.risk.kill_switch import KillSwitch
    from indian_equity_agent.strategies.trend_following import TrendFollowingStrategy

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    prod_ks = KillSwitch()
    prod_ks.trigger("Simulated external emergency halt")
    assert prod_ks.is_active is True

    bars = MockMarketDataSource(seed=42).get_historical_bars("RELIANCE", interval="1d", limit=140)
    res = BacktestEngine(strategy=TrendFollowingStrategy(), initial_capital=500000.0, min_lookback=50).run(
        "RELIANCE", bars
    )
    assert "error" not in res
    # Production kill switch on disk remains intact and never blocks unrelated backtests
    assert KillSwitch().is_active is True
    assert KillSwitch(persist=False).is_active is False


def test_vwap_causal_precomputed_feature_parity():
    """[CONFIRMED-06b] Reusing precomputed causal features yields identical signals as raw per-bar extract_features."""
    from indian_equity_agent.indicators.price_action import extract_features
    from indian_equity_agent.strategies.vwap_reversion import VWAPReversionStrategy

    bars = MockMarketDataSource(seed=21).get_historical_bars("RELIANCE.NS", interval="1d", limit=90)
    raw_df = pd.DataFrame([b.model_dump() for b in bars]).set_index("timestamp")
    pre_df = extract_features(raw_df)
    strat = VWAPReversionStrategy()

    for idx in (30, 50, 75, 89):
        sig_raw = strat.generate_signal("RELIANCE.NS", raw_df.iloc[: idx + 1])
        sig_pre = strat.generate_signal("RELIANCE.NS", pre_df.iloc[: idx + 1])
        assert sig_raw.action == sig_pre.action
        assert sig_raw.entry_price == sig_pre.entry_price


def test_non_loopback_write_requires_api_token_and_hard_research_lock(monkeypatch):
    """[CONFIRMED-08] Non-loopback HTTP writes reject missing tokens and hard research lock blocks live toggles."""
    import importlib

    from fastapi import HTTPException

    from apexquant.api.security import check_write_origin_authorized, verify_api_access
    from indian_equity_agent.config import settings

    monkeypatch.setattr(settings.security, "api_auth_token", "")
    verify_api_access(authorization=None)
    # Loopback allowed when token unset; GET allowed
    assert check_write_origin_authorized("POST", "127.0.0.1") is None
    assert check_write_origin_authorized("GET", "203.0.113.5") is None
    # Non-loopback POST rejected fail-closed when API token unset
    err = check_write_origin_authorized("POST", "203.0.113.5")
    assert err is not None and "APEXQUANT_API_TOKEN" in err

    monkeypatch.setenv("APEXQUANT_HARD_RESEARCH_LOCK", "true")
    web_app = importlib.import_module("indian_equity_agent.web.app")
    coro = web_app.set_trading_mode(web_app.TradingModeRequest(mode="live", confirm_live_execution=True))
    try:
        with pytest.raises(HTTPException) as exc_lock:
            coro.send(None)
        assert exc_lock.value.status_code == 403
    finally:
        coro.close()


def test_ui_displays_four_epistemic_categories_and_simulation_boundary():
    """Phase 7 UI distinguishes observed data, model estimates, hypothetical simulation, and synthetic demos."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    ws = (root / "frontend" / "workstation.html").read_text(encoding="utf-8")
    td = (root / "frontend" / "trading_dashboard.html").read_text(encoding="utf-8")

    for label in (
        "Observed Historical Data",
        "Estimated Model Outputs",
        "Hypothetical Simulation Results",
        "Synthetic Demonstration Data",
    ):
        assert label in ws
    assert "Hypothetical Simulation / Synthetic Demo Data" in td
    assert "Research Default: Non-Execution" in td


def test_real_groww_balance_and_demat_holdings_sync_in_paper_mode(monkeypatch):
    """Synced Groww cash + Demat holdings value surfaces cleanly even when Paper execution mode is active."""
    import importlib
    from unittest.mock import MagicMock

    web_app = importlib.import_module("indian_equity_agent.web.app")
    mock_client = MagicMock()
    mock_client.get_user_profile.return_value = {"ucc": "UCC778899"}
    mock_client.get_available_margin_details.return_value = {
        "clear_cash": 42000.0,
        "net_margin_used": 3000.0,
        "collateral_available": 1000.0,
        "equity_margin_details": {"cnc_balance_available": 39000.0},
    }
    mock_client.get_positions_for_user.return_value = {"positions": []}
    mock_client.get_holdings_for_user.return_value = {
        "holdings": [
            {
                "trading_symbol": "RELIANCE",
                "quantity": 5,
                "t1_quantity": 0,
                "average_price": 2400.0,
                "last_price": 2600.0,
            }
        ]
    }
    try:
        web_app.groww_broker._client = mock_client
        web_app.groww_broker._is_authenticated = True
        web_app.groww_broker._ucc = "UCC778899"
        web_app.groww_broker._cached_portfolio_ts = 0.0
        web_app.groww_broker._cached_wallet_ts = 0.0
        web_app.groww_broker._cached_holdings_ts = 0.0
        web_app._invalidate_status_cache()

        st = web_app.get_status()
        assert st["trading_mode"] == "PAPER"
        assert st["groww_connected"] is True
        assert st["groww"]["available_cash"] == 39000.0
        assert st["groww"]["holdings_value"] == 13000.0
        assert st["groww"]["holdings_count"] == 1
        # Total real account value = available cash (39k) + used margin (3k) + collateral (1k) + Demat holdings (13k)
        assert st["groww"]["total_account_value"] == 56000.0

        gw_st = web_app.get_groww_status()
        assert gw_st["total_account_value"] == 56000.0
        assert gw_st["holdings_value"] == 13000.0
    finally:
        web_app.groww_broker.disconnect()
        web_app._invalidate_status_cache()


def test_non_manual_strategy_market_history_and_real_charts_ui(monkeypatch):
    """Strategy selection defaults to autonomous non-manual mode and market history/strategy charts serve real backend schemas."""
    import importlib

    web_app = importlib.import_module("indian_equity_agent.web.app")
    # 1. Default API StartTraderRequest & trader_service run in non-manual autonomous mode
    req = web_app.StartTraderRequest()
    assert req.strategy == "auto"

    # 2. UI removed manual <select id="ctrl-strategy"> and added real chart containers + Groww balance card
    html = web_app.trading_dashboard_html()
    assert 'id="ctrl-strategy"' not in html
    assert "AUTONOMOUS REGIME ENGINE" in html
    assert "Real Groww Balance" in html
    for chart_id in (
        "price-chart-svg-wrap",
        "strat-weights-svg",
        "balance-curve-svg",
        "watchlist-breadth-svg",
    ):
        assert chart_id in html

    # 3. Real OHLCV history & autonomous strategy endpoint compute valid causal structures without fabricating offline bars
    sample_bars = web_app.trader_service.mock_source.get_historical_bars("RELIANCE.NS", limit=65)
    monkeypatch.setattr(web_app.data_source, "get_historical_bars", lambda *a, **k: sample_bars)
    monkeypatch.setattr(web_app.trader_service.data_source, "get_historical_bars", lambda *a, **k: sample_bars)

    hist = web_app.get_market_history(symbol="^NSEI", period="3mo", interval="1d")
    assert hist["status"] == "OK"
    assert hist["bars_count"] == len(sample_bars)
    assert len(hist["close"]) == len(sample_bars)
    assert len(hist["ema_20"]) == len(sample_bars)
    assert len(hist["volume"]) == len(sample_bars)
    assert hist["auto_strategy"] != "UNAVAILABLE"

    matrix = web_app.get_autonomous_strategy_matrix(refresh=True)
    assert matrix["status"] == "OK"
    assert matrix["manual_selection_disabled"] is True
    assert len(matrix["allocations"]) >= 1
    assert "evolution" in matrix

    # Offline empty bars must return FEED_UNAVAILABLE honestly
    monkeypatch.setattr(web_app.data_source, "get_historical_bars", lambda *a, **k: [])
    offline_hist = web_app.get_market_history(symbol="^NSEI", period="3mo", interval="1d")
    assert offline_hist["status"] == "FEED_UNAVAILABLE"
    assert offline_hist["close"] == []
