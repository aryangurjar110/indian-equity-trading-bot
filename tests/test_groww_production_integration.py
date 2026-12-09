"""Comprehensive Non-Live Integration Tests for Production Groww Broker Integration."""

from __future__ import annotations

import asyncio
import base64
import importlib
import json
import time
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from apexquant.api.security import verify_api_access
from indian_equity_agent.config import settings
from indian_equity_agent.core.models import (
    Instrument,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    ProductType,
)
from indian_equity_agent.execution.groww import (
    GrowwOrderValidator,
    TokenBucketRateLimiter,
    execute_with_backoff,
    inspect_jwt_claims,
)
from indian_equity_agent.execution.groww_broker import GrowwBroker
from indian_equity_agent.market_data.calendar import IST
from indian_equity_agent.risk.kill_switch import KillSwitch


def _fake_jwt(exp_offset_seconds: int) -> str:
    hdr = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').decode().rstrip("=")
    payload_dict = {"sub": "user1", "exp": int(time.time()) + exp_offset_seconds}
    pay = base64.urlsafe_b64encode(json.dumps(payload_dict).encode()).decode().rstrip("=")
    sig = base64.urlsafe_b64encode(b"sigbytes_not_a_real_secret_token").decode().rstrip("=")
    return f"{hdr}.{pay}.{sig}"


@pytest.fixture(autouse=True)
def isolate_broker_state(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings.research, "research_mode", True)
    monkeypatch.setattr(settings.research, "allow_live_execution", False)


def test_jwt_expiry_inspection_and_auto_totp_refresh():
    expired_jwt = _fake_jwt(-600)
    valid_jwt = _fake_jwt(3600)

    exp_info = inspect_jwt_claims(expired_jwt)
    assert exp_info["format"] == "jwt"
    assert exp_info["is_expired"] is True

    ok_info = inspect_jwt_claims(valid_jwt)
    assert ok_info["is_expired"] is False
    assert ok_info["seconds_remaining"] > 3000

    ks = KillSwitch(persist=False)
    broker = GrowwBroker(
        api_key="my_api_key",
        api_secret="",
        access_token=expired_jwt,
        kill_switch=ks,
        lazy_init=True,
    )
    broker._totp_secret = "JBSWY3DPEHPK3PXP"  # noqa: S105

    mock_new_client = MagicMock()
    mock_new_client.get_user_profile.return_value = {"ucc": "UCC_TEST_01", "active_segments": ["CASH", "NSE"]}

    with patch("growwapi.GrowwAPI") as mock_sdk_cls:
        mock_sdk_cls.get_access_token.return_value = {"access_token": valid_jwt}
        mock_sdk_cls.return_value = mock_new_client
        res = broker.refresh_session()

    assert res["refreshed"] is True
    assert res["authenticated"] is True
    assert res["ucc"] == "UCC_TEST_01"
    assert broker.access_token == valid_jwt
    assert res["token_status"]["is_expired"] is False


def test_market_data_quotes_ltp_ohlc_candles_and_instrument():
    ks = KillSwitch(persist=False)
    broker = GrowwBroker(api_key="k", access_token=_fake_jwt(3600), kill_switch=ks, lazy_init=True)
    mock_client = MagicMock()
    mock_client.get_instrument_by_exchange_and_trading_symbol.return_value = {
        "trading_symbol": "RELIANCE",
        "exchange": "NSE",
        "tick_size": 0.05,
        "lot_size": 1,
        "buy_allowed": 1,
        "sell_allowed": 1,
    }
    mock_client.get_quote.return_value = {
        "last_price": 2945.5,
        "volume": 4123456,
        "day_change_perc": 1.15,
        "upper_circuit_limit": 3240.0,
        "lower_circuit_limit": 2650.0,
        "ohlc": {"open": 2910.0, "high": 2955.0, "low": 2905.0, "close": 2912.0},
        "depth": {
            "buy": [{"price": 2945.4, "quantity": 120}],
            "sell": [{"price": 2945.55, "quantity": 85}],
        },
        "last_trade_time": datetime.now(IST).isoformat(),
    }
    mock_client.get_ltp.return_value = {"NSE_RELIANCE": {"ltp": 2945.5}, "NSE_TCS": {"ltp": 4120.25}}
    mock_client.get_ohlc.return_value = {"NSE_RELIANCE": {"open": 2910.0, "high": 2955.0, "low": 2905.0, "close": 2912.0}}
    mock_client.get_historical_candle_data.return_value = {
        "candles": [
            ["2026-12-08 09:15:00", 2900.0, 2930.0, 2895.0, 2925.0, 120000],
            ["2026-12-09 09:15:00", 2926.0, 2960.0, 2920.0, 2945.5, 145000],
        ]
    }
    broker._client = mock_client
    broker._is_authenticated = True

    tick, meta = broker.get_quote("RELIANCE.NS")
    assert tick is not None
    assert tick.last_price == 2945.5
    assert tick.bid == 2945.4
    assert tick.ask == 2945.55
    assert meta["data_source_type"] == "OBSERVED_MARKET_DATA"
    assert meta["upper_circuit_limit"] == 3240.0

    inst = broker.get_instrument("RELIANCE.NS")
    assert inst is not None and inst.upper_circuit == 3240.0 and inst.tick_size == 0.05

    ltps = broker.get_ltp_batch(["RELIANCE.NS", "TCS.NS"])
    assert ltps == {"RELIANCE": 2945.5, "TCS": 4120.25}

    ohlcs = broker.get_ohlc_batch(["RELIANCE.NS"])
    assert ohlcs["RELIANCE"]["close"] == 2912.0

    bars = broker.get_historical_candles("RELIANCE.NS", "2026-12-08 09:15:00", "2026-12-09 15:30:00", interval_minutes=1440)
    assert len(bars) == 2
    assert bars[0].is_valid() and bars[1].close == 2945.5


def test_order_validation_tick_rounding_slm_mapping_and_live_safety_lock():
    inst = Instrument(symbol="INFY", tick_size=0.05, lot_size=1, upper_circuit=2100.0, lower_circuit=1600.0)
    sl_m_ord = Order(
        order_id="ORD_SLM_1",
        symbol="INFY.NS",
        side=OrderSide.SELL,
        order_type=OrderType.SL_M,
        product=ProductType.MIS,
        quantity=10,
        price=0.0,
        trigger_price=1842.03,
    )
    res = GrowwOrderValidator.validate_and_build(sl_m_ord, instrument=inst, order_reference_id="aq1234567890")
    assert res.valid is True
    assert res.groww_order_type == "SL_M"
    assert res.snapped_trigger_price == 1842.05
    assert res.sdk_payload["trigger_price"] == 1842.05

    bad_circuit_ord = Order(
        order_id="ORD_CIRC_1",
        symbol="INFY.NS",
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        product=ProductType.CNC,
        quantity=5,
        price=2250.0,  # > upper circuit 2100
    )
    bad_res = GrowwOrderValidator.validate_and_build(bad_circuit_ord, instrument=inst)
    assert bad_res.valid is False
    assert any("upper circuit" in e.lower() for e in bad_res.errors)

    # Hard authorization lock inside GrowwBroker when enforce_live_authorization=True
    ks = KillSwitch(persist=False)
    guarded_broker = GrowwBroker(
        api_key="k",
        access_token=_fake_jwt(3600),
        kill_switch=ks,
        lazy_init=True,
        enforce_live_authorization=True,
    )
    mock_client = MagicMock()
    guarded_broker._client = mock_client
    guarded_broker._is_authenticated = True

    live_attempt = Order(
        order_id="ORD_LOCKED_1",
        symbol="INFY.NS",
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        product=ProductType.CNC,
        quantity=2,
        price=1850.0,
    )
    out = guarded_broker.place_order(live_attempt)
    assert out.status == OrderStatus.REJECTED
    assert "disabled" in (out.rejection_reason or "").lower()
    assert mock_client.place_order.call_count == 0

    # Dry run validates safely without touching client
    dry_out = guarded_broker.place_order(live_attempt.model_copy(), dry_run=True)
    assert dry_out.status == OrderStatus.PENDING_RISK
    assert mock_client.place_order.call_count == 0


def test_idempotency_duplicate_prevention_and_timeout_reference_recovery():
    ks = KillSwitch(persist=False)
    broker = GrowwBroker(
        api_key="k",
        access_token=_fake_jwt(3600),
        kill_switch=ks,
        lazy_init=True,
        enforce_live_authorization=False,
    )
    mock_client = MagicMock()
    # First call times out at HTTP gateway, yet Groww accepted it and answers reference lookup!
    mock_client.place_order.side_effect = TimeoutError("504 Gateway Timeout")
    mock_client.get_order_status_by_reference.return_value = {
        "groww_order_id": "GW_RECOVERED_99",
        "order_status": "OPEN",
    }
    mock_client.get_available_margin_details.return_value = {"clear_cash": 100000.0, "net_margin_used": 0.0}
    mock_client.get_positions_for_user.return_value = {"positions": []}
    broker._client = mock_client
    broker._is_authenticated = True

    ord1 = Order(
        order_id="LOC_ORD_1",
        symbol="TCS.NS",
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        product=ProductType.CNC,
        quantity=4,
        price=4000.0,
    )
    res1 = broker.place_order(ord1, idempotency_key="IDEM_KEY_TCS_1")
    assert res1.order_id == "GW_RECOVERED_99"
    assert res1.status == OrderStatus.OPEN
    assert mock_client.place_order.call_count == 1
    assert mock_client.get_order_status_by_reference.call_count == 1

    # Submitting same idempotency_key OR identical twin intent within dedup window must be blocked locally!
    ord_dup = Order(
        order_id="LOC_ORD_TWIN",
        symbol="TCS.NS",
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        product=ProductType.CNC,
        quantity=4,
        price=4000.0,
    )
    res_dup = broker.place_order(ord_dup)
    assert res_dup.status == OrderStatus.REJECTED
    assert "duplicate order blocked" in (res_dup.rejection_reason or "").lower()
    assert mock_client.place_order.call_count == 1


def test_rate_limiter_backoff_pagination_modify_cancel_and_reconciliation():
    slept: list[float] = []
    limiter = TokenBucketRateLimiter(max_ops_per_second=8.0, burst_capacity=2)
    assert limiter.acquire(block=True, sleep_fn=slept.append) is True
    assert limiter.acquire(block=True, sleep_fn=slept.append) is True
    # 3rd immediate request in same window triggers throttled wait below SEBI 10 OPS ceiling
    assert limiter.acquire(block=True, sleep_fn=slept.append) is True
    assert limiter.total_throttled_waits >= 1 and len(slept) >= 1

    attempts = {"n": 0}

    def flaky_read():
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise TimeoutError("Read timed out")
        return {"ok": True}

    out = execute_with_backoff(flaky_read, rate_limiter=TokenBucketRateLimiter(), max_retries=2, sleep_fn=lambda _: None)
    assert out == {"ok": True} and attempts["n"] == 2

    ks = KillSwitch(persist=False)
    broker = GrowwBroker(api_key="k", access_token=_fake_jwt(3600), kill_switch=ks, lazy_init=True)
    mock_client = MagicMock()
    page0 = [
        {
            "groww_order_id": f"GW_{i}",
            "trading_symbol": "INFY",
            "transaction_type": "BUY",
            "order_type": "LIMIT",
            "product": "CNC",
            "quantity": 5,
            "filled_quantity": 5 if i == 0 else 0,
            "average_fill_price": 1850.0 if i == 0 else 0.0,
            "price": 1850.0,
            "order_status": "COMPLETE" if i == 0 else "OPEN",
        }
        for i in range(50)
    ]
    page1 = [
        {
            "groww_order_id": "GW_50",
            "trading_symbol": "TCS",
            "transaction_type": "SELL",
            "order_type": "SL_M",
            "trigger_price": 3990.0,
            "product": "MIS",
            "quantity": 2,
            "order_status": "OPEN",
        }
    ]
    mock_client.get_order_list.side_effect = [{"orders": page0}, {"orders": page1}]
    mock_client.get_available_margin_details.return_value = {"clear_cash": 50000.0, "net_margin_used": 0.0}
    mock_client.get_positions_for_user.return_value = {"positions": []}
    mock_client.modify_order.return_value = {"status": "OPEN", "groww_order_id": "GW_1"}
    mock_client.cancel_order.return_value = {"status": "CANCELLED", "groww_order_id": "GW_1"}
    mock_client.get_trade_list_for_order.return_value = {"trade_list": [{"trade_id": "T1", "quantity": 5, "price": 1850.0}]}
    broker._client = mock_client
    broker._is_authenticated = True

    all_orders = broker.get_orders(max_pages=4, page_size=50)
    assert len(all_orders) == 51
    assert all_orders[-1].order_type == OrderType.SL_M
    assert all_orders[-1].trigger_price == 3990.0

    # Reconciliation transitions locally tracked SUBMITTED GW_0 -> FILLED
    broker._local_orders = [
        Order(order_id="GW_0", symbol="INFY", side=OrderSide.BUY, quantity=5, price=1850.0, status=OrderStatus.SUBMITTED)
    ]
    mock_client.get_order_list.side_effect = [{"orders": page0[:2]}]
    rec_report = broker.reconcile_orders()
    assert rec_report["updated_orders"] == 1
    assert broker._local_orders[0].status == OrderStatus.FILLED

    mod_res = broker.modify_order("GW_1", quantity=6, price=1852.03)
    assert mod_res["modified"] is True
    assert mock_client.modify_order.call_args[1]["price"] == 1852.05

    assert broker.cancel_order("GW_1") is True
    trades = broker.get_order_trades("GW_0")
    assert len(trades) == 1 and trades[0]["trade_id"] == "T1"


def test_compliance_readiness_trader_risk_integration_and_fastapi_routes(monkeypatch):
    web_app = importlib.import_module("indian_equity_agent.web.app")

    # Verify all new POST endpoints enforce verify_api_access
    for route in web_app.app.routes:
        methods = getattr(route, "methods", set())
        path = getattr(route, "path", "")
        if "POST" in methods and "/api/broker/groww/" in path:
            deps = [dep.dependency for dep in getattr(route, "dependencies", [])]
            assert verify_api_access in deps, f"{path} missing _verify_api_access"

    mock_client = MagicMock()
    mock_client.get_user_profile.return_value = {"ucc": "UCC_READY_1", "active_segments": ["CASH", "NSE"]}
    mock_client.get_available_margin_details.return_value = {"clear_cash": 100000.0, "net_margin_used": 0.0}
    mock_client.get_positions_for_user.return_value = {"positions": []}
    mock_client.get_instrument_by_exchange_and_trading_symbol.return_value = {
        "trading_symbol": "RELIANCE",
        "tick_size": 0.05,
        "lot_size": 1,
        "buy_allowed": 1,
        "sell_allowed": 1,
    }
    mock_client.get_quote.return_value = {
        "last_price": 2950.0,
        "volume": 500000,
        "upper_circuit_limit": 3245.0,
        "lower_circuit_limit": 2655.0,
        "ohlc": {"open": 2920.0, "high": 2960.0, "low": 2915.0, "close": 2922.0},
        "last_trade_time": datetime.now(IST).isoformat(),
    }
    mock_client.get_order_margin_details.return_value = {"required_margin": 5900.0}
    mock_client.get_order_list.return_value = {"orders": []}

    try:
        web_app.groww_broker._client = mock_client
        web_app.groww_broker._is_authenticated = True
        web_app.groww_broker._ucc = "UCC_READY_1"
        web_app.groww_broker._profile = {"ucc": "UCC_READY_1", "active_segments": ["CASH", "NSE"]}
        web_app.groww_broker.access_token = _fake_jwt(3600)
        web_app.groww_broker._whitelisted_ip = ""  # Simulate missing static IP env

        readiness = web_app.get_groww_compliance_readiness()
        assert readiness["live_execution_locked"] is True
        assert readiness["ready_for_authorized_live"] is False
        assert readiness["ready_for_paper_sync"] is True
        assert any("Static IP" in req or "GROWW_WHITELISTED_IP" in req for req in readiness["required_external_verifications"])

        mkt = web_app.get_groww_live_quote("RELIANCE.NS")
        assert mkt["quote"]["status"] == "OK"
        assert mkt["tick"]["last_price"] == 2950.0

        dry = web_app.validate_groww_order_dry_run(
            web_app.GrowwOrderDryRunRequest(
                symbol="RELIANCE.NS",
                side="BUY",
                order_type="LIMIT",
                product="CNC",
                quantity=2,
                price=2950.03,
            )
        )
        assert dry["dry_run_only"] is True
        assert dry["live_order_submitted"] is False
        assert dry["broker_validation"]["snapped_price"] == 2950.05
        assert dry["margin_check"]["margin_verified"] is True

        rec = web_app.reconcile_groww_account()
        assert rec["status"] == "RECONCILED"
        # Ensure zero live place_order SDK call was triggered
        assert mock_client.place_order.call_count == 0
    finally:
        web_app.groww_broker.disconnect()


def test_trader_service_enriches_risk_with_live_groww_quote_and_blocks_in_research_mode():
    from indian_equity_agent.web.trader_service import AutonomousTraderService

    ks = KillSwitch(persist=False)
    broker = GrowwBroker(
        api_key="k",
        access_token=_fake_jwt(3600),
        kill_switch=ks,
        lazy_init=True,
        enforce_live_authorization=True,
    )
    mock_client = MagicMock()
    mock_client.get_available_margin_details.return_value = {"clear_cash": 500000.0, "net_margin_used": 0.0}
    mock_client.get_positions_for_user.return_value = {"positions": []}
    mock_client.get_instrument_by_exchange_and_trading_symbol.return_value = {
        "trading_symbol": "RELIANCE",
        "tick_size": 0.05,
        "lot_size": 1,
        "buy_allowed": 1,
        "sell_allowed": 1,
    }
    mock_client.get_quote.return_value = {
        "last_price": 2950.0,
        "volume": 500000,
        "upper_circuit_limit": 2955.0,  # Intentionally near upper circuit -> CircuitLimitRule must catch!
        "lower_circuit_limit": 2650.0,
        "last_trade_time": datetime.now(IST).isoformat(),
    }
    broker._client = mock_client
    broker._is_authenticated = True

    svc = AutonomousTraderService(broker=broker, kill_switch=ks)
    # Force guarded broker reject direct call even bypassing RiskEngine to prove dual-layer lock
    ord_obj = Order(
        order_id="DUAL_LOCK_1",
        symbol="RELIANCE.NS",
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        product=ProductType.CNC,
        quantity=1,
        price=2950.0,
    )
    out = svc.broker.place_order(ord_obj)
    assert out.status == OrderStatus.REJECTED
    assert mock_client.place_order.call_count == 0

    # Verify MarketData quote + circuit lookup feeds RiskEngine cleanly
    tick, _ = broker.get_quote("RELIANCE.NS")
    inst = broker.get_instrument("RELIANCE.NS")
    dec = svc.risk_engine.evaluate_order(
        order=ord_obj,
        portfolio=broker.get_portfolio_state(),
        instrument=inst,
        quote=tick,
        context={"is_live_broker": True},
        skip_market_hours=True,
    )
    assert dec.approved is False
    assert "Circuit" in (dec.reason or "") or "Research Mode" in (dec.reason or "")
    assert asyncio.iscoroutinefunction(svc._evaluate_symbol)
