"""Phase 9 Tests: Encrypted Credential Vault, Official Groww Sync, Mode Gates, Risk Limits & Trading Desk UI."""

from __future__ import annotations

import importlib
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from apexquant.api.credentials import EncryptedCredentialVault
from indian_equity_agent.config import settings
from indian_equity_agent.core.models import Order, OrderSide, OrderStatus, OrderType, ProductType
from indian_equity_agent.execution.groww_broker import GrowwBroker
from indian_equity_agent.execution.paper_broker import PaperBroker
from indian_equity_agent.risk.engine import RiskEngine
from indian_equity_agent.risk.kill_switch import KillSwitch
from indian_equity_agent.web.trader_service import AutonomousTraderService

web_app = importlib.import_module("indian_equity_agent.web.app")


def test_encrypted_credential_vault_roundtrip_and_purge(tmp_path, monkeypatch):
    monkeypatch.delenv("APEXQUANT_VAULT_KEY", raising=False)
    vault = EncryptedCredentialVault(
        vault_path=tmp_path / ".groww_credentials.enc",
        key_path=tmp_path / ".vault.key",
    )
    vault.save_credentials(
        {
            "groww_api_key": "gk_live_12345678",
            "groww_api_secret": "sec_topsecret_9999",
            "groww_access_token": "jwt_header_payload_signature_token_xyz",
            "gemini_api_key": "AIzaSyTestKey1234",
        }
    )
    raw_bytes = vault.vault_path.read_bytes()
    assert b"sec_topsecret_9999" not in raw_bytes
    assert b"gk_live_12345678" not in raw_bytes

    loaded = vault.load_credentials()
    assert loaded["groww_api_key"] == "gk_live_12345678"
    assert loaded["gemini_api_key"] == "AIzaSyTestKey1234"
    assert vault.mask_value(loaded["groww_api_key"]).endswith("5678")

    vault.clear_groww_credentials()
    after = vault.load_credentials()
    assert "groww_api_key" not in after
    assert "groww_access_token" not in after
    assert after["gemini_api_key"] == "AIzaSyTestKey1234"

    vault.clear_all()
    assert vault.load_credentials() == {}


def test_groww_connect_disconnect_holdings_orders_no_fabrication(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    ks = KillSwitch(state_file=tmp_path / "ks_p9.json")
    broker = GrowwBroker(api_key="", api_secret="", access_token="", kill_switch=ks, cache_file=tmp_path / "gw.json")

    assert not broker.is_authenticated
    wallet0 = broker.get_wallet_margins()
    assert wallet0["status"] == "UNCONFIGURED"
    assert wallet0["available_cash"] == 0.0
    assert broker.get_holdings() == []
    assert broker.get_orders() == []

    mock_client = MagicMock()
    mock_client.get_user_profile.return_value = {"ucc": "UCC900123"}
    mock_client.get_available_margin_details.return_value = {
        "clear_cash": 12500.0,
        "net_margin_used": 2500.0,
        "collateral_available": 0.0,
        "equity_margin_details": {"cnc_balance_available": 10000.0},
    }
    mock_client.get_holdings_for_user.return_value = {
        "holdings": [
            {
                "trading_symbol": "TCS",
                "isin": "INE467B01029",
                "quantity": 2,
                "t1_quantity": 0,
                "average_price": 3800.0,
                "last_price": 3950.0,
            }
        ]
    }
    mock_client.get_positions_for_user.return_value = {"positions": []}
    mock_client.get_order_list.return_value = {
        "orders": [
            {
                "groww_order_id": "GW_ORD_101",
                "trading_symbol": "INFY",
                "transaction_type": "BUY",
                "order_status": "COMPLETE",
                "quantity": 3,
                "price": 1820.0,
                "average_fill_price": 1821.0,
                "product": "CNC",
                "order_type": "MARKET",
            }
        ]
    }

    with patch("growwapi.GrowwAPI", return_value=mock_client):
        res = broker.connect(api_key="test_key_1", access_token="valid_groww_session_token_longer_than_30_chars")  # noqa: S106

    assert res["connected"] is True
    assert res["ucc"] == "UCC900123"
    assert res["wallet"]["available_cash"] == 10000.0
    assert res["holdings_count"] == 1

    holdings = broker.get_holdings()
    assert len(holdings) == 1
    assert holdings[0]["symbol"] == "TCS"
    assert holdings[0]["pnl"] == 300.0

    orders = broker.get_orders()
    assert len(orders) == 1
    assert orders[0].order_id == "GW_ORD_101"
    assert orders[0].status == OrderStatus.FILLED

    broker.disconnect()
    assert not broker.is_authenticated
    assert broker.get_holdings() == []
    assert broker.get_wallet_margins()["status"] == "UNCONFIGURED"


def _run_sync_coro(coro):
    """Drives non-blocking async handlers without creating an OS socketpair loop."""
    try:
        coro.send(None)
    except StopIteration as exc:
        return exc.value
    finally:
        coro.close()
    raise AssertionError("Coroutine yielded unexpectedly in synchronous test")


def test_trading_mode_switch_requires_verification_and_confirmation(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    orig_rm = settings.research.research_mode
    orig_live = settings.research.allow_live_execution
    orig_bt = settings.broker.broker_type
    try:
        web_app.groww_broker.disconnect()
        monkeypatch.setattr(web_app, "shared_broker", web_app.paper_broker)

        # 1. Missing confirmation fails
        with pytest.raises(HTTPException) as exc1:
            _run_sync_coro(web_app.set_trading_mode(web_app.TradingModeRequest(mode="live", confirm_live_execution=False)))
        assert exc1.value.status_code == 400

        # 2. Unverified Groww fails even with confirmation
        with pytest.raises(HTTPException) as exc2:
            _run_sync_coro(web_app.set_trading_mode(web_app.TradingModeRequest(mode="live", confirm_live_execution=True)))
        assert exc2.value.status_code == 400

        # 3. Verified Groww + confirmation succeeds, then disconnect reverts cleanly to paper
        web_app.groww_broker._client = MagicMock()
        web_app.groww_broker._is_authenticated = True
        live_res = _run_sync_coro(web_app.set_trading_mode(web_app.TradingModeRequest(mode="live", confirm_live_execution=True)))
        assert live_res["trading_mode"] == "LIVE_GROWW"
        assert web_app.shared_broker is web_app.groww_broker

        paper_res = _run_sync_coro(web_app.set_trading_mode(web_app.TradingModeRequest(mode="paper", confirm_live_execution=False)))
        assert paper_res["trading_mode"] == "PAPER"
        assert web_app.shared_broker is web_app.paper_broker
    finally:
        settings.research.research_mode = orig_rm
        settings.research.allow_live_execution = orig_live
        settings.broker.broker_type = orig_bt
        web_app.groww_broker.disconnect()
        web_app.shared_broker = web_app.paper_broker
        web_app.trader_service.update_broker(web_app.paper_broker)
        web_app._invalidate_status_cache()


def test_risk_config_paper_holdings_and_order_ledger(tmp_path):
    orig_risk = settings.risk.model_copy()
    try:
        ks = KillSwitch(state_file=tmp_path / "ks_cfg.json")
        re = RiskEngine(kill_switch=ks)
        limits = re.update_limits(
            max_daily_loss_pct=1.5,
            max_drawdown_pct=4.5,
            max_open_positions=3,
            max_position_size_pct=12.0,
            max_risk_per_trade_pct=0.8,
            max_portfolio_exposure_pct=70.0,
        )
        assert limits["max_open_positions"] == 3
        assert limits["max_daily_loss_pct"] == 1.5
        assert limits["max_drawdown_pct"] == 4.5

        paper = PaperBroker(initial_capital=250000.0)
        svc = AutonomousTraderService(broker=paper, kill_switch=ks, risk_engine=re, state_file=tmp_path / "st.json")
        o = Order(
            order_id="PAPER_ORD_1",
            symbol="RELIANCE.NS",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            product=ProductType.CNC,
            quantity=4,
            price=2500.0,
        )
        filled = paper.place_order(o)
        svc._record_order_event(filled, strategy="trend_following", reason="test fill")

        holdings = paper.get_holdings()
        assert len(holdings) == 1
        assert holdings[0]["is_paper"] is True
        assert holdings[0]["symbol"] == "RELIANCE.NS"

        hist = svc.get_order_history()
        assert len(hist) >= 1
        assert hist[0]["order_id"] == "PAPER_ORD_1"
        assert svc.broker_mode == "PAPER"
    finally:
        settings.risk.max_position_size_pct = orig_risk.max_position_size_pct
        settings.risk.max_risk_per_trade_pct = orig_risk.max_risk_per_trade_pct
        settings.risk.max_portfolio_exposure_pct = orig_risk.max_portfolio_exposure_pct
        settings.risk.max_daily_loss_pct = orig_risk.max_daily_loss_pct
        settings.risk.max_drawdown_pct = orig_risk.max_drawdown_pct
        settings.risk.max_open_positions = orig_risk.max_open_positions


def test_trading_dashboard_html_and_post_auth_guards():
    html = web_app.trading_dashboard_html()
    for required in (
        "ApexQuant Trading Desk",
        "START AUTO TRADING",
        "Groww Official API Integration",
        "Open Positions",
        "Holdings",
        "Order History",
        "Risk Limits",
        "Performance Analytics",
        "KILL SWITCH",
        "function esc(",
        "/research",
    ):
        assert required in html

    # Verify all trading/broker POST endpoints require verify_api_access
    protected_paths = {
        "/api/trader/start",
        "/api/trader/stop",
        "/api/broker/groww/connect",
        "/api/broker/groww/disconnect",
        "/api/broker/groww/sync",
        "/api/trading/mode",
        "/api/risk/config",
        "/api/settings/save",
        "/api/kill-switch",
    }
    found = set()
    for route in web_app.app.routes:
        path = getattr(route, "path", None)
        methods = getattr(route, "methods", set())
        if path in protected_paths and "POST" in methods:
            deps = [d.dependency.__name__ for d in getattr(route, "dependencies", [])]
            assert "verify_api_access" in deps, f"Missing Bearer auth guard on POST {path}"
            found.add(path)
    assert found == protected_paths

    # Verify new GET endpoints return clean structured non-fabricated responses
    st = web_app.get_status()
    assert st["trading_mode"] == "PAPER"
    assert st["groww_connected"] is False
    gw = web_app.get_groww_status()
    assert gw["connected"] is False
    h = web_app.get_portfolio_holdings()
    assert h["trading_mode"] == "PAPER"
    o = web_app.get_order_book()
    assert isinstance(o["orders"], list)
    rc = web_app.get_risk_config()
    assert "risk_limits" in rc
    an = web_app.get_performance_analytics()
    assert isinstance(an["equity_curve"], list)
