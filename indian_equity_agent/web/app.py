"""FastAPI Web Application and Localhost Mission Control Dashboard for Indian Equities.

Provides a clean, streamlined, 100% web-based trading control center:
- Continuous background trading engine (Start/Stop)
- Configurable Max Loss, Min Loss / Target Profit, and Run Time duration
- Live Groww real wallet margin and P&L synchronization
- Real-time Gemini analysis and Groww execution terminal
- Active open position management with manual 1-click Exit and Emergency Close-All
- In-browser settings modal for Groww credentials and Gemini API key
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from apexquant.aee import aee_v1_router, get_aee_worker, should_auto_start_aee
from apexquant.agent import agent_v1_router, configure_agent_runtime, get_agent_worker
from apexquant.api.credentials import EncryptedCredentialVault
from apexquant.api.security import RateLimitMiddleware
from apexquant.api.security import verify_api_access as _verify_api_access

from ..ai_engine.gemini_analyst import GeminiMarketAnalyst
from ..config import settings
from ..core.logging_utils import configure_structured_logging
from ..core.models import Order, OrderSide, OrderType, ProductType
from ..core.symbols import format_nse_symbol, normalize_symbol
from ..execution import create_broker
from ..execution.base_broker import BaseBroker
from ..execution.cost_calculator import IndianCostCalculator
from ..execution.groww_broker import GrowwBroker
from ..execution.paper_broker import PaperBroker
from ..market_data.calendar import IndianMarketCalendar
from ..market_data.yfinance_source import YFinanceSource
from ..risk.engine import RiskEngine
from ..risk.kill_switch import KillSwitch
from .research_api import research_router
from .research_ui import RESEARCH_WORKSTATION_HTML
from .trader_service import AutonomousTraderService

configure_structured_logging(json_format=True)
logger = logging.getLogger("indian_equity_agent.web")

# Encrypted local credential vault & persistent shared system singletons
credential_vault = EncryptedCredentialVault()
_vault_creds = credential_vault.load_credentials()
if _vault_creds.get("gemini_api_key") and not settings.ai.api_key:
    settings.ai.api_key = _vault_creds["gemini_api_key"]
    os.environ["GEMINI_API_KEY"] = _vault_creds["gemini_api_key"]
    os.environ["GOOGLE_API_KEY"] = _vault_creds["gemini_api_key"]
if _vault_creds.get("groww_api_key") and not settings.broker.groww_api_key:
    settings.broker.groww_api_key = _vault_creds["groww_api_key"]
if _vault_creds.get("groww_api_secret") and not settings.broker.groww_api_secret:
    settings.broker.groww_api_secret = _vault_creds["groww_api_secret"]
if _vault_creds.get("groww_access_token") and not settings.broker.groww_access_token:
    settings.broker.groww_access_token = _vault_creds["groww_access_token"]

shared_kill_switch = KillSwitch()
paper_broker = PaperBroker(initial_capital=settings.broker.paper_initial_capital)
groww_broker = GrowwBroker(
    api_key=settings.broker.groww_api_key,
    api_secret=settings.broker.groww_api_secret,
    access_token=settings.broker.groww_access_token,
    kill_switch=shared_kill_switch,
    lazy_init=True,
    enforce_live_authorization=True,
)
if _vault_creds.get("groww_totp_secret"):
    groww_broker._totp_secret = _vault_creds["groww_totp_secret"]

# Strictly default to Paper Trading unless live trading is explicitly enabled and verified
_live_authorized = (
    not settings.research.research_mode
    and settings.research.allow_live_execution
    and settings.broker.broker_type.lower() == "groww"
    and groww_broker.is_authenticated
)
if _live_authorized:
    _effective_broker_type = "groww"
    shared_broker: BaseBroker = groww_broker
elif not settings.research.research_mode and settings.research.allow_live_execution and settings.broker.broker_type.lower() == "kite":
    _effective_broker_type = "kite"
    shared_broker = create_broker(broker_type="kite", kill_switch=shared_kill_switch)
else:
    _effective_broker_type = "paper"
    shared_broker = paper_broker

shared_risk_engine = RiskEngine(kill_switch=shared_kill_switch)
shared_ai_analyst = GeminiMarketAnalyst()
cost_calculator = IndianCostCalculator()
data_source = YFinanceSource()

# Autonomous Background Runner (never auto-executes real trades in paper/research mode)
trader_service = AutonomousTraderService(
    broker=shared_broker,
    kill_switch=shared_kill_switch,
    risk_engine=shared_risk_engine,
    ai_analyst=shared_ai_analyst,
)


configure_agent_runtime(
    lambda: {
        "shared_broker": shared_broker,
        "risk_engine": shared_risk_engine,
        "kill_switch": shared_kill_switch,
        "trader_service": trader_service,
    }
)


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    logger.info(
        f"Initializing ApexQuant Research & Trading Workstation (research_mode={settings.research.research_mode}, broker={_effective_broker_type})..."
    )
    agent_worker = get_agent_worker()
    agent_worker.start()
    aee_worker = get_aee_worker()
    if should_auto_start_aee():
        aee_worker.start()
    if (
        not settings.research.research_mode
        and settings.research.allow_live_execution
        and trader_service.was_running
        and not shared_kill_switch.is_active
    ):
        await trader_service.auto_resume_if_previously_running()
    else:
        trader_service.is_running = False
        trader_service.current_state = "STOPPED"
        trader_service._save_persistent_state()
    yield
    logger.info("Server shutting down, stopping workers and saving persistent state...")
    aee_worker.stop()
    agent_worker.stop(timeout_seconds=3.0)
    trader_service._save_persistent_state()


app = FastAPI(title="ApexQuant Autonomous Intelligence, Research & Trading Platform", version="3.1.0", lifespan=lifespan)
app.include_router(research_router)
app.include_router(agent_v1_router)
app.include_router(aee_v1_router)


@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    response = await call_next(request)
    response.headers["X-Request-ID"] = req_id
    return response


app.add_middleware(RateLimitMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.security.allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type", "Idempotency-Key", "X-Request-ID"],
)


def update_env_file(updates: Dict[str, str]):
    """Persists updated configuration to .env securely without losing comments."""
    env_path = settings.project_root / ".env"
    lines = []
    if env_path.exists():
        try:
            lines = env_path.read_text(encoding="utf-8").splitlines()
        except Exception:
            lines = []

    new_lines = []
    found_keys = set()

    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key, _ = stripped.split("=", 1)
            key = key.strip()
            if key in updates:
                new_lines.append(f"{key}={updates[key]}")
                found_keys.add(key)
                continue
        new_lines.append(line)

    for k, v in updates.items():
        if k not in found_keys and v:
            new_lines.append(f"{k}={v}")

    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


# Request Models
class KillSwitchRequest(BaseModel):
    action: str  # "trigger" or "reset"
    reason: Optional[str] = "Operator action via Web Mission Control"
    token: Optional[str] = ""


class StartTraderRequest(BaseModel):
    watchlist: Optional[List[str]] = None
    strategy: Optional[str] = "auto"
    scan_interval: Optional[int] = 15
    max_loss_inr: Optional[float] = 5000.0
    target_profit_inr: Optional[float] = 10000.0
    runtime_minutes: Optional[int] = 0
    use_mock: Optional[bool] = False


class PositionCloseRequest(BaseModel):
    symbol: str


class SettingsUpdateRequest(BaseModel):
    gemini_api_key: Optional[str] = None
    groww_api_key: Optional[str] = None
    groww_api_secret: Optional[str] = None
    groww_access_token: Optional[str] = None
    groww_totp_secret: Optional[str] = None
    max_loss_inr: Optional[float] = None
    target_profit_inr: Optional[float] = None


class GrowwConnectRequest(BaseModel):
    api_key: Optional[str] = None
    api_secret: Optional[str] = None
    access_token: Optional[str] = None
    totp_code: Optional[str] = None
    totp_secret: Optional[str] = None
    enable_live_trading: bool = False
    confirm_live_execution: bool = False


class TradingModeRequest(BaseModel):
    mode: str  # "paper" or "live"
    confirm_live_execution: bool = False


class RiskConfigRequest(BaseModel):
    max_loss_inr: Optional[float] = None
    target_profit_inr: Optional[float] = None
    max_daily_loss_pct: Optional[float] = None
    max_drawdown_pct: Optional[float] = None
    max_open_positions: Optional[int] = None
    max_position_size_pct: Optional[float] = None
    max_risk_per_trade_pct: Optional[float] = None
    max_portfolio_exposure_pct: Optional[float] = None
    scan_interval: Optional[int] = None
    runtime_minutes: Optional[int] = None
    strategy: Optional[str] = None
    watchlist: Optional[List[str]] = None


_cached_status_dict = None
_cached_status_ts = 0.0
_cached_quotes: Dict[str, Any] = {}
_cached_quotes_ts = 0.0


def _current_trading_mode() -> str:
    if (
        isinstance(shared_broker, GrowwBroker)
        and not settings.research.research_mode
        and settings.research.allow_live_execution
    ):
        return "LIVE_GROWW"
    return "PAPER"


def _invalidate_status_cache() -> None:
    global _cached_status_dict, _cached_status_ts
    _cached_status_dict = None
    _cached_status_ts = 0.0

@app.get("/api/status")
def get_status():
    """Returns real-time system, market, and runner status with exact statutory charges."""
    global _cached_status_dict, _cached_status_ts
    try:
        now_ts = time.time()
        if _cached_status_dict is not None and (now_ts - _cached_status_ts < 4.0):
            return _cached_status_dict

        now_ist = IndianMarketCalendar.now_ist()
        portfolio = shared_broker.get_portfolio_state()
        wallet_info = shared_broker.get_wallet_margins()
        trader_status = trader_service.get_status()

        # Calculate open positions statutory charges & taxes with precision
        open_charges = 0.0
        open_brokerage = 0.0
        open_taxes = 0.0
        open_incurred_charges = 0.0
        open_projected_exit_charges = 0.0
        open_stt = 0.0
        open_exchange_charges = 0.0
        open_gst = 0.0
        open_stamp_duty = 0.0
        open_sebi = 0.0
        total_unrealized_pnl = 0.0
        enhanced_positions = []

        for pos in portfolio.positions.values():
            if pos.quantity != 0:
                if pos.current_price <= 0:
                    try:
                        q = data_source.get_quote(pos.symbol)
                        if q and q.last_price > 0:
                            pos.current_price = q.last_price
                    except Exception as exc:
                        logger.debug("Live quote refresh skipped for %s: %s", pos.symbol, exc)
                if pos.average_entry_price <= 0 and pos.current_price > 0:
                    pos.average_entry_price = pos.current_price

                if pos.stop_loss <= 0 and pos.average_entry_price > 0:
                    pos.stop_loss = round(pos.average_entry_price * 1.015, 2) if pos.quantity < 0 else round(pos.average_entry_price * 0.985, 2)
                if pos.target_price <= 0 and pos.average_entry_price > 0:
                    pos.target_price = round(pos.average_entry_price * 0.97, 2) if pos.quantity < 0 else round(pos.average_entry_price * 1.03, 2)

                qty = abs(pos.quantity)
                cur_p = pos.current_price if pos.current_price > 0 else pos.average_entry_price
                is_short = pos.quantity < 0

                # Recalculate accurate unrealized gross PnL
                if pos.average_entry_price > 0 and cur_p > 0:
                    pos_pnl = (cur_p - pos.average_entry_price) * pos.quantity if pos.quantity > 0 else (pos.average_entry_price - cur_p) * abs(pos.quantity)
                    pos.unrealized_pnl = round(pos_pnl, 2)
                total_unrealized_pnl += pos.unrealized_pnl

                # 1. Entry Leg: already executed & incurred
                entry_side = OrderSide.SELL if is_short else OrderSide.BUY
                entry_costs = cost_calculator.calculate_single_leg_costs(
                    side=entry_side,
                    quantity=qty,
                    price=pos.average_entry_price,
                    product=pos.product,
                )

                # 2. Exit Leg: projected when closing at LTP
                exit_side = OrderSide.BUY if is_short else OrderSide.SELL
                exit_costs = cost_calculator.calculate_single_leg_costs(
                    side=exit_side,
                    quantity=qty,
                    price=cur_p,
                    product=pos.product,
                )

                pos_roundtrip_charges = round(entry_costs["total_charges"] + exit_costs["total_charges"], 2)
                pos_incurred = round(entry_costs["total_charges"], 2)
                pos_exit_est = round(exit_costs["total_charges"], 2)

                open_charges += pos_roundtrip_charges
                open_incurred_charges += pos_incurred
                open_projected_exit_charges += pos_exit_est
                open_brokerage += (entry_costs["brokerage"] + exit_costs["brokerage"])
                open_stt += (entry_costs["stt"] + exit_costs["stt"])
                open_exchange_charges += (entry_costs["exchange_charges"] + exit_costs["exchange_charges"])
                open_gst += (entry_costs["gst"] + exit_costs["gst"])
                open_stamp_duty += (entry_costs["stamp_duty"] + exit_costs["stamp_duty"])
                open_sebi += (entry_costs["sebi_charges"] + entry_costs.get("ipft_charges", 0.0) + exit_costs["sebi_charges"] + exit_costs.get("ipft_charges", 0.0))
                open_taxes += (pos_roundtrip_charges - (entry_costs["brokerage"] + exit_costs["brokerage"]))

                pos_net_pnl = round(pos.unrealized_pnl - pos_roundtrip_charges, 2)
                pos_val = round(qty * cur_p, 2)

                enhanced_positions.append({
                    "symbol": pos.symbol,
                    "product": pos.product.value if hasattr(pos.product, "value") else str(pos.product),
                    "quantity": pos.quantity,
                    "average_entry_price": round(pos.average_entry_price, 2),
                    "current_price": round(cur_p, 2),
                    "stop_loss": round(pos.stop_loss, 2),
                    "target_price": round(pos.target_price, 2),
                    "unrealized_pnl": round(pos.unrealized_pnl, 2),
                    "net_unrealized_pnl": pos_net_pnl,
                    "est_charges": pos_roundtrip_charges,
                    "incurred_charges": pos_incurred,
                    "position_value": pos_val,
                })

        realized_gross_pnl = round(portfolio.daily_realized_pnl, 2)
        realized_charges = round(trader_service.accumulated_charges, 2)
        realized_net_pnl = round(realized_gross_pnl - realized_charges, 2)

        total_charges = round(open_charges + realized_charges, 2)
        total_brokerage = round(open_brokerage + getattr(trader_service, "accumulated_brokerage", 0.0), 2)
        total_taxes = round(open_taxes + getattr(trader_service, "accumulated_taxes", 0.0), 2)
        total_stt = round(open_stt + getattr(trader_service, "accumulated_stt", 0.0), 2)
        total_gst = round(open_gst + getattr(trader_service, "accumulated_gst", 0.0), 2)
        total_stamp_duty = round(open_stamp_duty + getattr(trader_service, "accumulated_stamp_duty", 0.0), 2)
        total_exchange = round(open_exchange_charges + getattr(trader_service, "accumulated_exchange_charges", 0.0), 2)
        total_sebi = round(open_sebi + getattr(trader_service, "accumulated_sebi", 0.0), 4)

        daily_gross_pnl = round(realized_gross_pnl + total_unrealized_pnl, 2)
        daily_net_pnl = round(daily_gross_pnl - total_charges, 2)
        incurred_charges = round(realized_charges + open_incurred_charges, 2)
        incurred_net_pnl = round(daily_gross_pnl - incurred_charges, 2)

        if isinstance(wallet_info, dict):
            wallet_info["unrealized_pnl"] = round(total_unrealized_pnl, 2)
            wallet_info["daily_total_pnl"] = daily_gross_pnl

        target_profit = float(trader_service.target_profit_inr or 10000.0)
        profit_remaining = max(0.0, round(target_profit - daily_net_pnl, 2)) if target_profit > 0 else 0.0
        profit_progress_pct = round(min(100.0, max(0.0, (daily_net_pnl / target_profit) * 100.0)), 1) if target_profit > 0 else 0.0
        profit_achieved = (daily_net_pnl >= target_profit) if target_profit > 0 else False

        holdings = shared_broker.get_holdings()
        holdings_val = round(sum(float(h.get("market_value", 0.0)) for h in holdings), 2)
        mode_now = _current_trading_mode()

        if groww_broker.is_authenticated:
            groww_holdings = holdings if isinstance(shared_broker, GrowwBroker) else groww_broker.get_holdings()
            groww_holdings_val = round(sum(float(h.get("market_value", 0.0)) for h in groww_holdings), 2)
            raw_gw_wallet = wallet_info if isinstance(shared_broker, GrowwBroker) else groww_broker.get_wallet_margins()
            groww_wallet = dict(raw_gw_wallet) if isinstance(raw_gw_wallet, dict) else {}
            gw_cash = float(groww_wallet.get("available_cash", 0.0))
            gw_used = float(groww_wallet.get("used_margin", 0.0))
            gw_coll = float(groww_wallet.get("collateral", 0.0))
            gw_unreal = float(groww_wallet.get("unrealized_pnl", 0.0))
            gw_trading_bal = round(float(groww_wallet.get("total_equity", gw_cash + gw_used + gw_coll + gw_unreal)), 2)
            groww_wallet["holdings_value"] = groww_holdings_val
            groww_wallet["holdings_count"] = len(groww_holdings)
            groww_wallet["trading_balance"] = gw_trading_bal
            groww_wallet["total_account_value"] = round(gw_trading_bal + groww_holdings_val, 2)
        else:
            groww_holdings = []
            groww_holdings_val = 0.0
            groww_wallet = dict(groww_broker.get_wallet_margins() or {})
            groww_wallet.setdefault("holdings_value", 0.0)
            groww_wallet.setdefault("holdings_count", 0)
            groww_wallet.setdefault("trading_balance", 0.0)
            groww_wallet.setdefault("total_account_value", 0.0)

        if mode_now == "LIVE_GROWW" and isinstance(wallet_info, dict):
            tot_val = round(float(groww_wallet.get("total_account_value", 0.0)), 2)
        else:
            tot_val = max(
                0.0,
                round(
                    portfolio.cash
                    + total_unrealized_pnl
                    + holdings_val
                    + (wallet_info.get("used_margin", 0.0) if isinstance(wallet_info, dict) else 0.0),
                    2,
                ),
            )

        trader_service.record_balance_snapshot(
            cash=portfolio.cash,
            total_equity=tot_val,
            net_pnl=daily_net_pnl,
            holdings_value=holdings_val,
            mode=mode_now,
            groww_connected=groww_broker.is_authenticated,
            groww_cash=float(groww_wallet.get("available_cash", 0.0)),
            groww_total=float(groww_wallet.get("total_account_value", 0.0)),
        )

        res = {
            "timestamp_ist": now_ist.strftime("%Y-%m-%d %H:%M:%S IST"),
            "is_market_open": IndianMarketCalendar.is_market_open(now_ist),
            "is_entry_allowed": IndianMarketCalendar.is_entry_allowed(now_ist),
            "is_squareoff_time": IndianMarketCalendar.is_squareoff_time(now_ist),
            "kill_switch_active": shared_kill_switch.is_active,
            "kill_switch_reason": shared_kill_switch.reason,
            "broker_type": "GROWW" if isinstance(shared_broker, GrowwBroker) else ("KITE" if settings.broker.broker_type.lower() == "kite" and mode_now != "PAPER" else "PAPER"),
            "trading_mode": mode_now,
            "allow_live_execution": bool(settings.research.allow_live_execution),
            "research_mode": settings.research.research_mode,
            "ai_enabled": settings.ai.enable_ai_analysis and bool(settings.ai.api_key),
            "groww_connected": groww_broker.is_authenticated,
            "groww": groww_wallet,
            "trader": trader_status,
            "wallet": wallet_info,
            "risk_limits": shared_risk_engine.get_limits(),
            "portfolio": {
                "cash": round(portfolio.cash, 2),
                "total_portfolio_value": tot_val,
                "total_equity": tot_val,
                "holdings_value": holdings_val,
                "holdings_count": len(holdings),
                "peak_equity": round(portfolio.peak_equity, 2),
                "daily_realized_pnl": realized_gross_pnl,
                "daily_realized_net_pnl": realized_net_pnl,
                "daily_realized_charges": realized_charges,
                "daily_unrealized_pnl": round(total_unrealized_pnl, 2),
                "daily_gross_pnl": daily_gross_pnl,
                "daily_total_pnl": daily_gross_pnl,
                "total_charges": total_charges,
                "total_brokerage": total_brokerage,
                "total_taxes": total_taxes,
                "total_stt": total_stt,
                "total_gst": total_gst,
                "total_stamp_duty": total_stamp_duty,
                "total_exchange_charges": total_exchange,
                "total_sebi_charges": total_sebi,
                "open_charges": round(open_charges, 2),
                "open_incurred_charges": round(open_incurred_charges, 2),
                "open_projected_exit_charges": round(open_projected_exit_charges, 2),
                "daily_net_pnl": daily_net_pnl,
                "incurred_charges_today": incurred_charges,
                "incurred_net_day_pnl": incurred_net_pnl,
                "target_profit_inr": target_profit,
                "profit_to_achieve": profit_remaining,
                "profit_progress_pct": profit_progress_pct,
                "profit_achieved": profit_achieved,
                "drawdown_pct": round(portfolio.current_drawdown_pct * 100, 2),
                "exposure_pct": round(portfolio.total_exposure_pct * 100, 2),
                "open_positions_count": len(enhanced_positions),
            },
            "positions": enhanced_positions,
        }
        _cached_status_dict = res
        _cached_status_ts = now_ts
        return res
    except Exception as e:
        logger.error("Error in /api/status: %s", e, exc_info=True)
        now_ist = IndianMarketCalendar.now_ist()
        wallet_info = shared_broker.get_wallet_margins() if shared_broker else {}
        w = wallet_info if isinstance(wallet_info, dict) else {}

        def _safe_f(v, d=0.0):
            try:
                return float(v) if v is not None else float(d)
            except Exception:
                return float(d)

        return {
            "timestamp_ist": now_ist.strftime("%Y-%m-%d %H:%M:%S IST"),
            "is_market_open": IndianMarketCalendar.is_market_open(now_ist),
            "is_entry_allowed": IndianMarketCalendar.is_entry_allowed(now_ist),
            "is_squareoff_time": IndianMarketCalendar.is_squareoff_time(now_ist),
            "kill_switch_active": shared_kill_switch.is_active,
            "kill_switch_reason": shared_kill_switch.reason,
            "broker_type": settings.broker.broker_type.upper(),
            "research_mode": settings.research.research_mode,
            "ai_enabled": settings.ai.enable_ai_analysis and bool(settings.ai.api_key),
            "trader": trader_service.get_status(),
            "wallet": w,
            "portfolio": {
                "cash": _safe_f(w.get("available_cash"), 0.0),
                "total_portfolio_value": _safe_f(w.get("total_equity"), 0.0),
                "total_equity": _safe_f(w.get("total_equity"), 0.0),
                "peak_equity": _safe_f(w.get("total_equity"), 0.0),
                "daily_realized_pnl": _safe_f(w.get("daily_realized_pnl"), 0.0),
                "daily_gross_pnl": _safe_f(w.get("daily_total_pnl"), 0.0),
                "daily_total_pnl": _safe_f(w.get("daily_total_pnl"), 0.0),
                "total_charges": 0.0,
                "total_brokerage": 0.0,
                "total_taxes": 0.0,
                "daily_net_pnl": _safe_f(w.get("daily_total_pnl"), 0.0),
                "target_profit_inr": 10000.0,
                "profit_to_achieve": 10000.0,
                "profit_progress_pct": 0.0,
                "profit_achieved": False,
                "drawdown_pct": 0.0,
                "exposure_pct": 0.0,
                "open_positions_count": int(w.get("positions_count") or 0),
            },
            "positions": [],
            "error": "Internal status computation error. Check server logs.",
        }


@app.get("/api/debug-status")
def debug_status():
    """Diagnostic endpoint to inspect individual status pipeline steps safely."""
    steps: Dict[str, Any] = {}
    try:
        steps["1_start"] = "ok"
        now_ist = IndianMarketCalendar.now_ist()
        steps["2_calendar"] = str(now_ist)
        p = shared_broker.get_portfolio_state()
        steps["3_portfolio"] = {
            "cash": p.cash,
            "total_equity": p.total_equity,
            "positions_keys": list(p.positions.keys()),
        }
        w = shared_broker.get_wallet_margins()
        steps["4_wallet_status"] = w.get("status") if isinstance(w, dict) else "unknown"
        t = trader_service.get_status()
        steps["5_trader_state"] = t.get("state") if isinstance(t, dict) else "unknown"
        return {"success": True, "steps": steps}
    except Exception as e:
        logger.error("Debug status failure: %s", e, exc_info=True)
        return {"success": False, "steps": steps, "error": "Diagnostic error"}


@app.get("/api/wallet")
def get_wallet():
    """Fetches live Groww Real Wallet margins and P&L."""
    return shared_broker.get_wallet_margins()


@app.post("/api/trader/start", dependencies=[Depends(_verify_api_access)])
async def start_trader(req: StartTraderRequest):
    """Starts continuous background autonomous trading loop (never bypasses kill switch)."""
    if shared_kill_switch.is_active:
        raise HTTPException(
            status_code=400,
            detail=f"Emergency Kill Switch is ACTIVE ({shared_kill_switch.reason}). Explicitly reset the kill switch before starting.",
        )

    res = await trader_service.start(
        watchlist=req.watchlist,
        strategy=req.strategy,
        scan_interval=req.scan_interval,
        max_loss_inr=req.max_loss_inr,
        target_profit_inr=req.target_profit_inr,
        runtime_minutes=req.runtime_minutes,
        use_mock=bool(req.use_mock),
    )
    _invalidate_status_cache()
    return res


@app.post("/api/trader/stop", dependencies=[Depends(_verify_api_access)])
async def stop_trader():
    """Stops continuous background autonomous trading loop."""
    res = await trader_service.stop()
    _invalidate_status_cache()
    return res


@app.get("/api/trader/status")
async def get_trader_status():
    """Returns autonomous runner status."""
    return trader_service.get_status()


@app.get("/api/evolution")
def get_strategy_evolution():
    """Returns adaptive strategy evolution, dynamic weights, and continuous learning metrics."""
    return trader_service.evolution_engine.get_evolution_summary()


@app.get("/api/logs/stream")
async def get_logs_stream(limit: int = 100):
    """Returns live event stream for the in-browser terminal."""
    return trader_service.get_logs(limit=limit)


@app.post("/api/logs/clear", dependencies=[Depends(_verify_api_access)])
async def clear_logs():
    """Clears the in-memory activity log buffer."""
    if hasattr(trader_service, 'event_logs'):
        trader_service.event_logs.clear()
    return {"status": "ok", "message": "Logs cleared"}


@app.post("/api/positions/close", dependencies=[Depends(_verify_api_access)])
def close_single_position(req: PositionCloseRequest):
    """Manually squares off an individual open position."""
    res = trader_service.manual_close_position(req.symbol)
    _invalidate_status_cache()
    return res


@app.post("/api/positions/close-all", dependencies=[Depends(_verify_api_access)])
def close_all_positions():
    """Emergency close of all open positions at market price."""
    res = trader_service.close_all_positions()
    _invalidate_status_cache()
    return res


@app.get("/api/settings")
def get_settings():
    """Returns redacted credential status and current active research/risk limits."""
    return {
        "broker_type": trader_service.broker_mode,
        "trading_mode": _current_trading_mode(),
        "research_mode": settings.research.research_mode,
        "allow_live_execution": settings.research.allow_live_execution,
        "groww_connected": groww_broker.is_authenticated,
        "gemini_api_key_set": bool(settings.ai.api_key),
        "gemini_api_key_preview": EncryptedCredentialVault.mask_value(settings.ai.api_key),
        "groww_api_key_set": bool(groww_broker.api_key or settings.broker.groww_api_key),
        "groww_api_key_preview": EncryptedCredentialVault.mask_value(groww_broker.api_key or settings.broker.groww_api_key),
        "groww_api_secret_set": bool(groww_broker.api_secret or settings.broker.groww_api_secret),
        "groww_access_token_set": bool(groww_broker.access_token or settings.broker.groww_access_token),
        "groww_access_token_preview": EncryptedCredentialVault.mask_value(groww_broker.access_token or settings.broker.groww_access_token),
        "max_loss_inr": trader_service.max_loss_inr,
        "target_profit_inr": trader_service.target_profit_inr,
        "runtime_minutes": trader_service.runtime_minutes,
        "watchlist": trader_service.watchlist,
        "scan_interval": trader_service.scan_interval_seconds,
        "strategy": trader_service.strategy_name,
        "risk_limits": shared_risk_engine.get_limits(),
    }


@app.post("/api/settings/save", dependencies=[Depends(_verify_api_access)])
def save_settings(req: SettingsUpdateRequest):
    """Saves credentials into the encrypted vault & updates limits without enabling live execution automatically."""
    global shared_ai_analyst

    vault_updates: Dict[str, str] = {}

    if req.gemini_api_key and req.gemini_api_key.strip():
        key = req.gemini_api_key.strip()
        settings.ai.api_key = key
        os.environ["GEMINI_API_KEY"] = key
        os.environ["GOOGLE_API_KEY"] = key
        vault_updates["gemini_api_key"] = key
        shared_ai_analyst = GeminiMarketAnalyst(api_key=key)
        trader_service.ai_analyst = shared_ai_analyst

    if req.groww_api_key and req.groww_api_key.strip():
        k = req.groww_api_key.strip()
        settings.broker.groww_api_key = k
        groww_broker.api_key = k
        vault_updates["groww_api_key"] = k

    if req.groww_api_secret and req.groww_api_secret.strip():
        s = req.groww_api_secret.strip()
        settings.broker.groww_api_secret = s
        groww_broker.api_secret = s
        vault_updates["groww_api_secret"] = s

    if req.groww_access_token and req.groww_access_token.strip():
        t = req.groww_access_token.strip()
        settings.broker.groww_access_token = t
        groww_broker.access_token = t
        vault_updates["groww_access_token"] = t

    if req.groww_totp_secret and req.groww_totp_secret.strip():
        totp_s = req.groww_totp_secret.strip()
        groww_broker._totp_secret = totp_s
        vault_updates["groww_totp_secret"] = totp_s

    if req.max_loss_inr is not None and req.max_loss_inr > 0:
        trader_service.max_loss_inr = req.max_loss_inr

    if req.target_profit_inr is not None and req.target_profit_inr > 0:
        trader_service.target_profit_inr = req.target_profit_inr

    if vault_updates:
        credential_vault.save_credentials(vault_updates)

    if any(k.startswith("groww_") for k in vault_updates):
        groww_broker.connect()

    _invalidate_status_cache()
    trader_service._symbol_cooldown.clear()
    return {
        "status": "SUCCESS",
        "trading_mode": _current_trading_mode(),
        "groww_connected": groww_broker.is_authenticated,
        "message": (
            f"Settings stored in encrypted vault (trading_mode={_current_trading_mode()}, "
            f"groww_connected={groww_broker.is_authenticated})."
        ),
    }


@app.get("/api/broker/groww/status")
def get_groww_status():
    """Returns real-time Groww session verification status, margins, Demat holdings value, and UCC without fake defaults."""
    wallet = dict(groww_broker.get_wallet_margins() or {})
    connected = groww_broker.is_authenticated and wallet.get("status") == "CONNECTED"
    groww_holdings = groww_broker.get_holdings() if connected else []
    holdings_val = round(sum(float(h.get("market_value", 0.0)) for h in groww_holdings), 2)
    trading_bal = round(float(wallet.get("total_equity", 0.0)), 2)
    return {
        "connected": connected,
        "status": wallet.get("status", "UNCONFIGURED"),
        "ucc": wallet.get("ucc", ""),
        "available_cash": wallet.get("available_cash", 0.0),
        "used_margin": wallet.get("used_margin", 0.0),
        "collateral": wallet.get("collateral", 0.0),
        "total_equity": wallet.get("total_equity", 0.0),
        "trading_balance": trading_bal,
        "holdings_value": holdings_val,
        "holdings_count": len(groww_holdings),
        "total_account_value": round(trading_bal + holdings_val, 2) if connected else 0.0,
        "daily_realized_pnl": wallet.get("daily_realized_pnl", 0.0),
        "unrealized_pnl": wallet.get("unrealized_pnl", 0.0),
        "message": wallet.get("message", ""),
        "public_ip": wallet.get("public_ip", ""),
        "ip_whitelist_required": wallet.get("ip_whitelist_required", False),
        "api_key_masked": EncryptedCredentialVault.mask_value(groww_broker.api_key),
        "access_token_masked": EncryptedCredentialVault.mask_value(groww_broker.access_token),
        "trading_mode": _current_trading_mode(),
        "allow_live_execution": bool(settings.research.allow_live_execution),
    }


@app.post("/api/broker/groww/connect", dependencies=[Depends(_verify_api_access)])
def connect_groww_account(req: GrowwConnectRequest):
    """Connects and verifies Groww credentials directly against official Groww APIs."""
    global shared_broker, _effective_broker_type

    if not any([req.api_key, req.access_token, groww_broker.api_key, groww_broker.access_token]):
        raise HTTPException(status_code=400, detail="Provide Groww API Key or Daily Access Token.")

    res = groww_broker.connect(
        api_key=req.api_key,
        api_secret=req.api_secret,
        access_token=req.access_token,
        totp_code=req.totp_code,
        totp_secret=req.totp_secret,
    )

    if res.get("connected"):
        to_vault: Dict[str, str] = {}
        if groww_broker.api_key:
            settings.broker.groww_api_key = groww_broker.api_key
            to_vault["groww_api_key"] = groww_broker.api_key
        if groww_broker.api_secret:
            settings.broker.groww_api_secret = groww_broker.api_secret
            to_vault["groww_api_secret"] = groww_broker.api_secret
        if groww_broker.access_token:
            settings.broker.groww_access_token = groww_broker.access_token
            to_vault["groww_access_token"] = groww_broker.access_token
        if groww_broker._totp_secret:
            to_vault["groww_totp_secret"] = groww_broker._totp_secret
        if to_vault:
            credential_vault.save_credentials(to_vault)

        trader_service._log(
            "GROWW",
            f"Groww account verified cleanly via official API (UCC: {res.get('ucc') or 'Active'}).",
            "SUCCESS",
        )
        if (
            req.enable_live_trading
            and req.confirm_live_execution
            and os.getenv("APEXQUANT_HARD_RESEARCH_LOCK", "").strip().lower() not in ("1", "true", "yes")
        ):
            settings.research.research_mode = False
            settings.research.allow_live_execution = True
            settings.broker.broker_type = "groww"
            _effective_broker_type = "groww"
            shared_broker = groww_broker
            trader_service.update_broker(groww_broker)
    else:
        trader_service._log("GROWW", f"Groww verification failed: {res.get('message')}", "WARNING")

    _invalidate_status_cache()
    res["trading_mode"] = _current_trading_mode()
    res["allow_live_execution"] = bool(settings.research.allow_live_execution)
    return res


@app.post("/api/broker/groww/disconnect", dependencies=[Depends(_verify_api_access)])
async def disconnect_groww_account():
    """Disconnects Groww session, purges encrypted Groww tokens, and reverts safely to Paper mode."""
    global shared_broker, _effective_broker_type

    if trader_service.is_running and _current_trading_mode() != "PAPER":
        await trader_service.stop()

    groww_broker.disconnect()
    credential_vault.clear_groww_credentials()
    settings.broker.groww_api_key = ""
    settings.broker.groww_api_secret = ""
    settings.broker.groww_access_token = ""
    for env_k in ("GROWW_API_KEY", "GROWW_API_SECRET", "GROWW_ACCESS_TOKEN"):
        os.environ.pop(env_k, None)

    settings.research.research_mode = True
    settings.research.allow_live_execution = False
    settings.broker.broker_type = "paper"
    _effective_broker_type = "paper"
    shared_broker = paper_broker
    trader_service.update_broker(paper_broker)
    trader_service._log("GROWW", "Groww account disconnected and credentials cleared. Active mode reverted to PAPER.", "INFO")
    _invalidate_status_cache()
    return {
        "connected": False,
        "status": "DISCONNECTED",
        "trading_mode": "PAPER",
        "message": "Groww account disconnected and credentials purged.",
    }


@app.post("/api/broker/groww/sync", dependencies=[Depends(_verify_api_access)])
def sync_groww_account():
    """Forces immediate live synchronization of Groww wallet margins, holdings, positions, and orders."""
    if not groww_broker.is_authenticated:
        raise HTTPException(status_code=400, detail="Groww account is not connected or verified.")
    groww_broker._cached_portfolio_ts = 0.0
    groww_broker._cached_wallet_ts = 0.0
    groww_broker._cached_positions_ts = 0.0
    groww_broker._cached_holdings_ts = 0.0
    wallet = groww_broker.get_wallet_margins()
    holdings = groww_broker.get_holdings()
    positions = groww_broker.get_positions()
    orders = groww_broker.get_orders()
    _invalidate_status_cache()
    return {
        "status": wallet.get("status"),
        "connected": groww_broker.is_authenticated and wallet.get("status") == "CONNECTED",
        "wallet": wallet,
        "holdings_count": len(holdings),
        "positions_count": len(positions),
        "orders_count": len(orders),
    }


class GrowwOrderDryRunRequest(BaseModel):
    symbol: str
    side: str = "BUY"
    order_type: str = "LIMIT"
    product: str = "CNC"
    quantity: int = 1
    price: float = 0.0
    trigger_price: float = 0.0
    exchange: str = "NSE"
    validity: str = "DAY"
    check_broker_margin: bool = True


@app.get("/api/broker/groww/readiness")
def get_groww_compliance_readiness():
    """Verifies Groww API permissions, JWT expiry, static IP, OPS ceiling, and non-execution lock."""
    return groww_broker.get_compliance_readiness().model_dump()


@app.post("/api/broker/groww/refresh", dependencies=[Depends(_verify_api_access)])
def refresh_groww_session(totp_code: Optional[str] = None):
    """Attempts thread-safe session refresh/re-authentication without deleting saved keys."""
    out = groww_broker.refresh_session(totp_code=totp_code)
    _invalidate_status_cache()
    return out


@app.get("/api/broker/groww/market/{symbol}")
def get_groww_live_quote(symbol: str, exchange: str = "NSE"):
    """Fetches permitted real-time quote & circuit limits directly from GrowwAPI (never fabricates offline prices)."""
    if not groww_broker.is_authenticated:
        raise HTTPException(status_code=400, detail="Groww account must be connected to fetch permitted Groww market quotes.")
    tick, meta = groww_broker.get_quote(symbol, exchange=exchange, segment="CASH")
    inst = groww_broker.get_instrument(symbol, exchange=exchange)
    return {
        "quote": meta,
        "tick": tick.model_dump(mode="json") if tick else None,
        "instrument": inst.model_dump() if inst else None,
    }


@app.post("/api/broker/groww/orders/validate", dependencies=[Depends(_verify_api_access)])
def validate_groww_order_dry_run(req: GrowwOrderDryRunRequest):
    """Validates order geometry, tick rounding, RiskEngine rules & optional Groww margin WITHOUT submitting any trade."""
    otype_raw = req.order_type.strip().upper()
    if otype_raw == "MARKET":
        otype = OrderType.MARKET
    elif otype_raw == "SL":
        otype = OrderType.SL
    elif otype_raw in ("SL_M", "SL-M"):
        otype = OrderType.SL_M
    else:
        otype = OrderType.LIMIT

    ord_obj = Order(
        order_id=f"DRYRUN_{uuid.uuid4().hex[:8]}",
        symbol=req.symbol,
        side=OrderSide.SELL if req.side.strip().upper() == "SELL" else OrderSide.BUY,
        order_type=otype,
        product=ProductType.MIS if req.product.strip().upper() == "MIS" else ProductType.CNC,
        quantity=max(1, req.quantity),
        price=float(req.price or 0.0),
        trigger_price=float(req.trigger_price or 0.0),
    )
    inst = groww_broker.get_instrument(req.symbol, exchange=req.exchange) if groww_broker.is_authenticated else None
    val = groww_broker.validate_order(
        ord_obj,
        exchange=req.exchange,
        validity=req.validity,
        instrument=inst,
    )
    portfolio = shared_broker.get_portfolio_state()
    risk_decision = shared_risk_engine.evaluate_order(
        order=ord_obj,
        portfolio=portfolio,
        instrument=inst,
        context={"is_live_broker": _current_trading_mode() != "PAPER"},
    )
    margin_check = (
        groww_broker.check_order_margin(ord_obj, exchange=req.exchange)
        if (req.check_broker_margin and groww_broker.is_authenticated and val.valid)
        else {"status": "SKIPPED_OR_DISCONNECTED", "margin_verified": False}
    )
    live_ok, live_lock_reason = groww_broker.is_live_order_authorized()
    return {
        "dry_run_only": True,
        "live_order_submitted": False,
        "live_execution_authorized": live_ok,
        "live_lock_reason": live_lock_reason,
        "broker_validation": val.model_dump(),
        "risk_decision": risk_decision.model_dump(),
        "margin_check": margin_check,
    }


@app.post("/api/broker/groww/reconcile", dependencies=[Depends(_verify_api_access)])
def reconcile_groww_account():
    """Reconciles paginated Groww orders and live positions against local execution logs without placing orders."""
    if not groww_broker.is_authenticated:
        raise HTTPException(status_code=400, detail="Groww account is not connected.")
    report = groww_broker.reconcile_orders(local_orders=groww_broker._local_orders)
    history = trader_service.get_order_history()
    _invalidate_status_cache()
    return {
        "status": "RECONCILED",
        "reconciliation": report,
        "merged_orders_count": len(history),
    }


@app.post("/api/trading/mode", dependencies=[Depends(_verify_api_access)])
async def set_trading_mode(req: TradingModeRequest):
    """Explicitly switches between safe Paper Trading and verified Live Groww execution."""
    global shared_broker, _effective_broker_type

    target = req.mode.strip().lower()
    if target == "paper":
        if trader_service.is_running and _current_trading_mode() != "PAPER":
            await trader_service.stop()
        settings.research.research_mode = True
        settings.research.allow_live_execution = False
        settings.broker.broker_type = "paper"
        _effective_broker_type = "paper"
        shared_broker = paper_broker
        trader_service.update_broker(paper_broker)
        _invalidate_status_cache()
        return {"status": "OK", "trading_mode": "PAPER", "allow_live_execution": False}

    if target == "live":
        if os.getenv("APEXQUANT_HARD_RESEARCH_LOCK", "").strip().lower() in ("1", "true", "yes"):
            raise HTTPException(
                status_code=403,
                detail="Live trading mode is permanently disabled by APEXQUANT_HARD_RESEARCH_LOCK.",
            )
        if not req.confirm_live_execution:
            raise HTTPException(
                status_code=400,
                detail="Live trading requires explicit operator confirmation (confirm_live_execution=true).",
            )
        if not groww_broker.is_authenticated:
            raise HTTPException(
                status_code=400,
                detail="Groww account must be verified & connected before enabling live execution.",
            )
        if trader_service.is_running and _current_trading_mode() == "PAPER":
            await trader_service.stop()
        settings.research.research_mode = False
        settings.research.allow_live_execution = True
        settings.broker.broker_type = "groww"
        _effective_broker_type = "groww"
        shared_broker = groww_broker
        trader_service.update_broker(groww_broker)
        _invalidate_status_cache()
        return {"status": "OK", "trading_mode": "LIVE_GROWW", "allow_live_execution": True}

    raise HTTPException(status_code=400, detail="Invalid mode. Choose 'paper' or 'live'.")


@app.get("/api/portfolio/holdings")
def get_portfolio_holdings():
    """Returns real Groww Demat holdings when verified, or paper CNC holdings when in Paper mode."""
    mode = _current_trading_mode()
    active_holdings = shared_broker.get_holdings()
    groww_holdings = groww_broker.get_holdings() if groww_broker.is_authenticated else []
    return {
        "trading_mode": mode,
        "groww_connected": groww_broker.is_authenticated,
        "holdings": active_holdings,
        "groww_holdings": groww_holdings,
    }


@app.get("/api/orders")
def get_order_book():
    """Returns synced broker orders merged with risk-gate & execution audit history."""
    return {
        "trading_mode": _current_trading_mode(),
        "broker": trader_service.broker_mode,
        "groww_connected": groww_broker.is_authenticated,
        "orders": trader_service.get_order_history(),
    }


@app.get("/api/market/quotes")
def get_live_market_quotes(symbols: Optional[str] = None):
    """Fetches real NSE index & watchlist market quotes without fabricating offline prices."""
    global _cached_quotes, _cached_quotes_ts

    import yfinance as yf

    now_ts = time.time()
    req_list = [s.strip() for s in symbols.split(",") if s.strip()] if symbols else list(trader_service.watchlist[:12])
    if symbols is None and _cached_quotes and (now_ts - _cached_quotes_ts < 12.0):
        return _cached_quotes

    index_map = {"^NSEI": "NIFTY 50", "^NSEBANK": "NIFTY BANK"}
    indices_out: List[Dict[str, Any]] = []
    stocks_out: List[Dict[str, Any]] = []

    raw_tickers: List[str] = list(index_map.keys())
    norm_stocks: List[str] = []
    for sym in req_list:
        yf_sym = sym.upper() if sym.startswith("^") else format_nse_symbol(sym)
        if yf_sym not in raw_tickers:
            raw_tickers.append(yf_sym)
        if yf_sym not in index_map and yf_sym not in norm_stocks:
            norm_stocks.append(yf_sym)

    try:
        df = yf.download(
            tickers=raw_tickers,
            period="5d",
            interval="1d",
            group_by="ticker",
            threads=True,
            progress=False,
            auto_adjust=False,
        )
    except Exception as exc:
        logger.warning("Live market quote download unavailable: %s", exc)
        return {
            "timestamp_ist": IndianMarketCalendar.now_ist().strftime("%H:%M:%S IST"),
            "is_market_open": IndianMarketCalendar.is_market_open(),
            "status": "FEED_UNAVAILABLE",
            "indices": [],
            "quotes": [{"symbol": normalize_symbol(s), "nse_symbol": s, "status": "UNAVAILABLE"} for s in norm_stocks],
        }

    is_open = IndianMarketCalendar.is_market_open()

    def _extract_row(tk: str, label: str) -> Dict[str, Any]:
        try:
            sub = df[tk] if tk in df.columns or (hasattr(df.columns, "levels") and tk in df.columns.levels[0]) else df
            if sub is None or sub.empty:
                return {"symbol": normalize_symbol(tk), "nse_symbol": tk, "label": label, "status": "UNAVAILABLE"}
            closes = sub["Close"].dropna()
            if closes.empty:
                return {"symbol": normalize_symbol(tk), "nse_symbol": tk, "label": label, "status": "UNAVAILABLE"}
            last_p = round(float(closes.iloc[-1]), 2)
            prev_c = round(float(closes.iloc[-2]), 2) if len(closes) >= 2 else last_p
            chg = round(last_p - prev_c, 2)
            chg_pct = round((chg / prev_c) * 100.0, 2) if prev_c > 0 else 0.0
            high_v = sub["High"].dropna()
            low_v = sub["Low"].dropna()
            vol_v = sub["Volume"].dropna()
            return {
                "symbol": tk if tk.startswith("^") else normalize_symbol(tk),
                "nse_symbol": tk,
                "label": label,
                "last_price": last_p,
                "prev_close": prev_c,
                "change": chg,
                "change_pct": chg_pct,
                "day_high": round(float(high_v.iloc[-1]), 2) if not high_v.empty else last_p,
                "day_low": round(float(low_v.iloc[-1]), 2) if not low_v.empty else last_p,
                "volume": int(vol_v.iloc[-1]) if not vol_v.empty else 0,
                "status": "LIVE" if is_open else "LAST_CLOSE",
            }
        except Exception:
            return {"symbol": normalize_symbol(tk), "nse_symbol": tk, "label": label, "status": "UNAVAILABLE"}

    for idx_sym, idx_lbl in index_map.items():
        indices_out.append(_extract_row(idx_sym, idx_lbl))
    for st_sym in norm_stocks:
        stocks_out.append(_extract_row(st_sym, normalize_symbol(st_sym)))

    payload = {
        "timestamp_ist": IndianMarketCalendar.now_ist().strftime("%H:%M:%S IST"),
        "is_market_open": is_open,
        "status": "OK",
        "indices": indices_out,
        "quotes": stocks_out,
    }
    if symbols is None:
        _cached_quotes = payload
        _cached_quotes_ts = now_ts
    return payload


@app.get("/api/risk/config")
def get_risk_config():
    """Returns current configurable risk-engine & autonomous runner limits."""
    return {
        "trading_mode": _current_trading_mode(),
        "risk_limits": shared_risk_engine.get_limits(),
        "runner": {
            "max_loss_inr": trader_service.max_loss_inr,
            "target_profit_inr": trader_service.target_profit_inr,
            "scan_interval": trader_service.scan_interval_seconds,
            "runtime_minutes": trader_service.runtime_minutes,
            "strategy": trader_service.strategy_name,
            "watchlist": trader_service.watchlist,
        },
    }


@app.post("/api/risk/config", dependencies=[Depends(_verify_api_access)])
def update_risk_config(req: RiskConfigRequest):
    """Updates risk-engine bounds and autonomous trading limits."""
    updated_limits = shared_risk_engine.update_limits(
        max_position_size_pct=req.max_position_size_pct,
        max_risk_per_trade_pct=req.max_risk_per_trade_pct,
        max_portfolio_exposure_pct=req.max_portfolio_exposure_pct,
        max_daily_loss_pct=req.max_daily_loss_pct,
        max_drawdown_pct=req.max_drawdown_pct,
        max_open_positions=req.max_open_positions,
    )
    if req.max_loss_inr is not None and req.max_loss_inr > 0:
        trader_service.max_loss_inr = float(req.max_loss_inr)
    if req.target_profit_inr is not None and req.target_profit_inr > 0:
        trader_service.target_profit_inr = float(req.target_profit_inr)
    if req.scan_interval is not None and req.scan_interval >= 5:
        trader_service.scan_interval_seconds = int(req.scan_interval)
    if req.runtime_minutes is not None and req.runtime_minutes >= 0:
        trader_service.runtime_minutes = int(req.runtime_minutes)
    if req.strategy is not None and req.strategy.strip():
        trader_service.strategy_name = (
            "Autonomous Regime-Adaptive Intelligence"
            if req.strategy.strip().lower() == "auto"
            else req.strategy.strip()
        )
    if req.watchlist is not None:
        cleaned = [format_nse_symbol(s) for s in req.watchlist if s and s.strip()]
        if cleaned:
            trader_service.watchlist = cleaned

    trader_service._save_persistent_state()
    trader_service._log("RISK", f"Risk limits updated by operator: max_open={updated_limits['max_open_positions']}, max_dd={updated_limits['max_drawdown_pct']}%, max_daily_loss={updated_limits['max_daily_loss_pct']}%.", "INFO")
    _invalidate_status_cache()
    return {"status": "UPDATED", "risk_limits": updated_limits, "runner": get_risk_config()["runner"]}


@app.get("/api/analytics")
def get_performance_analytics():
    """Returns genuine closed-trade analytics, observed balance snapshots, cumulative P&L curve, and strategy attribution."""
    evo = trader_service.evolution_engine
    summary = evo.get_evolution_summary()
    trades = [t.model_dump() for t in evo.trades_history]
    cum = 0.0
    curve: List[Dict[str, Any]] = []
    for idx, t in enumerate(trades, start=1):
        cum = round(cum + float(t.get("pnl", 0.0)), 2)
        curve.append(
            {
                "index": idx,
                "symbol": t.get("symbol", ""),
                "timestamp": t.get("exit_time", ""),
                "trade_pnl": round(float(t.get("pnl", 0.0)), 2),
                "cumulative_pnl": cum,
            }
        )
    total_gross = round(sum(float(t.get("pnl", 0.0)) for t in trades), 2)
    charges = round(trader_service.accumulated_charges, 2)
    return {
        "trading_mode": _current_trading_mode(),
        "total_trades": summary.get("total_trades", len(trades)),
        "overall_win_rate": summary.get("overall_win_rate", 0.0 if not trades else 50.0),
        "gross_realized_pnl": total_gross,
        "accumulated_charges": charges,
        "net_realized_pnl": round(total_gross - charges, 2),
        "strategies": summary.get("strategies", {}),
        "recent_trades": summary.get("recent_trades", []),
        "equity_curve": curve,
        "balance_history": list(trader_service.balance_history),
    }


@app.get("/api/market/history")
def get_market_history(symbol: str = "^NSEI", period: str = "6mo", interval: str = "1d"):
    """Fetches genuine historical OHLCV, causal EMAs, realized volatility, and autonomous regime assignment."""
    import math
    from datetime import timedelta

    import numpy as np
    import pandas as pd

    period_days = {"1mo": 35, "3mo": 95, "6mo": 190, "1y": 370}.get(period, 190)
    clean_interval = interval if interval in ("1d", "15m") else "1d"
    if clean_interval == "15m":
        period_days = min(period_days, 10)

    sym_clean = symbol.strip().upper() or "^NSEI"
    yf_sym = sym_clean if sym_clean.startswith("^") else format_nse_symbol(sym_clean)
    end_dt = IndianMarketCalendar.now_ist()
    start_dt = end_dt - timedelta(days=period_days)

    try:
        bars = data_source.get_historical_bars(yf_sym, start_date=start_dt, end_date=end_dt, interval=clean_interval)
    except Exception as exc:
        logger.warning("Historical series unavailable for %s: %s", yf_sym, exc)
        bars = []

    if not bars or len(bars) < 5:
        return {
            "status": "FEED_UNAVAILABLE",
            "symbol": yf_sym,
            "period": period,
            "interval": clean_interval,
            "bars_count": 0,
            "timestamps": [],
            "open": [],
            "high": [],
            "low": [],
            "close": [],
            "volume": [],
            "ema_20": [],
            "ema_50": [],
            "realized_vol_20": [],
            "auto_strategy": "UNAVAILABLE",
            "rationale": "Real market feed unavailable.",
        }

    df = pd.DataFrame([b.model_dump() for b in bars]).set_index("timestamp")
    closes = df["close"].astype(float)
    ema_20 = closes.ewm(span=20, adjust=False).mean()
    ema_50 = closes.ewm(span=50, adjust=False).mean()
    log_rets = np.log(closes / closes.shift(1))
    ppy = 252.0 if clean_interval == "1d" else 252.0 * 25.0
    rvol = log_rets.rolling(20, min_periods=5).std() * math.sqrt(ppy) * 100.0

    auto_strategy = trader_service.current_strategy_label or "Autonomous Regime-Adaptive Intelligence"
    rationale = "Autonomous regime analyzer pending minimum 25 bars"
    regime_label = "INSUFFICIENT_BARS"
    if len(df) >= 25:
        try:
            _strat, auto_strategy, rationale = trader_service.select_intelligent_strategy(yf_sym, df)
            regs = trader_service.regime_engine.classify_series_chronological(df, symbol=yf_sym)
            if regs:
                rl = regs[-1]
                regime_label = str(rl.regime_label)
        except Exception as exc:
            logger.debug("History strategy analysis notice for %s: %s", yf_sym, exc)

    first_close = float(closes.iloc[0])
    last_close = float(closes.iloc[-1])
    period_ret = ((last_close / first_close) - 1.0) * 100.0 if first_close > 0 else 0.0

    fmt_str = "%Y-%m-%d" if clean_interval == "1d" else "%m-%d %H:%M"
    return {
        "status": "OK",
        "data_source_type": "OBSERVED_MARKET_DATA",
        "symbol": yf_sym,
        "period": period,
        "interval": clean_interval,
        "bars_count": len(bars),
        "latest_close": round(last_close, 2),
        "period_return_pct": round(period_ret, 2),
        "regime_label": regime_label,
        "auto_strategy": auto_strategy,
        "rationale": rationale,
        "timestamps": [ts.strftime(fmt_str) for ts in df.index],
        "open": [round(float(x), 2) for x in df["open"]],
        "high": [round(float(x), 2) for x in df["high"]],
        "low": [round(float(x), 2) for x in df["low"]],
        "close": [round(float(x), 2) for x in closes],
        "volume": [int(x) for x in df["volume"]],
        "ema_20": [round(float(x), 2) for x in ema_20],
        "ema_50": [round(float(x), 2) for x in ema_50],
        "realized_vol_20": [round(float(x), 2) if pd.notna(x) else None for x in rvol],
    }


@app.get("/api/strategy/autonomous")
def get_autonomous_strategy_matrix(refresh: bool = False):
    """Returns non-manual regime detection, per-symbol autonomous strategy picks, and dynamic evolution weights."""
    return trader_service.evaluate_autonomous_regime_allocations(force_refresh=refresh)


@app.post("/api/kill-switch", dependencies=[Depends(_verify_api_access)])
def manage_kill_switch(req: KillSwitchRequest):
    """Engages or resets the emergency circuit breaker."""
    if req.action == "trigger":
        shared_kill_switch.trigger(req.reason or "Web emergency trigger")
        _invalidate_status_cache()
        return {"status": "success", "active": True, "reason": shared_kill_switch.reason}
    elif req.action == "reset":
        token = (req.token or "").strip()
        if shared_kill_switch.reset(token):
            _invalidate_status_cache()
            return {"status": "success", "active": False, "message": "Kill switch successfully reset"}
        else:
            raise HTTPException(
                status_code=400,
                detail="Missing or invalid reset token. Explicit confirmation token is required.",
            )
    raise HTTPException(status_code=400, detail="Unknown action. Use 'trigger' or 'reset'")


LUCIDE_JS_PATH = os.path.join(os.path.dirname(__file__), "lucide.min.js")


@app.get("/static/lucide.min.js")
def get_lucide_js():
    """Serves bundled local Lucide icons script for zero external CDN dependency."""
    if os.path.exists(LUCIDE_JS_PATH):
        return FileResponse(LUCIDE_JS_PATH, media_type="application/javascript")
    raise HTTPException(status_code=404, detail="File not found")


@app.get("/research", response_class=HTMLResponse)
def research_workstation_html():
    """Minimal quantitative research, intelligence, model lab, and observability interface."""
    return RESEARCH_WORKSTATION_HTML


_TRADING_DASHBOARD_PATH = settings.project_root / "frontend" / "trading_dashboard.html"
_AGENT_CONSOLE_PATH = settings.project_root / "frontend" / "agent_console.html"
_AEE_CONSOLE_PATH = settings.project_root / "frontend" / "aee_console.html"


@app.get("/", response_class=HTMLResponse)
@app.get("/terminal", response_class=HTMLResponse)
def trading_dashboard_html():
    """Professional institutional trading dashboard with Groww API sync and risk console."""
    if _TRADING_DASHBOARD_PATH.exists():
        return _TRADING_DASHBOARD_PATH.read_text(encoding="utf-8")
    return RESEARCH_WORKSTATION_HTML


@app.get("/agent", response_class=HTMLResponse)
def agent_console_html():
    """Autonomous AI Research & Execution-Intelligence Command Centre."""
    if _AGENT_CONSOLE_PATH.exists():
        return _AGENT_CONSOLE_PATH.read_text(encoding="utf-8")
    return RESEARCH_WORKSTATION_HTML


@app.get("/aee", response_class=HTMLResponse)
def aee_console_html():
    """Real Autonomous Software Engineering System (AEE) Operational Console."""
    if _AEE_CONSOLE_PATH.exists():
        return _AEE_CONSOLE_PATH.read_text(encoding="utf-8")
    return RESEARCH_WORKSTATION_HTML
