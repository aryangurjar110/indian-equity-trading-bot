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
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel

from ..config import settings
from ..core.logging_utils import configure_structured_logging
from ..market_data.calendar import IndianMarketCalendar
from ..market_data.yfinance_source import YFinanceSource
from ..core.models import OrderSide, ProductType
from ..execution import create_broker, BaseBroker, GrowwBroker
from ..execution.cost_calculator import IndianCostCalculator
from ..risk.kill_switch import KillSwitch
from ..risk.engine import RiskEngine
from ..ai_engine.gemini_analyst import GeminiMarketAnalyst
from .trader_service import AutonomousTraderService
from .research_api import research_router
from .research_ui import RESEARCH_WORKSTATION_HTML

configure_structured_logging(json_format=True)
logger = logging.getLogger("indian_equity_agent.web")

# Persistent shared system singletons (defaults to safe paper mode in research)
shared_kill_switch = KillSwitch()
_effective_broker_type = (
    "paper"
    if (settings.research.research_mode and not settings.research.allow_live_execution)
    else settings.broker.broker_type
)
shared_broker = create_broker(broker_type=_effective_broker_type, kill_switch=shared_kill_switch)
shared_risk_engine = RiskEngine(kill_switch=shared_kill_switch)
shared_ai_analyst = GeminiMarketAnalyst()
cost_calculator = IndianCostCalculator()
data_source = YFinanceSource()

# Autonomous Background Runner (never auto-executes real trades in research mode)
trader_service = AutonomousTraderService(
    broker=shared_broker,
    kill_switch=shared_kill_switch,
    risk_engine=shared_risk_engine,
    ai_analyst=shared_ai_analyst,
)


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    logger.info(
        f"Initializing ApexQuant Research & Trading Workstation (research_mode={settings.research.research_mode}, broker={_effective_broker_type})..."
    )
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
    logger.info("Server shutting down, saving persistent state...")
    trader_service._save_persistent_state()


app = FastAPI(title="ApexQuant Quantitative Research & Simulation Workstation", version="3.0.0", lifespan=lifespan)
app.include_router(research_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.security.allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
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
    strategy: Optional[str] = "trend_following"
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
    max_loss_inr: Optional[float] = None
    target_profit_inr: Optional[float] = None


def _verify_api_access(authorization: Optional[str] = Header(default=None)) -> None:
    """Enforces Bearer token authentication on state-mutating endpoints when configured."""
    expected = settings.security.api_auth_token
    if not expected:
        return
    if not authorization or authorization != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="Unauthorized: invalid or missing API token.")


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
                    except Exception:
                        pass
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

        tot_val = max(0.0, round(portfolio.cash + total_unrealized_pnl + (wallet_info.get("used_margin", 0.0) if isinstance(wallet_info, dict) else 0.0), 2))

        res = {
            "timestamp_ist": now_ist.strftime("%Y-%m-%d %H:%M:%S IST"),
            "is_market_open": IndianMarketCalendar.is_market_open(now_ist),
            "is_entry_allowed": IndianMarketCalendar.is_entry_allowed(now_ist),
            "is_squareoff_time": IndianMarketCalendar.is_squareoff_time(now_ist),
            "kill_switch_active": shared_kill_switch.is_active,
            "kill_switch_reason": shared_kill_switch.reason,
            "broker_type": _effective_broker_type.upper(),
            "research_mode": settings.research.research_mode,
            "ai_enabled": settings.ai.enable_ai_analysis and bool(settings.ai.api_key),
            "trader": trader_status,
            "wallet": wallet_info,
            "portfolio": {
                "cash": round(portfolio.cash, 2),
                "total_portfolio_value": tot_val,
                "total_equity": tot_val,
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
    steps = {}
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
    """Starts continuous background autonomous trading loop."""
    # If the kill switch was active from a previous network glitch, clear it cleanly on explicit start
    if shared_kill_switch.is_active:
        shared_kill_switch.reset("AUTHORIZE_RESET_CONFIRMED")

    res = await trader_service.start(
        watchlist=req.watchlist,
        strategy=req.strategy,
        scan_interval=req.scan_interval,
        max_loss_inr=req.max_loss_inr,
        target_profit_inr=req.target_profit_inr,
        runtime_minutes=req.runtime_minutes,
        use_mock=bool(req.use_mock),
    )
    return res


@app.post("/api/trader/stop", dependencies=[Depends(_verify_api_access)])
async def stop_trader():
    """Stops continuous background autonomous trading loop."""
    res = await trader_service.stop()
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


@app.post("/api/logs/clear")
async def clear_logs():
    """Clears the in-memory activity log buffer."""
    if hasattr(trader_service, 'event_logs'):
        trader_service.event_logs.clear()
    return {"status": "ok", "message": "Logs cleared"}


@app.post("/api/positions/close", dependencies=[Depends(_verify_api_access)])
def close_single_position(req: PositionCloseRequest):
    """Manually squares off an individual open position."""
    return trader_service.manual_close_position(req.symbol)


@app.post("/api/positions/close-all", dependencies=[Depends(_verify_api_access)])
def close_all_positions():
    """Emergency close of all open positions at market price."""
    return trader_service.close_all_positions()


@app.get("/api/settings")
def get_settings():
    """Returns redacted credential status and current active research/risk limits."""
    return {
        "broker_type": settings.broker.broker_type,
        "research_mode": settings.research.research_mode,
        "allow_live_execution": settings.research.allow_live_execution,
        "gemini_api_key_set": bool(settings.ai.api_key),
        "gemini_api_key_preview": "Configured" if settings.ai.api_key else "",
        "groww_api_key_set": bool(settings.broker.groww_api_key),
        "groww_api_key_preview": "Configured" if settings.broker.groww_api_key else "",
        "groww_access_token_set": bool(settings.broker.groww_access_token),
        "groww_access_token_preview": "Configured" if settings.broker.groww_access_token else "",
        "max_loss_inr": trader_service.max_loss_inr,
        "target_profit_inr": trader_service.target_profit_inr,
        "runtime_minutes": trader_service.runtime_minutes,
        "watchlist": trader_service.watchlist,
        "scan_interval": trader_service.scan_interval_seconds,
        "strategy": trader_service.strategy_name,
    }


@app.post("/api/settings/save", dependencies=[Depends(_verify_api_access)])
def save_settings(req: SettingsUpdateRequest):
    """Saves API credentials & risk limits directly from browser without bypassing research safeguards."""
    global shared_broker, shared_ai_analyst

    updates_to_env: Dict[str, str] = {}

    if req.gemini_api_key and req.gemini_api_key.strip():
        key = req.gemini_api_key.strip()
        settings.ai.api_key = key
        os.environ["GEMINI_API_KEY"] = key
        os.environ["GOOGLE_API_KEY"] = key
        updates_to_env["GEMINI_API_KEY"] = key
        updates_to_env["GOOGLE_API_KEY"] = key
        shared_ai_analyst = GeminiMarketAnalyst(api_key=key)
        trader_service.ai_analyst = shared_ai_analyst

    if req.groww_api_key and req.groww_api_key.strip():
        k = req.groww_api_key.strip()
        settings.broker.groww_api_key = k
        os.environ["GROWW_API_KEY"] = k
        updates_to_env["GROWW_API_KEY"] = k

    if req.groww_api_secret and req.groww_api_secret.strip():
        s = req.groww_api_secret.strip()
        settings.broker.groww_api_secret = s
        os.environ["GROWW_API_SECRET"] = s
        updates_to_env["GROWW_API_SECRET"] = s

    if req.groww_access_token and req.groww_access_token.strip():
        t = req.groww_access_token.strip()
        settings.broker.groww_access_token = t
        os.environ["GROWW_ACCESS_TOKEN"] = t
        updates_to_env["GROWW_ACCESS_TOKEN"] = t

    if req.max_loss_inr is not None and req.max_loss_inr > 0:
        trader_service.max_loss_inr = req.max_loss_inr

    if req.target_profit_inr is not None and req.target_profit_inr > 0:
        trader_service.target_profit_inr = req.target_profit_inr

    if updates_to_env:
        update_env_file(updates_to_env)

    # Re-initialize broker respecting research safeguard (never force real broker while in research mode)
    target_broker = (
        "paper"
        if (settings.research.research_mode and not settings.research.allow_live_execution)
        else settings.broker.broker_type
    )
    shared_broker = create_broker(
        broker_type=target_broker,
        kill_switch=shared_kill_switch,
    )
    trader_service.update_broker(shared_broker)

    if shared_kill_switch.is_active:
        shared_kill_switch.reset("AUTHORIZE_RESET_CONFIRMED")
        trader_service._log("SYSTEM", "Emergency Kill Switch reset after configuration update.", "INFO")
    trader_service._symbol_cooldown.clear()

    return {
        "status": "SUCCESS",
        "message": f"Settings updated safely (active broker: {target_broker.upper()}, research_mode={settings.research.research_mode}).",
    }


@app.post("/api/kill-switch", dependencies=[Depends(_verify_api_access)])
def manage_kill_switch(req: KillSwitchRequest):
    """Engages or resets the emergency circuit breaker."""
    if req.action == "trigger":
        shared_kill_switch.trigger(req.reason or "Web emergency trigger")
        return {"status": "success", "active": True, "reason": shared_kill_switch.reason}
    elif req.action == "reset":
        token = req.token or "AUTHORIZE_RESET_CONFIRMED"
        if shared_kill_switch.reset(token):
            return {"status": "success", "active": False, "message": "Kill switch successfully reset"}
        else:
            raise HTTPException(status_code=400, detail="Invalid reset token.")
    raise HTTPException(status_code=400, detail="Unknown action. Use 'trigger' or 'reset'")


LUCIDE_JS_PATH = os.path.join(os.path.dirname(__file__), "lucide.min.js")


@app.get("/static/lucide.min.js")
def get_lucide_js():
    """Serves bundled local Lucide icons script for zero external CDN dependency."""
    if os.path.exists(LUCIDE_JS_PATH):
        return FileResponse(LUCIDE_JS_PATH, media_type="application/javascript")
    raise HTTPException(status_code=404, detail="File not found")


@app.get("/", response_class=HTMLResponse)
@app.get("/research", response_class=HTMLResponse)
def research_workstation_html():
    """Minimal quantitative research, intelligence, model lab, and observability interface."""
    return RESEARCH_WORKSTATION_HTML


# Legacy Paper/Execution Simulation Terminal preserved at /terminal
@app.get("/terminal", response_class=HTMLResponse)
def index_html():
    return """<!DOCTYPE html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>GROWW TERMINAL</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet">
  <script src="https://cdn.tailwindcss.com"></script>
  <script src="/static/lucide.min.js"></script>
  <script>
    if (typeof lucide === 'undefined') {
      document.write('<script src="https://cdn.jsdelivr.net/npm/lucide@latest/dist/umd/lucide.min.js"><\\/script>');
    }
  </script>
  <script>
    tailwind.config = {
      darkMode: 'class',
      theme: {
        extend: {
          fontFamily: {
            sans: ['Inter', '-apple-system', 'BlinkMacSystemFont', 'sans-serif'],
            mono: ['JetBrains Mono', 'ui-monospace', 'SF Mono', 'monospace'],
          },
          colors: {
            term: {
              black: '#000000',
              card: '#0A0A0A',
              surface: '#111111',
              border: '#1A1A1A',
              borderLight: '#252525',
              textPrimary: '#F1F5F9',
              textMuted: '#64748B',
              textDim: '#475569',
              emerald: '#10B981',
              emeraldBg: '#064E3B',
              crimson: '#EF4444',
              crimsonBg: '#7F1D1D',
              amber: '#F59E0B',
              blue: '#3B82F6',
              purple: '#A855F7',
            }
          }
        }
      }
    }
  </script>
  <style>
    body {
      background-color: #000000;
      color: #F1F5F9;
      font-family: 'Inter', -apple-system, sans-serif;
      -webkit-font-smoothing: antialiased;
    }
    .mono { font-family: 'JetBrains Mono', monospace; }
    .terminal-card {
      background-color: #0A0A0A;
      border: 1px solid #1A1A1A;
    }
    .terminal-card-hover:hover {
      border-color: #252525;
    }
    .custom-scroll::-webkit-scrollbar { width: 5px; height: 5px; }
    .custom-scroll::-webkit-scrollbar-track { background: #000000; }
    .custom-scroll::-webkit-scrollbar-thumb { background: #252525; border-radius: 3px; }
    .custom-scroll::-webkit-scrollbar-thumb:hover { background: #333333; }
  </style>
</head>
<body class="min-h-screen flex flex-col selection:bg-emerald-500/20 selection:text-emerald-300">

  <!-- TOP FINANCIAL APP BAR -->
  <header class="border-b border-term-border bg-[#050505] sticky top-0 z-40 px-4 lg:px-6 py-2.5">
    <div class="max-w-7xl mx-auto flex flex-wrap items-center justify-between gap-3">
      
      <!-- Brand & Indian Market Clock -->
      <div class="flex items-center space-x-3.5">
        <div class="h-8 w-8 rounded-lg bg-term-surface border border-term-border flex items-center justify-center text-term-emerald shadow-inner">
          <i data-lucide="activity" class="h-4 w-4"></i>
        </div>
        <div>
          <div class="flex items-center gap-2">
            <span class="text-xs font-bold tracking-wider uppercase text-white font-mono">GROWW TERMINAL</span>
            <span id="market-badge" class="px-1.5 py-0.2 rounded text-[10px] font-mono font-semibold bg-gray-800 text-gray-400 border border-gray-700">NSE SYNC</span>
          </div>
          <div class="flex items-center gap-2 text-[11px] font-mono text-term-textMuted mt-0.5">
            <span id="market-clock">IST: --:--:--</span>
            <span>&bull;</span>
            <span id="window-badge" class="text-term-textMuted">Checking trading window...</span>
          </div>
        </div>
      </div>

      <!-- Live Groww Wallet & Actions -->
      <div class="flex items-center space-x-2.5">
        
        <!-- Live Real Wallet Pill -->
        <div class="flex items-center space-x-2.5 px-3 py-1.5 rounded-lg bg-term-surface border border-term-border text-xs font-mono">
          <div class="relative flex items-center">
            <span id="wallet-dot" class="h-2 w-2 rounded-full bg-term-emerald"></span>
            <span class="absolute h-2 w-2 rounded-full bg-term-emerald animate-ping opacity-75"></span>
          </div>
          <span class="text-term-textMuted text-[11px]">GROWW CASH:</span>
          <span id="wallet-cash-top" class="font-bold text-white text-xs">₹0.00</span>
          <span id="wallet-ucc-top" class="text-[10px] px-1.5 py-0.5 rounded bg-term-border text-gray-300">LIVE</span>
        </div>

        <!-- Emergency Kill Switch Button -->
        <button onclick="toggleKillSwitch()" id="ks-btn" class="px-3 py-1.5 text-xs font-semibold rounded-lg bg-red-950 hover:bg-red-900 text-red-300 border border-red-800/80 transition flex items-center gap-1.5 font-mono">
          <i data-lucide="shield-alert" class="h-3.5 w-3.5 text-red-400"></i>
          <span>EMERGENCY HALT</span>
        </button>

        <!-- Strategy Evolution Modal Button -->
        <button onclick="openEvolutionModal()" class="px-2.5 py-1.5 rounded-lg bg-term-surface hover:bg-term-border border border-term-border text-emerald-400 hover:text-emerald-300 transition flex items-center gap-1.5 text-xs font-mono cursor-pointer shadow-sm" title="Adaptive Strategy Evolution & Learning">
          <i data-lucide="cpu" class="h-3.5 w-3.5 text-emerald-400"></i>
          <span>AI Evolution</span>
        </button>

        <!-- Settings Button -->
        <button onclick="openSettingsModal()" class="px-2.5 py-1.5 rounded-lg bg-term-surface hover:bg-term-border border border-term-border text-gray-200 hover:text-white transition flex items-center gap-1.5 text-xs font-mono cursor-pointer shadow-sm" title="API Keys & Broker Settings">
          <i data-lucide="sliders" class="h-3.5 w-3.5 text-term-emerald"></i>
          <span>API Settings</span>
        </button>
      </div>

    </div>
  </header>

  <!-- Live Groww Session / Broker Status Banner -->
  <div id="wallet-alert-banner" class="hidden max-w-7xl mx-auto px-4 lg:px-6 pt-3">
    <div id="wallet-alert-box" class="rounded-xl p-3.5 text-xs font-mono border flex flex-wrap items-center justify-between gap-3 shadow-lg">
      <div class="flex items-center gap-2.5">
        <i data-lucide="shield-alert" class="h-4 w-4 shrink-0 text-amber-400"></i>
        <span id="wallet-alert-msg" class="leading-relaxed"></span>
      </div>
      <button onclick="openSettingsModal()" class="px-3.5 py-1.5 rounded-lg bg-amber-500/20 hover:bg-amber-500/30 text-amber-300 border border-amber-500/50 font-semibold shrink-0 transition flex items-center gap-1.5">
        <i data-lucide="key" class="h-3.5 w-3.5"></i> Enter Today's Access Token
      </button>
    </div>
  </div>

  <!-- MAIN TERMINAL CONTENT -->
  <main class="flex-1 p-4 lg:p-6 max-w-7xl mx-auto w-full space-y-4">

    <!-- 1. MISSION CONTROL DECK -->
    <div class="terminal-card rounded-xl p-4 lg:p-5 space-y-4">
      
      <!-- Top Row: Big Start/Stop & Execution Telemetry -->
      <div class="flex flex-col lg:flex-row items-start lg:items-center justify-between gap-4">
        
        <!-- Left: Action Button & Status Block -->
        <div class="flex items-center space-x-4">
          <button id="btn-toggle-trader" onclick="toggleTraderLoop()" class="h-12 px-6 rounded-lg font-bold text-sm transition flex items-center gap-2.5 font-mono bg-emerald-600 hover:bg-emerald-500 text-white shadow-sm">
            <i data-lucide="play" class="h-4 w-4 fill-white"></i>
            <span>START TRADING</span>
          </button>

          <div>
            <div class="flex items-center gap-2">
              <span id="trader-status-badge" class="px-2 py-0.5 rounded text-[11px] font-mono font-semibold bg-term-surface text-term-textMuted border border-term-border flex items-center gap-1.5">
                <span id="trader-status-dot" class="h-1.5 w-1.5 rounded-full bg-gray-500"></span>
                <span id="trader-status-text">STOPPED</span>
              </span>
              <span id="trader-uptime" class="text-xs text-term-textMuted font-mono">Uptime: 00:00:00</span>
              <span class="text-term-border">&bull;</span>
              <span id="trader-remaining" class="text-xs text-term-textMuted font-mono">Run Time: Unlimited</span>
            </div>
            <p id="trader-scan-desc" class="text-[12px] text-term-textMuted mt-1">Trading loop standing by. Click START to begin.</p>
          </div>
        </div>

        <!-- Right: Guardrail Inputs (Max Loss, Profit Goal, Run Duration) -->
        <div class="grid grid-cols-3 gap-2.5 w-full lg:w-auto text-xs">
          <!-- Max Loss Guardrail -->
          <div class="bg-[#050505] p-2.5 rounded-lg border border-term-border">
            <span class="text-[10px] uppercase font-mono tracking-wider text-term-textMuted block">Max Loss (₹)</span>
            <input type="number" id="ctrl-max-loss" value="5000" step="500" class="w-24 mt-1 bg-transparent border-b border-term-border font-mono text-xs font-bold text-red-400 focus:outline-none focus:border-red-500">
            <span class="text-[9px] text-term-textDim block mt-0.5">Circuit breaker</span>
          </div>

          <!-- Profit Target Guardrail -->
          <div class="bg-[#050505] p-2.5 rounded-lg border border-term-border">
            <span class="text-[10px] uppercase font-mono tracking-wider text-term-textMuted block">Profit Goal (₹)</span>
            <input type="number" id="ctrl-target-profit" value="10000" step="1000" class="w-24 mt-1 bg-transparent border-b border-term-border font-mono text-xs font-bold text-emerald-400 focus:outline-none focus:border-emerald-500">
            <span class="text-[9px] text-term-textDim block mt-0.5">Locks daily gains</span>
          </div>

          <!-- Session Run Time Duration -->
          <div class="bg-[#050505] p-2.5 rounded-lg border border-term-border">
            <span class="text-[10px] uppercase font-mono tracking-wider text-term-textMuted block">Session Limit</span>
            <select id="ctrl-runtime" class="w-full mt-1 bg-transparent border-b border-term-border font-mono text-xs text-white focus:outline-none cursor-pointer">
              <option value="0" class="bg-term-card">Session (Full)</option>
              <option value="30" class="bg-term-card">30 Mins</option>
              <option value="60" class="bg-term-card">1 Hour</option>
              <option value="120" class="bg-term-card">2 Hours</option>
              <option value="240" class="bg-term-card">4 Hours</option>
            </select>
            <span class="text-[9px] text-term-textDim block mt-0.5">Auto-stop timer</span>
          </div>
        </div>

      </div>

    </div>

    <!-- 2. SIX HIGH-DENSITY KPI CARDS INCLUDING DEDICATED POST-TAX NET P&L AND PROFIT TO ACHIEVE -->
    <div class="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3">
      
      <!-- Card 1: Groww Cash -->
      <div class="terminal-card terminal-card-hover rounded-xl p-3.5 space-y-1">
        <div class="flex items-center justify-between">
          <span class="text-[11px] font-mono uppercase text-term-textMuted tracking-wider">Groww Clear Cash</span>
          <i data-lucide="wallet" class="h-3.5 w-3.5 text-term-textMuted"></i>
        </div>
        <div id="stat-cash" class="text-base lg:text-lg font-bold font-mono text-white">₹0.00</div>
        <div class="text-[10px] font-mono text-term-textDim flex items-center justify-between">
          <span>Unencumbered</span>
          <span id="stat-used-margin" class="text-term-textMuted">Used: ₹0.00</span>
        </div>
      </div>

      <!-- Card 2: Total Equity -->
      <div class="terminal-card terminal-card-hover rounded-xl p-3.5 space-y-1">
        <div class="flex items-center justify-between">
          <span class="text-[11px] font-mono uppercase text-term-textMuted tracking-wider">Total Equity</span>
          <i data-lucide="pie-chart" class="h-3.5 w-3.5 text-term-textMuted"></i>
        </div>
        <div id="stat-equity" class="text-base lg:text-lg font-bold font-mono text-white">₹0.00</div>
        <div class="text-[10px] font-mono text-term-textDim flex items-center justify-between">
          <span>Cash + Value</span>
          <span id="stat-exposure" class="text-blue-400">Exp: 0.0%</span>
        </div>
      </div>

      <!-- Card 3: Today's Gross P&L -->
      <div class="terminal-card terminal-card-hover rounded-xl p-3.5 space-y-1">
        <div class="flex items-center justify-between">
          <span class="text-[11px] font-mono uppercase text-term-textMuted tracking-wider">Gross Day P&L</span>
          <i data-lucide="activity" class="h-3.5 w-3.5 text-term-textMuted"></i>
        </div>
        <div id="stat-pnl" class="text-base lg:text-lg font-bold font-mono text-gray-300">₹0.00</div>
        <div class="text-[10px] font-mono text-term-textDim flex items-center justify-between">
          <span id="stat-realized-pnl">Realized: ₹0.00</span>
          <span id="stat-unrealized-pnl">MTM: ₹0.00</span>
        </div>
      </div>

      <!-- Card 4: Dedicated Box for TOTAL P&L AFTER BROKERAGE & TAX -->
      <div class="terminal-card terminal-card-hover rounded-xl p-3.5 space-y-1 border-emerald-900/60 bg-[#050505] relative overflow-hidden">
        <div class="flex items-center justify-between">
          <span class="text-[11px] font-mono uppercase text-emerald-400 tracking-wider font-semibold">Net P&L (Post-Tax)</span>
          <span class="px-1.5 py-0.5 rounded text-[9px] font-mono font-bold bg-emerald-950 text-emerald-400 border border-emerald-800">AFTER TAX & BROK</span>
        </div>
        <div id="stat-net-pnl" class="text-base lg:text-lg font-bold font-mono text-emerald-400">₹0.00</div>
        <div class="text-[10px] font-mono text-term-textDim flex items-center justify-between">
          <span id="stat-total-charges" class="text-red-400/90 font-mono">Charges: -₹0.00</span>
          <span id="stat-charges-breakdown" class="text-term-textMuted font-mono">STT/GST/Brk</span>
        </div>
      </div>

      <!-- Card 5: Dedicated Box for PROFIT TO ACHIEVE -->
      <div class="terminal-card terminal-card-hover rounded-xl p-3.5 space-y-1 border-blue-900/40 bg-[#050505] relative overflow-hidden">
        <div class="flex items-center justify-between">
          <span class="text-[11px] font-mono uppercase text-blue-400 tracking-wider font-semibold">Profit to Achieve</span>
          <span id="badge-profit-target" class="px-1.5 py-0.5 rounded text-[9px] font-mono font-bold bg-blue-950 text-blue-400 border border-blue-800">TARGET GOAL</span>
        </div>
        <div id="stat-profit-to-achieve" class="text-base lg:text-lg font-bold font-mono text-white">₹10,000.00</div>
        <div class="text-[10px] font-mono text-term-textDim flex items-center justify-between">
          <span id="stat-target-goal-label" class="text-term-textMuted">Goal: ₹10,000</span>
          <span id="stat-target-progress-label" class="text-emerald-400 font-semibold">0.0% Reached</span>
        </div>
        <div class="w-full bg-[#111111] h-1.5 rounded-full overflow-hidden mt-1">
          <div id="stat-target-progress-bar" class="bg-blue-500 h-full rounded-full transition-all duration-500" style="width: 0%"></div>
        </div>
      </div>

      <!-- Card 6: Positions & Risk Guard -->
      <div class="terminal-card terminal-card-hover rounded-xl p-3.5 space-y-1">
        <div class="flex items-center justify-between">
          <span class="text-[11px] font-mono uppercase text-term-textMuted tracking-wider">Active Positions</span>
          <i data-lucide="shield-check" class="h-3.5 w-3.5 text-term-textMuted"></i>
        </div>
        <div class="flex items-baseline gap-2">
          <span id="stat-pos-count" class="text-base lg:text-lg font-bold font-mono text-blue-400">0</span>
          <span class="text-xs font-mono text-term-textMuted">/ 5 max slots</span>
        </div>
        <div class="text-[10px] font-mono text-term-textDim flex items-center justify-between">
          <span id="stat-drawdown">Drawdown: 0.0%</span>
          <span class="text-term-textMuted">Max 6.0% DD</span>
        </div>
      </div>

    </div>

    <!-- 3. MAIN TERMINAL WORKSPACE SPLIT (7 / 5) -->
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-4">

      <!-- LEFT: ACTIVITY & ORDER EXECUTION STREAM (7 cols) -->
      <div class="lg:col-span-7 terminal-card rounded-xl flex flex-col h-[520px]">
        
        <!-- Header with Filter Tabs -->
        <div class="p-3 border-b border-term-border bg-[#050505] rounded-t-xl flex flex-wrap items-center justify-between gap-2">
          <div class="flex items-center space-x-2">
            <span class="h-2 w-2 rounded-full bg-term-emerald animate-pulse"></span>
            <span class="text-xs font-bold font-mono uppercase text-white tracking-wider">Activity Feed</span>
          </div>

          <!-- Log Categories Filter -->
          <div class="flex items-center space-x-1 text-[10px] font-mono">
            <button onclick="setLogFilter('ALL')" id="filter-btn-ALL" class="px-2 py-0.5 rounded bg-term-border text-white">ALL</button>
            <button onclick="setLogFilter('TRADE')" id="filter-btn-TRADE" class="px-2 py-0.5 rounded text-term-textMuted hover:text-white">TRADES</button>
            <button onclick="setLogFilter('GROWW')" id="filter-btn-GROWW" class="px-2 py-0.5 rounded text-term-textMuted hover:text-white">GROWW</button>
            <button onclick="setLogFilter('EXIT')" id="filter-btn-EXIT" class="px-2 py-0.5 rounded text-term-textMuted hover:text-white">EXITS</button>
            <span class="text-term-border">|</span>
            <button onclick="clearTerminalLogs()" class="px-2 py-0.5 rounded text-term-textMuted hover:text-red-400">Clear</button>
          </div>
        </div>

        <!-- Scrollable Feed -->
        <div id="terminal-feed" class="flex-1 p-3 overflow-y-auto custom-scroll font-mono text-[11px] space-y-1.5 bg-[#000000]">
          <div class="text-term-textMuted">Trading activity feed initialized. Active stock signals, leverage, quantity, SL/target, and Groww executions will stream here.</div>
        </div>

        <!-- Footer status bar -->
        <div class="px-3 py-1.5 border-t border-term-border bg-[#050505] text-[10px] font-mono text-term-textMuted flex items-center justify-between">
          <span id="log-count-label">0 events recorded</span>
          <span class="flex items-center gap-1.5">
            <input type="checkbox" id="autoscroll-chk" checked class="cursor-pointer">
            <label for="autoscroll-chk" class="cursor-pointer">Auto-scroll</label>
          </span>
        </div>
      </div>

      <!-- RIGHT: ACTIVE POSITIONS TABLE (5 cols) -->
      <div class="lg:col-span-5 terminal-card rounded-xl flex flex-col h-[520px]">
        
        <!-- Header & Emergency Square-Off -->
        <div class="p-3 border-b border-term-border bg-[#050505] rounded-t-xl flex items-center justify-between">
          <div class="flex items-center space-x-2">
            <span class="text-xs font-bold font-mono uppercase text-white tracking-wider">Open Positions (<span id="pos-header-count">0</span>)</span>
          </div>
          <button onclick="emergencyCloseAll()" class="px-2.5 py-1 rounded text-[11px] font-mono font-semibold bg-red-950 hover:bg-red-900 text-red-300 border border-red-800 transition flex items-center gap-1">
            <i data-lucide="x-circle" class="h-3 w-3"></i> Square Off All
          </button>
        </div>

        <!-- Positions Table -->
        <div class="flex-1 p-3 overflow-y-auto custom-scroll">
          <div id="positions-container" class="space-y-2">
            <div class="text-center py-28 text-term-textMuted font-mono text-xs">
              <i data-lucide="layers" class="h-8 w-8 mx-auto mb-2 text-term-border"></i>
              No active open positions.
            </div>
          </div>
        </div>

        <!-- Positions Summary Footer -->
        <div class="px-3 py-2 border-t border-term-border bg-[#050505] text-[11px] font-mono flex items-center justify-between text-term-textMuted">
          <span>Auto MIS Square-off: <strong class="text-white">15:15 IST</strong></span>
          <span id="pos-total-val">Total Value: ₹0.00</span>
        </div>
      </div>

    </div>

  </main>

  <!-- 4. INSTITUTIONAL CREDENTIALS & SETTINGS MODAL -->
  <div id="settings-modal" class="fixed inset-0 bg-black/80 backdrop-blur-sm z-50 hidden flex items-center justify-center p-4">
    <div class="terminal-card max-w-md w-full rounded-xl p-5 space-y-4 shadow-2xl">
      
      <div class="flex items-center justify-between border-b border-term-border pb-3">
        <div class="flex items-center space-x-2">
          <i data-lucide="key" class="h-4 w-4 text-term-emerald"></i>
          <h3 class="text-sm font-bold font-mono text-white uppercase tracking-wider">API Authentication</h3>
        </div>
        <button onclick="closeSettingsModal()" class="text-term-textMuted hover:text-white">
          <i data-lucide="x" class="h-4 w-4"></i>
        </button>
      </div>

      <div class="space-y-3 text-xs font-mono">
        <div>
          <label class="text-term-textMuted block mb-1">Groww API Key</label>
          <input type="text" id="modal-groww-key" placeholder="Enter Groww API Key" class="w-full bg-[#000000] border border-term-border rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:border-term-emerald">
        </div>

        <div>
          <label class="text-term-textMuted block mb-1">Groww API Secret</label>
          <input type="password" id="modal-groww-secret" placeholder="Enter Groww API Secret" class="w-full bg-[#000000] border border-term-border rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:border-term-emerald">
        </div>

        <div>
          <label class="text-white font-semibold block mb-1">Groww Daily Access Token (Direct Connect)</label>
          <input type="text" id="modal-groww-token" placeholder="Paste today's Access Token from Groww Web/App" class="w-full bg-[#000000] border border-amber-500/60 rounded-lg px-3 py-2 text-xs text-amber-200 focus:outline-none focus:border-amber-400 font-mono">
          <span class="text-[10px] text-amber-400/90 mt-1 block">Open Groww Web, go to Settings, Trading APIs, generate Access Token, paste here.</span>
        </div>

        <div class="pt-2 border-t border-term-border">
          <label class="text-term-textMuted block mb-1">Gemini API Key</label>
          <input type="password" id="modal-gemini-key" placeholder="Enter Gemini API Key" class="w-full bg-[#000000] border border-term-border rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:border-term-emerald">
        </div>
      </div>

      <div class="flex items-center justify-end space-x-2 pt-3 border-t border-term-border">
        <button onclick="closeSettingsModal()" class="px-3 py-1.5 rounded-lg bg-term-surface hover:bg-term-border text-term-textMuted hover:text-white text-xs font-mono">
          Cancel
        </button>
        <button onclick="saveSettingsModal()" id="btn-save-settings" class="px-4 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-semibold text-xs font-mono transition flex items-center gap-1.5">
          <i data-lucide="check" class="h-3.5 w-3.5"></i> Save & Connect
        </button>
      </div>

    </div>
  </div>

  <!-- 5. AI STRATEGY EVOLUTION & LEARNING MODAL -->
  <div id="evolution-modal" class="fixed inset-0 bg-black/80 backdrop-blur-sm z-50 hidden flex items-center justify-center p-4">
    <div class="terminal-card max-w-2xl w-full rounded-xl p-5 space-y-4 shadow-2xl max-h-[90vh] flex flex-col">
      <div class="flex items-center justify-between border-b border-term-border pb-3">
        <div class="flex items-center space-x-2">
          <i data-lucide="cpu" class="h-4 w-4 text-emerald-400"></i>
          <h3 class="text-sm font-bold font-mono text-white uppercase tracking-wider">Adaptive Strategy Evolution Engine</h3>
        </div>
        <button onclick="closeEvolutionModal()" class="text-term-textMuted hover:text-white">
          <i data-lucide="x" class="h-4 w-4"></i>
        </button>
      </div>

      <div class="grid grid-cols-3 gap-3 font-mono text-xs">
        <div class="bg-[#050505] p-3 rounded-lg border border-term-border">
          <span class="text-[10px] text-term-textMuted uppercase block">Total Journaled Trades</span>
          <span id="evo-trades-count" class="text-base font-bold text-white mt-1 block">0</span>
        </div>
        <div class="bg-[#050505] p-3 rounded-lg border border-term-border">
          <span class="text-[10px] text-term-textMuted uppercase block">Overall Win Rate</span>
          <span id="evo-win-rate" class="text-base font-bold text-emerald-400 mt-1 block">50.0%</span>
        </div>
        <div class="bg-[#050505] p-3 rounded-lg border border-term-border">
          <span class="text-[10px] text-term-textMuted uppercase block">Evolution Net P&L</span>
          <span id="evo-total-pnl" class="text-base font-bold text-gray-200 mt-1 block">₹0.00</span>
        </div>
      </div>

      <div class="flex-1 overflow-y-auto custom-scroll space-y-3 font-mono text-xs">
        <div>
          <span class="text-[11px] font-bold text-white uppercase tracking-wider block mb-2">Dynamic Strategy Weights & Edge</span>
          <div class="border border-term-border rounded-lg overflow-hidden">
            <table class="w-full text-left border-collapse">
              <thead>
                <tr class="bg-[#050505] border-b border-term-border text-[10px] text-term-textMuted uppercase">
                  <th class="p-2">Strategy</th>
                  <th class="p-2">Trades</th>
                  <th class="p-2">Win %</th>
                  <th class="p-2">Profit Factor</th>
                  <th class="p-2">Weight</th>
                  <th class="p-2">Total PnL</th>
                </tr>
              </thead>
              <tbody id="evo-strategies-tbody">
                <tr class="text-term-textMuted text-center"><td colspan="6" class="p-3">Loading strategies...</td></tr>
              </tbody>
            </table>
          </div>
        </div>

        <div>
          <span class="text-[11px] font-bold text-white uppercase tracking-wider block mb-2">Recent Trade Journal</span>
          <div id="evo-recent-trades" class="space-y-1.5">
            <div class="text-term-textMuted text-xs py-2 text-center">No completed closed trades logged yet.</div>
          </div>
        </div>
      </div>

      <div class="border-t border-term-border pt-3 flex justify-between items-center text-[11px] font-mono text-term-textMuted">
        <span>Self-learning engine optimizes sizing & strategy weights continuously.</span>
        <button onclick="closeEvolutionModal()" class="px-4 py-1.5 rounded-lg bg-term-surface hover:bg-term-border text-white border border-term-border">Close</button>
      </div>
    </div>
  </div>

  <script>
    // Bulletproof Lucide icon renderer
    function safeCreateIcons() {
      try {
        if (typeof lucide !== 'undefined' && lucide && typeof lucide.createIcons === 'function') {
          lucide.createIcons();
        }
      } catch (err) {
        console.warn("Lucide render notice:", err);
      }
    }

    // Defensive DOM helpers
    function setElText(id, val) {
      const el = document.getElementById(id);
      if (el && val !== undefined && val !== null) el.innerText = val;
    }
    function setElHtml(id, val) {
      const el = document.getElementById(id);
      if (el && val !== undefined && val !== null) el.innerHTML = val;
    }
    function setElClass(id, val) {
      const el = document.getElementById(id);
      if (el && val) el.className = val;
    }

    let isAutonomousRunning = false;
    let rawLogs = [];
    let currentLogFilter = "ALL";

    function setLogFilter(cat) {
      currentLogFilter = cat;
      ["ALL", "TRADE", "GROWW", "EXIT"].forEach(c => {
        const btn = document.getElementById("filter-btn-" + c);
        if (btn) {
          if (c === cat) {
            btn.className = "px-2 py-0.5 rounded bg-term-border text-white";
          } else {
            btn.className = "px-2 py-0.5 rounded text-term-textMuted hover:text-white";
          }
        }
      });
      renderFilteredLogs();
    }

    // Toggle Autonomous Trading Loop
    async function toggleTraderLoop() {
      const btn = document.getElementById('btn-toggle-trader');
      if (btn) btn.disabled = true;

      try {
        if (!isAutonomousRunning) {
          const maxLossEl = document.getElementById('ctrl-max-loss');
          const targetProfitEl = document.getElementById('ctrl-target-profit');
          const runtimeEl = document.getElementById('ctrl-runtime');

          const maxLoss = parseFloat(maxLossEl ? maxLossEl.value : 5000) || 5000;
          const targetProfit = parseFloat(targetProfitEl ? targetProfitEl.value : 10000) || 10000;
          const runtime = parseInt(runtimeEl ? runtimeEl.value : 0) || 0;

          try {
            localStorage.setItem('groww_ctrl_max_loss', maxLoss);
            localStorage.setItem('groww_ctrl_target_profit', targetProfit);
            localStorage.setItem('groww_ctrl_runtime', runtime);
          } catch (e) {}

          const res = await fetch('/api/trader/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              scan_interval: 15,
              max_loss_inr: maxLoss,
              target_profit_inr: targetProfit,
              runtime_minutes: runtime,
              use_mock: false
            })
          });
          const data = await res.json();
          if (data.status === "ERROR_MARKET_CLOSED") {
            alert(`⛔ CANNOT START TRADING

${data.message}`);
            isAutonomousRunning = false;
            await updateStatus();
            return;
          }
          if (data.status === "STARTED" || data.status === "ALREADY_RUNNING") {
            isAutonomousRunning = true;
          }
        } else {
          await fetch('/api/trader/stop', { method: 'POST' });
          isAutonomousRunning = false;
        }
        await updateStatus();
      } catch (err) {
        alert("Failed to toggle trading: " + err);
      } finally {
        if (btn) btn.disabled = false;
        safeCreateIcons();
      }
    }

    // Real-Time Status Polling
    async function updateStatus() {
      try {
        const res = await fetch('/api/status');
        if (!res.ok) {
          console.warn("Status fetch returned HTTP " + res.status);
          return;
        }
        const data = await res.json();

        // 1. Clock & Market Badges
        setElText('market-clock', data.timestamp_ist || "IST: Live Sync");
        const mBadge = document.getElementById('market-badge');
        if (mBadge) {
          if (data.is_market_open) {
            mBadge.className = "px-1.5 py-0.2 rounded text-[10px] font-mono font-semibold bg-emerald-950 text-emerald-400 border border-emerald-800";
            mBadge.innerText = "NSE LIVE";
          } else {
            mBadge.className = "px-1.5 py-0.2 rounded text-[10px] font-mono font-semibold bg-yellow-950 text-yellow-400 border border-yellow-800";
            mBadge.innerText = "NSE CLOSED";
          }
        }

        const wBadge = document.getElementById('window-badge');
        if (wBadge) {
          if (data.is_squareoff_time) {
            wBadge.innerText = "15:15 MIS Square-Off Active";
            wBadge.className = "text-red-400 font-semibold";
          } else if (data.is_entry_allowed) {
            wBadge.innerText = "Entry Window Open (09:20-15:05)";
            wBadge.className = "text-emerald-400";
          } else {
            wBadge.innerText = "Outside Entry Hours";
            wBadge.className = "text-term-textMuted";
          }
        }

        // 2. Autonomous Runner State & Telemetry
        const trader = data.trader || {};
        isAutonomousRunning = !!trader.is_running;
        const btn = document.getElementById('btn-toggle-trader');
        const badge = document.getElementById('trader-status-badge');
        const dot = document.getElementById('trader-status-dot');
        const text = document.getElementById('trader-status-text');
        const desc = document.getElementById('trader-scan-desc');

        setElText('trader-uptime', "Uptime: " + (trader.uptime || "00:00:00"));
        setElText('trader-remaining', "Remaining: " + (trader.remaining_time || "Unlimited"));


        if (trader.is_running) {
          if (btn) {
            btn.className = "h-12 px-6 rounded-lg font-bold text-sm transition flex items-center gap-2.5 font-mono bg-red-600 hover:bg-red-500 text-white shadow-sm";
            btn.innerHTML = '<i data-lucide="square" class="h-4 w-4 fill-white"></i><span>STOP TRADING</span>';
          }
          if (badge) badge.className = "px-2 py-0.5 rounded text-[11px] font-mono font-semibold bg-emerald-950 text-emerald-400 border border-emerald-800 flex items-center gap-1.5";
          if (dot) dot.className = "h-1.5 w-1.5 rounded-full bg-emerald-400 animate-ping";
          if (text) text.innerText = "RUNNING (Cycle #" + ((trader.cycles_completed || 0) + 1) + ")";
          if (desc) desc.innerText = trader.current_symbol ? ("Scanning: " + trader.current_symbol) : ("Scanning NSE universe. Next cycle in " + (trader.scan_interval || 15) + "s.");
        } else {
          if (btn) {
            btn.className = "h-12 px-6 rounded-lg font-bold text-sm transition flex items-center gap-2.5 font-mono bg-emerald-600 hover:bg-emerald-500 text-white shadow-sm";
            btn.innerHTML = '<i data-lucide="play" class="h-4 w-4 fill-white"></i><span>START TRADING</span>';
          }
          if (badge) badge.className = "px-2 py-0.5 rounded text-[11px] font-mono font-semibold bg-term-surface text-term-textMuted border border-term-border flex items-center gap-1.5";
          if (dot) dot.className = "h-1.5 w-1.5 rounded-full bg-gray-500";
          if (text) text.innerText = trader.state || "STOPPED";
          if (desc) desc.innerText = "Trading loop standing by. Click START to begin.";
        }

        // 3. Wallet & Connection Banner
        const wallet = data.wallet || {};
        const banner = document.getElementById('wallet-alert-banner');
        const bannerBox = document.getElementById('wallet-alert-box');
        const bannerMsg = document.getElementById('wallet-alert-msg');
        const walletDot = document.getElementById('wallet-dot');
        const walletUcc = document.getElementById('wallet-ucc-top');

        if (wallet.status === 'CONNECTED') {
          if (wallet.ip_whitelist_required) {
            if (banner) {
              banner.classList.remove('hidden');
              if (bannerBox) bannerBox.className = "rounded-xl p-3.5 text-xs font-mono border bg-amber-950/70 border-amber-700/80 flex flex-wrap items-center justify-between gap-3 text-amber-200 shadow-lg";
              if (bannerMsg) bannerMsg.innerHTML = `<span class="font-bold text-amber-300">⚠️ ACTION REQUIRED FOR LIVE GROWW ORDERS:</span> Whitelist IP <code class="px-1.5 py-0.5 rounded bg-black/60 text-white font-bold">${wallet.live_network_ip || wallet.public_ip}</code> in Groww &rarr; Settings &rarr; Trading APIs.`;
            }
          } else {
            if (banner) banner.classList.add('hidden');
          }
          if (walletDot) walletDot.className = "h-2 w-2 rounded-full bg-term-emerald";
          if (walletUcc) {
            walletUcc.innerText = wallet.ucc || "LIVE";
            walletUcc.className = "text-[10px] px-1.5 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-800";
          }
        } else if (wallet.status === 'APPROVAL_REQUIRED') {
          if (banner) {
            banner.classList.remove('hidden');
            if (bannerBox) bannerBox.className = "rounded-xl p-3.5 text-xs font-mono border bg-amber-950/60 border-amber-800/90 flex flex-wrap items-center justify-between gap-3 text-amber-200 shadow-lg";
            if (bannerMsg) bannerMsg.innerText = wallet.message || "Groww Daily Session Approval Required: Approve session on Groww app/web or paste today's Access Token.";
          }
          if (walletDot) walletDot.className = "h-2 w-2 rounded-full bg-amber-400 animate-pulse";
          if (walletUcc) {
            walletUcc.innerText = "APPROVAL NEEDED";
            walletUcc.className = "text-[10px] px-1.5 py-0.5 rounded bg-amber-950 text-amber-300 border border-amber-800 font-semibold";
          }
        } else {
          if (banner) {
            banner.classList.remove('hidden');
            if (bannerBox) bannerBox.className = "rounded-xl p-3.5 text-xs font-mono border bg-red-950/60 border-red-800/90 flex flex-wrap items-center justify-between gap-3 text-red-200 shadow-lg";
            if (bannerMsg) bannerMsg.innerText = wallet.message || "Groww Broker Disconnected. Check credentials in Settings.";
          }
          if (walletDot) walletDot.className = "h-2 w-2 rounded-full bg-red-500";
          if (walletUcc) {
            walletUcc.innerText = "DISCONNECTED";
            walletUcc.className = "text-[10px] px-1.5 py-0.5 rounded bg-red-950 text-red-300 border border-red-800 font-semibold";
          }
        }

        if (data.kill_switch_active && ((data.kill_switch_reason || '').toLowerCase().includes('auth') || (data.kill_switch_reason || '').toLowerCase().includes('token'))) {
          if (banner) {
            banner.classList.remove('hidden');
            if (bannerBox) bannerBox.className = "rounded-xl p-3.5 text-xs font-mono border bg-amber-950/80 border-amber-600 flex flex-wrap items-center justify-between gap-3 text-amber-200 shadow-xl";
            if (bannerMsg) bannerMsg.innerHTML = `<span class="font-bold text-amber-300">⚠️ GROWW ACCESS TOKEN EXPIRED:</span> Your daily session token has expired. Paste today's Access Token from Groww Web &rarr; Settings &rarr; Trading APIs to resume live trades.`;
          }
        }

        const portfolio = data.portfolio || {};
        const availCash = wallet.available_cash !== undefined ? wallet.available_cash : (portfolio.cash || 0);
        const formattedCash = '₹' + availCash.toLocaleString('en-IN', {minimumFractionDigits: 2, maximumFractionDigits: 2});
        setElText('wallet-cash-top', formattedCash);
        setElText('stat-cash', formattedCash);
        setElText('stat-used-margin', 'Used: ₹' + (wallet.used_margin || 0).toLocaleString('en-IN', {minimumFractionDigits: 2}));

        const rawEquity = portfolio.total_equity !== undefined ? portfolio.total_equity : (portfolio.total_portfolio_value !== undefined ? portfolio.total_portfolio_value : availCash);
        const totalEquity = Math.max(0, rawEquity);
        setElText('stat-equity', '₹' + totalEquity.toLocaleString('en-IN', {minimumFractionDigits: 2, maximumFractionDigits: 2}));
        setElText('stat-exposure', 'Exp: ' + (portfolio.exposure_pct !== undefined ? portfolio.exposure_pct.toFixed(1) : '0.0') + '%');

        // Card 3: Gross Day P&L
        const grossPnl = portfolio.daily_gross_pnl !== undefined ? portfolio.daily_gross_pnl : (portfolio.daily_total_pnl || 0);
        const pnlEl = document.getElementById('stat-pnl');
        if (pnlEl) {
          pnlEl.innerText = (grossPnl >= 0 ? '+' : '') + '₹' + grossPnl.toLocaleString('en-IN', {minimumFractionDigits: 2, maximumFractionDigits: 2});
          pnlEl.className = 'text-base lg:text-lg font-bold font-mono ' + (grossPnl >= 0 ? 'text-emerald-400' : 'text-red-400');
        }
        setElText('stat-realized-pnl', 'Realized: ₹' + (portfolio.daily_realized_pnl !== undefined ? portfolio.daily_realized_pnl.toFixed(2) : '0.00'));
        const unrealized = grossPnl - (portfolio.daily_realized_pnl || 0);
        setElText('stat-unrealized-pnl', 'MTM: ' + (unrealized >= 0 ? '+' : '') + '₹' + unrealized.toFixed(2));

        // Card 4: Dedicated Box for Net P&L After Tax & Brokerage
        const netPnl = portfolio.daily_net_pnl !== undefined ? portfolio.daily_net_pnl : grossPnl;
        const netPnlEl = document.getElementById('stat-net-pnl');
        if (netPnlEl) {
          netPnlEl.innerText = (netPnl >= 0 ? '+' : '') + '₹' + netPnl.toLocaleString('en-IN', {minimumFractionDigits: 2, maximumFractionDigits: 2});
          netPnlEl.className = 'text-base lg:text-lg font-bold font-mono ' + (netPnl >= 0 ? 'text-emerald-400' : 'text-red-400');
        }
        const totalCharges = portfolio.total_charges || 0.0;
        setElText('stat-total-charges', 'Charges: -₹' + totalCharges.toFixed(2));
        const brk = portfolio.total_brokerage || 0.0;
        const taxes = portfolio.total_taxes || 0.0;
        const chargesBreakdownEl = document.getElementById('stat-charges-breakdown');
        if (chargesBreakdownEl) {
          chargesBreakdownEl.innerText = 'Brk: ₹' + brk.toFixed(2) + ' | Tax: ₹' + taxes.toFixed(2);
          chargesBreakdownEl.title = `Brokerage: ₹${brk.toFixed(2)} | STT: ₹${(portfolio.total_stt || 0).toFixed(2)} | GST: ₹${(portfolio.total_gst || 0).toFixed(2)} | Stamp Duty: ₹${(portfolio.total_stamp_duty || 0).toFixed(2)} | Exchange/SEBI: ₹${((portfolio.total_exchange_charges || 0) + (portfolio.total_sebi_charges || 0)).toFixed(2)}`;
        }

        // Card 5: Dedicated Box for Profit to Achieve
        const ctrlProfit = document.getElementById('ctrl-target-profit');
        const targetGoal = parseFloat(ctrlProfit ? ctrlProfit.value : 0) || portfolio.target_profit_inr || 10000;
        const profitToAchieve = Math.max(0, targetGoal - netPnl);
        const progressPct = targetGoal > 0 ? Math.min(100, Math.max(0, (netPnl / targetGoal) * 100)) : 0;

        const toAchieveEl = document.getElementById('stat-profit-to-achieve');
        const goalLabel = document.getElementById('stat-target-goal-label');
        const progressLabel = document.getElementById('stat-target-progress-label');
        const progressBar = document.getElementById('stat-target-progress-bar');
        const targetBadge = document.getElementById('badge-profit-target');

        if (goalLabel) goalLabel.innerText = 'Goal: ₹' + targetGoal.toLocaleString('en-IN', {maximumFractionDigits: 0});
        if (progressBar) progressBar.style.width = progressPct + '%';

        if (netPnl >= targetGoal && targetGoal > 0) {
          if (toAchieveEl) {
            toAchieveEl.innerText = 'ACHIEVED! 🎉';
            toAchieveEl.className = 'text-base lg:text-lg font-bold font-mono text-emerald-400 animate-pulse';
          }
          if (progressLabel) {
            progressLabel.innerText = '100% Reached';
            progressLabel.className = 'text-emerald-400 font-bold';
          }
          if (targetBadge) {
            targetBadge.innerText = 'GOAL HIT';
            targetBadge.className = 'px-1.5 py-0.5 rounded text-[9px] font-mono font-bold bg-emerald-950 text-emerald-400 border border-emerald-800';
          }
          if (progressBar) progressBar.className = 'bg-emerald-400 h-full rounded-full transition-all duration-500';
        } else {
          if (toAchieveEl) {
            toAchieveEl.innerText = '₹' + profitToAchieve.toLocaleString('en-IN', {minimumFractionDigits: 2, maximumFractionDigits: 2});
            toAchieveEl.className = 'text-base lg:text-lg font-bold font-mono text-white';
          }
          if (progressLabel) {
            progressLabel.innerText = progressPct.toFixed(1) + '% Reached';
            progressLabel.className = progressPct > 0 ? 'text-emerald-400 font-semibold' : 'text-term-textMuted';
          }
          if (targetBadge) {
            targetBadge.innerText = 'TARGET GOAL';
            targetBadge.className = 'px-1.5 py-0.5 rounded text-[9px] font-mono font-bold bg-blue-950 text-blue-400 border border-blue-800';
          }
          if (progressBar) progressBar.className = 'bg-blue-500 h-full rounded-full transition-all duration-500';
        }

        // Card 6: Positions Count & Risk
        const positions = data.positions || [];
        setElText('stat-pos-count', positions.length);
        setElText('stat-drawdown', 'Drawdown: ' + (portfolio.drawdown_pct !== undefined ? portfolio.drawdown_pct.toFixed(1) : '0.0') + '%');
        setElText('pos-header-count', positions.length);

        // Positions Container
        const posBox = document.getElementById('positions-container');
        if (posBox) {
          let totalPosVal = 0;
          if (positions.length > 0) {
            posBox.innerHTML = positions.map(p => {
              totalPosVal += (p.position_value || 0);
              const pnlClass = (p.unrealized_pnl || 0) >= 0 ? 'text-emerald-400' : 'text-red-400';
              const sign = (p.unrealized_pnl || 0) >= 0 ? '+' : '';
              const netSign = (p.net_unrealized_pnl || 0) >= 0 ? '+' : '';
              return `
                <div class="p-3 bg-[#000000] rounded-lg border border-term-border hover:border-term-borderLight transition flex items-center justify-between text-xs font-mono">
                  <div>
                    <div class="flex items-center gap-2">
                      <span class="font-bold text-white text-sm">${p.symbol}</span>
                      <span class="text-[10px] px-1 py-0.5 rounded bg-term-border text-term-textMuted">${p.product}</span>
                      <span class="text-[11px] ${p.quantity >= 0 ? 'text-emerald-400' : 'text-red-400'} font-semibold">${p.quantity} Qty</span>
                    </div>
                    <div class="text-[11px] text-term-textMuted mt-1">
                      Entry: ₹${(p.average_entry_price || 0).toFixed(2)} &bull; LTP: ₹${(p.current_price || 0).toFixed(2)}
                    </div>
                    <div class="text-[10px] text-term-textDim mt-0.5">
                      SL: ₹${p.stop_loss ? p.stop_loss.toFixed(2) : '--'} &bull; TGT: ₹${p.target_price ? p.target_price.toFixed(2) : '--'}
                    </div>
                  </div>
                  <div class="text-right flex items-center gap-3">
                    <div>
                      <div class="font-bold ${pnlClass} text-sm">${sign}₹${(p.unrealized_pnl || 0).toFixed(2)}</div>
                      <div class="text-[10px] text-term-textDim flex items-center justify-end gap-1.5">
                        <span>Val: ₹${(p.position_value || 0).toFixed(2)}</span>
                        ${p.est_charges !== undefined ? `<span class="text-amber-400/90 font-mono" title="Estimated roundtrip charges: ₹${p.est_charges.toFixed(2)} (Incurred: ₹${(p.incurred_charges || 0).toFixed(2)})">(Net: ${netSign}₹${(p.net_unrealized_pnl || 0).toFixed(2)})</span>` : ''}
                      </div>
                    </div>
                    <button onclick="closeSinglePosition('${p.symbol}')" class="px-2.5 py-1 rounded bg-red-950 hover:bg-red-900 text-red-300 border border-red-800/80 transition text-xs font-semibold">
                      Exit
                    </button>
                  </div>
                </div>
              `;
            }).join('');
          } else {
            posBox.innerHTML = `
              <div class="text-center py-28 text-term-textMuted font-mono text-xs">
                <i data-lucide="layers" class="h-8 w-8 mx-auto mb-2 text-term-border"></i>
                No active open positions.
              </div>
            `;
          }
          setElText('pos-total-val', 'Total Value: ₹' + totalPosVal.toLocaleString('en-IN', {minimumFractionDigits: 2}));
        }

        // Kill Switch Button
        const ksBtn = document.getElementById('ks-btn');
        if (ksBtn) {
          if (data.kill_switch_active) {
            ksBtn.innerHTML = '<i data-lucide="shield-check" class="h-3.5 w-3.5 text-emerald-400"></i><span>RESET HALT</span>';
            ksBtn.className = "px-3 py-1.5 text-xs font-semibold rounded-lg bg-emerald-950 hover:bg-emerald-900 text-emerald-300 border border-emerald-800 transition flex items-center gap-1.5 font-mono";
          } else {
            ksBtn.innerHTML = '<i data-lucide="shield-alert" class="h-3.5 w-3.5 text-red-400"></i><span>EMERGENCY HALT</span>';
            ksBtn.className = "px-3 py-1.5 text-xs font-semibold rounded-lg bg-red-950 hover:bg-red-900 text-red-300 border border-red-800/80 transition flex items-center gap-1.5 font-mono";
          }
        }

        safeCreateIcons();
      } catch (err) {
        console.error("Status polling failed:", err);
      }
    }

    // Activity Log Stream
    async function updateLogStream() {
      try {
        const res = await fetch('/api/logs/stream?limit=100');
        if (!res.ok) return;
        const data = await res.json();
        rawLogs = Array.isArray(data) ? data : [];
        setElText('log-count-label', rawLogs.length + " events recorded");
        renderFilteredLogs();
      } catch (err) {
        console.error("Log fetch failed:", err);
      }
    }

    function renderFilteredLogs() {
      const feed = document.getElementById('terminal-feed');
      if (!feed) return;

      let filtered = rawLogs;
      if (currentLogFilter !== "ALL") {
        filtered = rawLogs.filter(l => l.category === currentLogFilter);
      }

      if (filtered.length > 0) {
        feed.innerHTML = filtered.map(l => {
          let catBadge = `<span class="text-blue-400 font-semibold font-mono">[${l.category}]</span>`;
          if (l.category === "TRADE") catBadge = `<span class="text-blue-400 font-semibold font-mono">[TRADE]</span>`;
          else if (l.category === "GROWW") catBadge = `<span class="text-emerald-400 font-semibold font-mono">[GROWW]</span>`;
          else if (l.category === "RISK") catBadge = `<span class="text-red-400 font-semibold font-mono">[RISK]</span>`;
          else if (l.category === "EXIT") catBadge = `<span class="text-yellow-400 font-semibold font-mono">[EXIT]</span>`;
          else if (l.category === "SYSTEM") catBadge = `<span class="text-gray-400 font-semibold font-mono">[SYSTEM]</span>`;

          let msgColor = "text-gray-200";
          if (l.level === "SUCCESS") msgColor = "text-emerald-300 font-medium";
          else if (l.level === "WARNING") msgColor = "text-yellow-300";
          else if (l.level === "ERROR") msgColor = "text-red-400 font-semibold";

          return `
            <div class="leading-relaxed hover:bg-term-surface/50 px-1.5 py-0.5 rounded transition font-mono">
              <span class="text-term-textDim">${l.timestamp}</span> ${catBadge} <span class="${msgColor}">${l.message}</span>
            </div>
          `;
        }).join('');

        const autoScroll = document.getElementById('autoscroll-chk');
        if (autoScroll && autoScroll.checked) {
          feed.scrollTop = feed.scrollHeight;
        }
      } else {
        feed.innerHTML = '<div class="text-term-textMuted font-mono">No events matching current filter.</div>';
      }
    }

    function clearTerminalLogs() {
      rawLogs = [];
      const feed = document.getElementById('terminal-feed');
      if (feed) feed.innerHTML = '<div class="text-term-textMuted">Feed cleared.</div>';
      setElText('log-count-label', '0 events recorded');
      fetch('/api/logs/clear', { method: 'POST' }).catch(() => {});
    }

    // Manual Position Exit
    async function closeSinglePosition(symbol) {
      if (confirm(`Confirm immediate market exit for position in ${symbol}?`)) {
        try {
          const res = await fetch('/api/positions/close', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ symbol: symbol })
          });
          const data = await res.json();
          if (data.status === "ERROR") {
            alert(`⚠️ Exit Order Failed:\n\n${data.message}`);
          }
        } catch (err) {
          alert("Network error closing position: " + err);
        }
        await updateStatus();
        await updateLogStream();
      }
    }

    async function emergencyCloseAll() {
      if (confirm("EMERGENCY: Confirm immediate market exit for ALL active open positions?")) {
        try {
          const res = await fetch('/api/positions/close-all', { method: 'POST' });
          const data = await res.json();
          if (data.status === "ERROR") {
            alert(`⚠️ Emergency Exit Failed:\n\n${data.message}`);
          }
        } catch (err) {
          alert("Network error executing emergency exit: " + err);
        }
        await updateStatus();
        await updateLogStream();
      }
    }

    // Kill switch toggle
    async function toggleKillSwitch() {
      const ksBtn = document.getElementById('ks-btn');
      const isResetMode = ksBtn && ksBtn.innerText.toUpperCase().includes("RESET");
      if (isResetMode) {
        // One-click reset for the emergency halt
        try {
          await fetch('/api/kill-switch', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ action: 'reset', token: 'AUTHORIZE_RESET_CONFIRMED' })
          });
          await updateStatus();
          await updateLogStream();
        } catch (err) {
          console.error("Failed to reset kill switch:", err);
        }
      } else {
        const reason = prompt("Enter emergency halt reason:", "Manual operator safety trigger via Web");
        if (reason) {
          await fetch('/api/kill-switch', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ action: 'trigger', reason: reason })
          });
          await updateStatus();
          await updateLogStream();
        }
      }
    }

    // Settings Modal
    function openSettingsModal() {
      const modal = document.getElementById('settings-modal');
      if (modal) {
        modal.classList.remove('hidden');
        modal.style.display = 'flex';
      }
      fetch('/api/settings')
        .then(res => res.json())
        .then(data => {
          if (data.groww_api_key_set) {
            const keyEl = document.getElementById('modal-groww-key');
            if (keyEl) keyEl.placeholder = "API Key configured (" + (data.groww_api_key_preview || 'Configured') + ")";
          }
          if (data.groww_access_token_set) {
            const tokEl = document.getElementById('modal-groww-token');
            if (tokEl) tokEl.placeholder = "Access Token active (" + (data.groww_access_token_preview || 'Active') + ")";
          }
          if (data.gemini_api_key_set) {
            const gemEl = document.getElementById('modal-gemini-key');
            if (gemEl) gemEl.placeholder = "Gemini Key configured (" + (data.gemini_api_key_preview || 'Configured') + ")";
          }
        })
        .catch(err => console.error("Settings fetch failed:", err));
    }

    function closeSettingsModal() {
      const modal = document.getElementById('settings-modal');
      if (modal) {
        modal.classList.add('hidden');
        modal.style.display = 'none';
      }
    }

    async function saveSettingsModal() {
      const btn = document.getElementById('btn-save-settings');
      if (btn) {
        btn.disabled = true;
        btn.innerText = "Connecting...";
      }

      try {
        const body = {
          groww_api_key: document.getElementById('modal-groww-key')?.value.trim() || undefined,
          groww_api_secret: document.getElementById('modal-groww-secret')?.value.trim() || undefined,
          groww_access_token: document.getElementById('modal-groww-token')?.value.trim() || undefined,
          gemini_api_key: document.getElementById('modal-gemini-key')?.value.trim() || undefined,
        };

        const res = await fetch('/api/settings/save', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body)
        });
        const data = await res.json();
        alert(data.message || "Groww credentials saved.");
        closeSettingsModal();
        updateStatus();
      } catch (err) {
        alert("Failed to save settings: " + err);
      } finally {
        if (btn) {
          btn.disabled = false;
          btn.innerHTML = '<i data-lucide="check" class="h-3.5 w-3.5"></i> Save & Connect';
          safeCreateIcons();
        }
      }
    }

    // AI Strategy Evolution Modal Handlers
    async function openEvolutionModal() {
      const modal = document.getElementById('evolution-modal');
      if (modal) {
        modal.classList.remove('hidden');
        modal.style.display = 'flex';
      }
      try {
        const res = await fetch('/api/evolution');
        if (!res.ok) return;
        const data = await res.json();
        setElText('evo-trades-count', data.total_trades || 0);
        setElText('evo-win-rate', (data.overall_win_rate !== undefined ? data.overall_win_rate : 50.0) + '%');
        const pnl = data.total_evolution_pnl || 0.0;
        const pnlEl = document.getElementById('evo-total-pnl');
        if (pnlEl) {
          pnlEl.innerText = (pnl >= 0 ? '+' : '') + '₹' + pnl.toFixed(2);
          pnlEl.className = 'text-base font-bold mt-1 block ' + (pnl >= 0 ? 'text-emerald-400' : 'text-red-400');
        }

        const tbody = document.getElementById('evo-strategies-tbody');
        if (tbody && data.strategies) {
          tbody.innerHTML = Object.entries(data.strategies).map(([k, s]) => `
            <tr class="border-b border-term-border hover:bg-term-surface/40">
              <td class="p-2 text-white font-semibold">${s.name}</td>
              <td class="p-2 text-gray-300">${s.trades}</td>
              <td class="p-2 ${s.win_rate_pct >= 50 ? 'text-emerald-400' : 'text-yellow-400'}">${s.win_rate_pct}%</td>
              <td class="p-2 text-gray-300">${s.profit_factor.toFixed(2)}</td>
              <td class="p-2 text-emerald-400 font-bold">${s.weight.toFixed(2)}x</td>
              <td class="p-2 ${s.total_pnl >= 0 ? 'text-emerald-400' : 'text-red-400'} font-semibold">${s.total_pnl >= 0 ? '+' : ''}₹${s.total_pnl.toFixed(2)}</td>
            </tr>
          `).join('');
        }

        const tradesBox = document.getElementById('evo-recent-trades');
        if (tradesBox) {
          const recents = data.recent_trades || [];
          if (recents.length > 0) {
            tradesBox.innerHTML = recents.map(t => `
              <div class="p-2 bg-[#000000] rounded border border-term-border flex items-center justify-between text-xs">
                <div>
                  <span class="font-bold text-white">${t.symbol}</span>
                  <span class="text-term-textMuted text-[10px] ml-1">(${t.side})</span>
                  <span class="text-term-textDim text-[10px] ml-2">${t.exit_reason} &bull; ${t.exit_time ? t.exit_time.slice(11, 19) : ''}</span>
                </div>
                <div class="font-bold ${t.pnl >= 0 ? 'text-emerald-400' : 'text-red-400'}">
                  ${t.pnl >= 0 ? '+' : ''}₹${t.pnl.toFixed(2)} (${t.pnl_pct >= 0 ? '+' : ''}${t.pnl_pct.toFixed(1)}%)
                </div>
              </div>
            `).join('');
          } else {
            tradesBox.innerHTML = '<div class="text-term-textMuted text-xs py-2 text-center">No completed closed trades logged yet.</div>';
          }
        }
        safeCreateIcons();
      } catch (e) {
        console.error("Evolution fetch error:", e);
      }
    }

    function closeEvolutionModal() {
      const modal = document.getElementById('evolution-modal');
      if (modal) {
        modal.classList.add('hidden');
        modal.style.display = 'none';
      }
    }

    // Initialization & State Restoration
    function initializeTerminal() {
      try {
        const savedMaxLoss = localStorage.getItem('groww_ctrl_max_loss');
        if (savedMaxLoss && document.getElementById('ctrl-max-loss')) {
          document.getElementById('ctrl-max-loss').value = savedMaxLoss;
        }
        const savedTargetProfit = localStorage.getItem('groww_ctrl_target_profit');
        if (savedTargetProfit && document.getElementById('ctrl-target-profit')) {
          document.getElementById('ctrl-target-profit').value = savedTargetProfit;
        }
        const savedRuntime = localStorage.getItem('groww_ctrl_runtime');
        if (savedRuntime && document.getElementById('ctrl-runtime')) {
          document.getElementById('ctrl-runtime').value = savedRuntime;
        }

        ['ctrl-max-loss', 'ctrl-target-profit', 'ctrl-runtime'].forEach(id => {
          const el = document.getElementById(id);
          if (el) {
            el.addEventListener('change', () => {
              try {
                localStorage.setItem('groww_' + id.replace(/-/g, '_'), el.value);
              } catch (e) {}
            });
          }
        });

        const targetProfitInput = document.getElementById('ctrl-target-profit');
        if (targetProfitInput) {
          targetProfitInput.addEventListener('input', () => {
            updateStatus();
          });
        }
      } catch (e) {
        console.warn('localStorage access failed:', e);
      }

      safeCreateIcons();
      updateStatus();
      updateLogStream();
      setInterval(updateStatus, 5000);
      setInterval(updateLogStream, 3000);
    }

    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', initializeTerminal);
    } else {
      initializeTerminal();
    }
  </script>
</body>
</html>
"""
