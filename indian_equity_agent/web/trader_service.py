"""Autonomous Continuous Trading Engine Service for Indian Equities.

Runs an asynchronous non-blocking background loop:
- Scans user-configured watchlist
- Enforces NSE/BSE market timings & 15:15 IST square-off
- Runs rule-based strategies + Gemini 2.5 Flash AI consensus
- Validates every order with deterministic Risk Engine
- Executes via active Broker (Groww or Paper)
- Streams real-time event logs to the web interface
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import pandas as pd

from apexquant.models.machine_learning import SklearnHistogramGBMClassifier
from apexquant.backtesting.engine import MultiAssetEventBacktester
from indian_equity_agent.execution.cost_calculator import IndianCostCalculator
from apexquant.core.symbols import normalize_symbol as _normalize_symbol

from ..ai_engine.gemini_analyst import GeminiMarketAnalyst
from ..confidence_filter.filter import ConfidenceFilter
from ..config import settings
from ..core.models import (
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    ProductType,
    StrategySignal,
)
from ..execution import create_broker
from ..execution.base_broker import BaseBroker
from ..execution.cost_calculator import IndianCostCalculator
from ..indicators.price_action import extract_features, get_latest_feature_snapshot
from ..market_data.calendar import IndianMarketCalendar
from ..market_data.market_news import MarketNewsEngine
from ..market_data.market_scanner import MarketScanner
from ..market_data.mock_live_source import MockMarketDataSource
from ..market_data.yfinance_source import YFinanceSource
from ..monitoring.exit_manager import ExitManager
from ..regimes import MarketRegimeEngine
from ..risk.engine import RiskEngine
from ..risk.kill_switch import KillSwitch
from ..strategies.evolution import StrategyEvolutionEngine
from ..strategies.mean_reversion import MeanReversionStrategy
from ..strategies.momentum_breakout import MomentumBreakoutStrategy
from ..strategies.trend_following import TrendFollowingStrategy
from ..strategies.volatility_breakout import VolatilityBreakoutStrategy
from ..strategies.vwap_reversion import VWAPReversionStrategy

logger = logging.getLogger("indian_equity_agent.trader_service")


class LogEvent:
    def __init__(self, category: str, message: str, level: str = "INFO"):
        self.timestamp = IndianMarketCalendar.now_ist().strftime("%H:%M:%S")
        self.category = category.upper()  # SCAN, AI, RISK, EXECUTION, EXIT, SYSTEM
        self.message = message
        self.level = level.upper()  # INFO, SUCCESS, WARNING, ERROR

    def to_dict(self) -> Dict[str, str]:
        return {
            "timestamp": self.timestamp,
            "category": self.category,
            "message": self.message,
            "level": self.level,
        }


class AutonomousTraderService:
    """Manages continuous autonomous live/paper trading cycle in the background."""

    DEFAULT_WATCHLIST = list(MarketScanner.BROAD_NSE_UNIVERSE)

    def __init__(
        self,
        broker: Optional[BaseBroker] = None,
        kill_switch: Optional[KillSwitch] = None,
        risk_engine: Optional[RiskEngine] = None,
        ai_analyst: Optional[GeminiMarketAnalyst] = None,
        state_file: Optional[Path] = None,
    ):
        self.kill_switch = kill_switch or KillSwitch()
        self.broker = broker or create_broker(kill_switch=self.kill_switch)
        self.risk_engine = risk_engine or RiskEngine(kill_switch=self.kill_switch)
        self.ai_analyst = ai_analyst or GeminiMarketAnalyst()
        self.confidence_filter = ConfidenceFilter()
        self.exit_manager = ExitManager()
        self.cost_calculator = IndianCostCalculator()

        self.data_source = YFinanceSource()
        self.mock_source = MockMarketDataSource()
        self.market_scanner = MarketScanner()
        self.market_news = MarketNewsEngine()

        # Multi-regime strategies orchestrated by Autonomous Intelligence
        self.strategies = {
            "trend_following": TrendFollowingStrategy(),
            "momentum_breakout": MomentumBreakoutStrategy(),
            "mean_reversion": MeanReversionStrategy(),
            "volatility_breakout": VolatilityBreakoutStrategy(),
            "vwap_reversion": VWAPReversionStrategy(),
        }
        self.backtest_engine = MultiAssetEventBacktester()
        self.sklearn_gbm = SklearnHistogramGBMClassifier()
        # Runner state & isolated persistence paths when state_file is overridden (e.g., tests/research)
        self.state_file = state_file if state_file is not None else (settings.project_root / "data" / "trader_state.json")
        state_dir = self.state_file.parent
        self.orders_file = state_dir / "execution_orders.json"
        self.balance_history_file = state_dir / "balance_history.json"
        self.order_history: Deque[Dict[str, Any]] = deque(maxlen=250)
        self.balance_history: Deque[Dict[str, Any]] = deque(maxlen=180)
        self._last_balance_snapshot_ts: float = 0.0
        self._strategy_matrix_cache: Optional[Dict[str, Any]] = None
        self._strategy_matrix_cache_ts: float = 0.0
        self.regime_engine = MarketRegimeEngine(random_seed=settings.research.default_random_seed)
        self.evolution_engine = StrategyEvolutionEngine(
            state_file=state_dir / "strategy_evolution.json",
            history_file=state_dir / "trade_journal.json",
        )
        self.is_running = False
        self.was_running = False
        self._task: Optional[asyncio.Task] = None
        self._position_monitor_task: Optional[asyncio.Task] = None
        self._last_position_log_ts: float = 0.0
        self.watchlist: List[str] = list(self.DEFAULT_WATCHLIST)
        self.strategy_name = "Autonomous Regime-Adaptive Intelligence"
        self.current_strategy_label: Optional[str] = None
        self.scan_interval_seconds = 15
        self.use_mock_data = False

        # Concurrency & In-Flight Tracking
        self._execution_lock: Optional[asyncio.Lock] = None
        self._in_flight_symbols: set[str] = set()
        self._symbol_cooldown: Dict[str, float] = {}
        self._universe_scan_offset: int = 0

        # Statutory Taxes & Brokerage Accumulator (STT, GST, SEBI, IPFT, Stamp Duty, NSE Fees, Brokerage)
        self.accumulated_charges = 0.0
        self.accumulated_brokerage = 0.0
        self.accumulated_taxes = 0.0
        self.accumulated_stt = 0.0
        self.accumulated_exchange_charges = 0.0
        self.accumulated_gst = 0.0
        self.accumulated_stamp_duty = 0.0
        self.accumulated_sebi = 0.0

        # Capital & Risk Controls
        self.max_loss_inr = 5000.0  # Max daily loss threshold (₹)
        self.target_profit_inr = 10000.0  # Min/Target daily profit goal (₹)
        self.runtime_minutes = 0  # 0 = continuous until stopped

        self.cycles_completed = 0
        self.started_at: Optional[datetime] = None
        self.last_scan_at: Optional[datetime] = None
        self.current_symbol: Optional[str] = None
        self.current_state = "STOPPED"

        # Load persisted state if exists
        self._load_persistent_state()

        # Thread-safe ring buffer for web terminal events (last 150 events)
        self.event_logs: Deque[LogEvent] = deque(maxlen=150)
        self._load_order_history()
        self._load_balance_history()
        self._log("SYSTEM", "Autonomous Trader Service initialized.", "INFO")

    @property
    def broker_mode(self) -> str:
        name = self.broker.__class__.__name__.lower()
        if "groww" in name:
            return "GROWW"
        if "kite" in name:
            return "KITE"
        return "PAPER"

    def _load_order_history(self) -> None:
        if not self.orders_file.exists():
            return
        try:
            items = json.loads(self.orders_file.read_text(encoding="utf-8"))
            if isinstance(items, list):
                for row in items[-250:]:
                    if isinstance(row, dict):
                        self.order_history.append(row)
        except Exception as exc:
            logger.debug("Could not restore persisted order history: %s", exc)

    def _load_balance_history(self) -> None:
        if not self.balance_history_file.exists():
            return
        try:
            items = json.loads(self.balance_history_file.read_text(encoding="utf-8"))
            if isinstance(items, list):
                for row in items[-180:]:
                    if isinstance(row, dict):
                        self.balance_history.append(row)
        except Exception as exc:
            logger.debug("Could not restore persisted balance history: %s", exc)

    def record_balance_snapshot(
        self,
        *,
        cash: float,
        total_equity: float,
        net_pnl: float,
        holdings_value: float,
        mode: str,
        groww_connected: bool = False,
        groww_cash: float = 0.0,
        groww_total: float = 0.0,
    ) -> None:
        """Persists genuine observed balance telemetry at bounded intervals (zero synthetic points)."""
        now_ts = time.time()
        last = self.balance_history[-1] if self.balance_history else None
        changed = (
            last is None
            or abs(float(last.get("total_equity", 0.0)) - float(total_equity)) >= 0.5
            or abs(float(last.get("cash", 0.0)) - float(cash)) >= 0.5
            or abs(float(last.get("groww_total", 0.0)) - float(groww_total)) >= 0.5
            or last.get("mode") != mode
        )
        if not changed and (now_ts - self._last_balance_snapshot_ts < 30.0):
            return
        if changed and (now_ts - self._last_balance_snapshot_ts < 8.0) and last is not None:
            return

        self._last_balance_snapshot_ts = now_ts
        entry = {
            "timestamp": IndianMarketCalendar.now_ist().strftime("%H:%M:%S"),
            "iso_ts": IndianMarketCalendar.now_ist().isoformat(),
            "mode": mode,
            "cash": round(float(cash), 2),
            "total_equity": round(float(total_equity), 2),
            "holdings_value": round(float(holdings_value), 2),
            "net_pnl": round(float(net_pnl), 2),
            "groww_connected": bool(groww_connected),
            "groww_cash": round(float(groww_cash), 2),
            "groww_total": round(float(groww_total), 2),
        }
        self.balance_history.append(entry)
        try:
            self.balance_history_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.balance_history_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(list(self.balance_history), indent=2), encoding="utf-8")
            tmp.replace(self.balance_history_file)
        except Exception as exc:
            logger.debug("Balance snapshot persistence notice: %s", exc)

    def _record_order_event(
        self,
        order: Order,
        strategy: str,
        reason: str = "",
        net_pnl: Optional[float] = None,
        charges: Optional[float] = None,
    ) -> None:
        try:
            self.orders_file.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "order_id": order.order_id,
                "timestamp": IndianMarketCalendar.now_ist().strftime("%Y-%m-%d %H:%M:%S IST"),
                "symbol": _normalize_symbol(order.symbol),
                "side": order.side.value if hasattr(order.side, "value") else str(order.side),
                "order_type": order.order_type.value if hasattr(order.order_type, "value") else str(order.order_type),
                "product": order.product.value if hasattr(order.product, "value") else str(order.product),
                "quantity": int(order.quantity),
                "price": round(float(order.average_fill_price or order.price or 0.0), 2),
                "status": order.status.value if hasattr(order.status, "value") else str(order.status),
                "broker_mode": self.broker_mode,
                "strategy": strategy,
                "reason": reason or order.rejection_reason or "",
                "net_pnl": round(net_pnl, 2) if net_pnl is not None else None,
                "charges": round(charges, 2) if charges is not None else None,
            }
            self.order_history.append(entry)
            tmp = self.orders_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(list(self.order_history), indent=2), encoding="utf-8")
            tmp.replace(self.orders_file)
        except Exception as exc:
            logger.debug("Order ledger write notice: %s", exc)

    def get_order_history(self) -> List[Dict[str, Any]]:
        """Merges live broker orders with local execution/risk audit history without inventing fills."""
        merged: Dict[str, Dict[str, Any]] = {}
        for row in self.order_history:
            oid = str(row.get("order_id") or "")
            if oid:
                merged[oid] = dict(row)

        try:
            broker_orders = self.broker.get_orders()
            for o in broker_orders:
                oid = str(o.order_id or "")
                if not oid:
                    continue
                created_str = o.created_at.strftime("%Y-%m-%d %H:%M:%S") if getattr(o, "created_at", None) else ""
                merged[oid] = {
                    "order_id": oid,
                    "timestamp": merged.get(oid, {}).get("timestamp") or created_str,
                    "symbol": _normalize_symbol(o.symbol),
                    "side": o.side.value if hasattr(o.side, "value") else str(o.side),
                    "order_type": o.order_type.value if hasattr(o.order_type, "value") else str(o.order_type),
                    "product": o.product.value if hasattr(o.product, "value") else str(o.product),
                    "quantity": int(o.quantity),
                    "price": round(float(o.average_fill_price or o.price or 0.0), 2),
                    "status": o.status.value if hasattr(o.status, "value") else str(o.status),
                    "broker_mode": self.broker_mode,
                    "strategy": merged.get(oid, {}).get("strategy") or self.broker_mode,
                    "reason": o.rejection_reason or merged.get(oid, {}).get("reason") or "",
                    "net_pnl": merged.get(oid, {}).get("net_pnl"),
                    "charges": merged.get(oid, {}).get("charges"),
                }
        except Exception as exc:
            logger.debug("Live broker order sync notice: %s", exc)

        return list(reversed(list(merged.values())))

    @property
    def lock(self) -> asyncio.Lock:
        """Lazy thread-safe asyncio lock."""
        if self._execution_lock is None:
            self._execution_lock = asyncio.Lock()
        return self._execution_lock

    def _log(self, category: str, message: str, level: str = "INFO"):
        evt = LogEvent(category, message, level)
        self.event_logs.append(evt)
        logger.info(f"[{evt.category}] {evt.message}")

    def update_broker(self, broker: BaseBroker):
        """Allows dynamic broker updating without server restart."""
        self.broker = broker
        mode = self.broker_mode
        b_label = "GROWW LIVE" if mode == "GROWW" else ("KITE LIVE" if mode == "KITE" else "PAPER TRADING")
        self._log("SYSTEM", f"Execution broker switched to {b_label}.", "SUCCESS" if mode != "PAPER" else "INFO")

    def _load_persistent_state(self):
        """Restores runner state and limits from data/trader_state.json if available."""
        if not self.state_file.exists():
            return
        try:
            with open(self.state_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            legacy_10 = {
                "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
                "SBIN.NS", "BHARTIARTL.NS", "LT.NS", "KOTAKBANK.NS", "ITC.NS", "TATAMOTORS.NS"
            }
            if "watchlist" in data and isinstance(data["watchlist"], list) and data["watchlist"]:
                cleaned = [s.strip().upper() for s in data["watchlist"] if s.strip()]
                if len(cleaned) == 10 and set(cleaned).issubset(legacy_10):
                    self.watchlist = list(self.DEFAULT_WATCHLIST)
                else:
                    self.watchlist = cleaned
            else:
                self.watchlist = list(self.DEFAULT_WATCHLIST)
            if "strategy_name" in data and data["strategy_name"]:
                self.strategy_name = data["strategy_name"]
            if "scan_interval_seconds" in data and data["scan_interval_seconds"] >= 5:
                self.scan_interval_seconds = int(data["scan_interval_seconds"])
            if "max_loss_inr" in data and data["max_loss_inr"] > 0:
                self.max_loss_inr = float(data["max_loss_inr"])
            if "target_profit_inr" in data and data["target_profit_inr"] > 0:
                self.target_profit_inr = float(data["target_profit_inr"])
            if "runtime_minutes" in data:
                self.runtime_minutes = max(0, int(data["runtime_minutes"]))

            now_ist = IndianMarketCalendar.now_ist()
            started_at_str = data.get("started_at")
            if started_at_str:
                try:
                    prev_start = datetime.fromisoformat(started_at_str)
                    if prev_start.date() == now_ist.date():
                        self.started_at = prev_start
                        self.accumulated_charges = float(data.get("accumulated_charges", 0.0))
                        self.accumulated_brokerage = float(data.get("accumulated_brokerage", 0.0))
                        self.accumulated_taxes = float(data.get("accumulated_taxes", 0.0))
                        self.accumulated_stt = float(data.get("accumulated_stt", 0.0))
                        self.accumulated_exchange_charges = float(data.get("accumulated_exchange_charges", 0.0))
                        self.accumulated_gst = float(data.get("accumulated_gst", 0.0))
                        self.accumulated_stamp_duty = float(data.get("accumulated_stamp_duty", 0.0))
                        self.accumulated_sebi = float(data.get("accumulated_sebi", 0.0))
                        self.cycles_completed = int(data.get("cycles_completed", 0))
                except Exception as exc:
                    logger.debug("Failed to parse saved timestamps/counters: %s", exc)
            logger.info(f"Loaded persistent trader state: was_running={self.was_running}, watchlist={len(self.watchlist)}")
        except Exception as e:
            logger.warning(f"Could not load persistent trader state: {e}")

    def _save_persistent_state(self):
        """Atomically persists runner state, limits, and accumulated charges to disk."""
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "is_running": self.is_running,
                "current_state": self.current_state,
                "watchlist": self.watchlist,
                "strategy_name": self.strategy_name,
                "scan_interval_seconds": self.scan_interval_seconds,
                "max_loss_inr": self.max_loss_inr,
                "target_profit_inr": self.target_profit_inr,
                "runtime_minutes": self.runtime_minutes,
                "accumulated_charges": round(self.accumulated_charges, 2),
                "accumulated_brokerage": round(self.accumulated_brokerage, 2),
                "accumulated_taxes": round(self.accumulated_taxes, 2),
                "accumulated_stt": round(self.accumulated_stt, 2),
                "accumulated_exchange_charges": round(self.accumulated_exchange_charges, 2),
                "accumulated_gst": round(self.accumulated_gst, 2),
                "accumulated_stamp_duty": round(self.accumulated_stamp_duty, 2),
                "accumulated_sebi": round(self.accumulated_sebi, 4),
                "cycles_completed": self.cycles_completed,
                "started_at": self.started_at.isoformat() if self.started_at else None,
                "last_updated": IndianMarketCalendar.now_ist().isoformat(),
            }
            tmp_file = self.state_file.with_suffix(".tmp")
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            tmp_file.replace(self.state_file)
        except Exception as e:
            logger.warning(f"Could not save persistent trader state: {e}")

    async def auto_resume_if_previously_running(self):
        """Automatically resumes trading loop on server start if it was left running."""
        if not self.was_running:
            return
        if self.kill_switch.is_active:
            self._log("SYSTEM", f"Auto-resume skipped: Kill switch is currently active ({self.kill_switch.reason}).", "WARNING")
            return

        now_ist = IndianMarketCalendar.now_ist()
        if self.runtime_minutes > 0 and self.started_at:
            elapsed_mins = (now_ist - self.started_at).total_seconds() / 60.0
            if elapsed_mins >= self.runtime_minutes:
                self._log("SYSTEM", f"Configured Run Time limit of {self.runtime_minutes} mins has elapsed. Auto-resume not needed.", "INFO")
                self.was_running = False
                self._save_persistent_state()
                return

        self._log("SYSTEM", "🔄 Auto-resuming autonomous trading session from persistent state...", "SUCCESS")
        await self.start(
            watchlist=self.watchlist,
            strategy=self.strategy_name,
            scan_interval=self.scan_interval_seconds,
            max_loss_inr=self.max_loss_inr,
            target_profit_inr=self.target_profit_inr,
            runtime_minutes=self.runtime_minutes,
            use_mock=self.use_mock_data,
        )

    def _strategy_key_from_label(self, label: str) -> str:
        low = (label or "").lower()
        if "vwap" in low:
            return "vwap_reversion"
        if "momentum" in low:
            return "momentum_breakout"
        if "mean" in low:
            return "mean_reversion"
        if "volatility" in low or "squeeze" in low:
            return "volatility_breakout"
        return "trend_following"

    def evaluate_autonomous_regime_allocations(
        self,
        symbols: Optional[List[str]] = None,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """Computes non-manual autonomous regime detection & per-symbol strategy selection from real market OHLCV."""
        now_ts = time.time()
        if not force_refresh and self._strategy_matrix_cache and (now_ts - self._strategy_matrix_cache_ts < 45.0):
            return self._strategy_matrix_cache

        now_ist = IndianMarketCalendar.now_ist()
        start_dt = now_ist - timedelta(days=110)
        target_syms = list(symbols or self.watchlist[:6] or ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS"])

        # Benchmark regime estimation from real ^NSEI data (zero synthetic fallback)
        market_regime_info: Dict[str, Any] = {
            "benchmark": "^NSEI",
            "regime": "UNAVAILABLE",
            "annualized_vol_pct": None,
            "trend_pct_20d": None,
            "bars_used": 0,
        }
        try:
            idx_bars = self.data_source.get_historical_bars("^NSEI", start_date=start_dt, end_date=now_ist, interval="1d")
            if idx_bars and len(idx_bars) >= 25:
                idx_df = pd.DataFrame([b.model_dump() for b in idx_bars]).set_index("timestamp")
                reg_list = self.regime_engine.classify_series_chronological(idx_df, symbol="^NSEI")
                closes = idx_df["close"].astype(float)
                ret_20 = ((float(closes.iloc[-1]) / float(closes.iloc[-21])) - 1.0) * 100.0 if len(closes) >= 21 else 0.0
                if reg_list:
                    last_reg = reg_list[-1]
                    top_conf = max(last_reg.probabilities.values()) if last_reg.probabilities else 0.0
                    market_regime_info = {
                        "benchmark": "^NSEI",
                        "regime": str(last_reg.regime_label),
                        "annualized_vol_pct": round(float(last_reg.realized_volatility_ann) * 100.0, 2),
                        "confidence": round(float(top_conf), 3),
                        "trend_pct_20d": round(ret_20, 2),
                        "latest_close": round(float(closes.iloc[-1]), 2),
                        "bars_used": len(idx_bars),
                    }
        except Exception as exc:
            logger.debug("Benchmark regime computation skipped: %s", exc)

        allocations: List[Dict[str, Any]] = []
        strategy_counts: Dict[str, int] = {}

        for sym in target_syms:
            try:
                bars = self.data_source.get_historical_bars(sym, start_date=start_dt, end_date=now_ist, interval="1d")
                if not bars or len(bars) < 25:
                    continue
                df = pd.DataFrame([b.model_dump() for b in bars]).set_index("timestamp")
                enriched = extract_features(df)
                snap = get_latest_feature_snapshot(enriched)
                strat, label, rationale = self.select_intelligent_strategy(sym, df)
                sig = strat.generate_signal(sym, enriched)
                s_key = self._strategy_key_from_label(label)
                weight = self.evolution_engine.get_strategy_weight(s_key)
                strategy_counts[label] = strategy_counts.get(label, 0) + 1

                bb_u = float(snap.get("bb_upper", 0.0))
                bb_l = float(snap.get("bb_lower", 0.0))
                bb_mid = float(snap.get("ema_20", snap.get("close", 1.0))) or 1.0
                bb_width = round((bb_u - bb_l) / bb_mid, 4)

                allocations.append(
                    {
                        "symbol": _normalize_symbol(sym),
                        "nse_symbol": sym,
                        "latest_close": round(float(bars[-1].close), 2),
                        "selected_strategy": label,
                        "strategy_key": s_key,
                        "evolution_weight": weight,
                        "signal": sig.action,
                        "signal_confidence": round(float(sig.confidence), 2),
                        "adx": round(float(snap.get("adx", 0.0)), 1),
                        "rsi_14": round(float(snap.get("rsi_14", 50.0)), 1),
                        "vol_surge": round(float(snap.get("vol_surge", 1.0)), 2),
                        "bb_width": bb_width,
                        "rationale": rationale,
                    }
                )
            except Exception as exc:
                logger.debug("Autonomous allocation skipped for %s: %s", sym, exc)

        dominant_strategy = (
            max(strategy_counts.items(), key=lambda item: item[1])[0]
            if strategy_counts
            else (self.current_strategy_label or "Autonomous Regime-Adaptive Intelligence")
        )
        if allocations:
            self.current_strategy_label = dominant_strategy

        payload = {
            "status": "OK" if (allocations or market_regime_info["bars_used"] > 0) else "FEED_UNAVAILABLE",
            "timestamp_ist": now_ist.strftime("%Y-%m-%d %H:%M:%S IST"),
            "strategy_mode": "AUTONOMOUS_REGIME_ADAPTIVE",
            "manual_selection_disabled": True,
            "dominant_strategy": dominant_strategy,
            "market_regime": market_regime_info,
            "strategy_distribution": strategy_counts,
            "allocations": allocations,
            "evolution": self.evolution_engine.get_evolution_summary(),
        }
        self._strategy_matrix_cache = payload
        self._strategy_matrix_cache_ts = now_ts
        return payload

    def select_intelligent_strategy(self, symbol: str, df: pd.DataFrame) -> tuple[Any, str, str]:
        """Dynamically identifies market regime and selects the optimal quantitative strategy."""
        try:
            enriched = extract_features(df)
            snap = get_latest_feature_snapshot(enriched)

            adx = snap.get("adx", 20.0)
            vol_surge = snap.get("vol_surge", 1.0)
            rsi = snap.get("rsi_14", 50.0)
            bb_upper = snap.get("bb_upper", 0.0)
            bb_lower = snap.get("bb_lower", 0.0)
            close = snap.get("close", 0.0)
            bb_mid = snap.get("ema_20", close)
            bb_width = (bb_upper - bb_lower) / bb_mid if bb_mid > 0 else 0.1

            # 1. Volatility Squeeze / Expansion Regime
            if bb_width <= 0.045:
                return (
                    self.strategies["volatility_breakout"],
                    "Volatility Breakout (Squeeze)",
                    f"Volatility Compression Squeeze (BB Width: {bb_width:.3f} <= 0.045)",
                )

            # 2. VWAP Institutional Overextension Mean Reversion Regime
            vwap = snap.get("vwap", close)
            vwap_dev = abs(close - vwap) / vwap if vwap > 0 else 0.0
            if vwap_dev >= 0.012 and (rsi <= 35 or rsi >= 65) and vol_surge >= 1.15:
                return (
                    self.strategies["vwap_reversion"],
                    "VWAP Institutional Reversion",
                    f"Institutional Overextension from VWAP ({vwap_dev*100:.1f}%, RSI: {rsi:.1f}, Vol: {vol_surge:.1f}x)",
                )

            # 3. Momentum & High Volume Breakout Regime
            if vol_surge >= 1.5:
                return (
                    self.strategies["momentum_breakout"],
                    "Momentum Breakout (Surge)",
                    f"Volume Breakout Surge ({vol_surge:.2f}x 20-SMA Volume)",
                )

            # 4. Range-bound Mean Reversion Regime
            if adx < 22 and (rsi <= 32 or rsi >= 68):
                return (
                    self.strategies["mean_reversion"],
                    "Mean Reversion (Oversold/Overbought)",
                    f"Mean Reversion Regime (ADX {adx:.1f} < 22, RSI {rsi:.1f})",
                )

            # 5. Directional Trend Following Regime
            return (
                self.strategies["trend_following"],
                "Trend Following (Dual EMA + Supertrend)",
                f"Directional Trend Following (Dual EMA 20/50 + Supertrend, ADX: {adx:.1f})",
            )
        except Exception as e:
            logger.warning(f"Error in intelligent strategy selection for {symbol}: {e}")
            return (
                self.strategies["trend_following"],
                "Trend Following (Dual EMA + Supertrend)",
                "Default Trend Following fallback",
            )

    def _resolve_forced_strategy(self):
        name = (self.strategy_name or "").strip().lower()
        if not name or "auto" in name or "adaptive" in name:
            return None
        return self._get_strategy(name)

    def _get_strategy(self, name: str):
        name = name.lower()
        if "vwap" in name:
            return self.strategies["vwap_reversion"]
        elif "momentum" in name:
            return self.strategies["momentum_breakout"]
        elif "mean" in name:
            return self.strategies["mean_reversion"]
        elif "volatility" in name or "squeeze" in name:
            return self.strategies["volatility_breakout"]
        return self.strategies["trend_following"]

    async def start(
        self,
        watchlist: Optional[List[str]] = None,
        strategy: Optional[str] = None,
        scan_interval: Optional[int] = None,
        max_loss_inr: Optional[float] = None,
        target_profit_inr: Optional[float] = None,
        runtime_minutes: Optional[int] = None,
        use_mock: bool = False,
    ) -> Dict[str, Any]:
        """Starts continuous background trading loop with risk and duration limits."""
        if self.is_running:
            return {"status": "ALREADY_RUNNING", "message": "Autonomous trading loop is already running."}

        if watchlist:
            self.watchlist = [s.strip().upper() for s in watchlist if s.strip()]
            if not self.watchlist:
                self.watchlist = list(self.DEFAULT_WATCHLIST)

        if strategy and strategy.strip().lower() not in ("auto", "autonomous", "autonomous regime-adaptive intelligence"):
            self.strategy_name = strategy
        else:
            self.strategy_name = "Autonomous Regime-Adaptive Intelligence"

        if scan_interval and scan_interval >= 5:
            self.scan_interval_seconds = scan_interval

        if max_loss_inr is not None and max_loss_inr > 0:
            self.max_loss_inr = max_loss_inr
        if target_profit_inr is not None and target_profit_inr > 0:
            self.target_profit_inr = target_profit_inr
        if runtime_minutes is not None:
            self.runtime_minutes = max(0, runtime_minutes)

        # Check Indian Market Timings
        now_ist = IndianMarketCalendar.now_ist()
        is_market_open = IndianMarketCalendar.is_market_open(now_ist)
        if not is_market_open and not use_mock:
            curr_str = now_ist.strftime("%H:%M:%S IST")
            day_str = now_ist.strftime("%A")
            if not IndianMarketCalendar.is_trading_day(now_ist):
                err_msg = f"Cannot start trading: Today is {day_str} (NSE Closed / Weekend / Holiday). NSE trading hours are 09:15 to 15:30 IST, Monday to Friday."
            else:
                err_msg = f"Cannot start trading: Market is CLOSED right now ({curr_str}). Regular NSE trading hours are 09:15 to 15:30 IST."

            self._log("SYSTEM", f"⛔ {err_msg}", "ERROR")
            return {
                "status": "ERROR_MARKET_CLOSED",
                "message": err_msg,
                "is_market_open": False,
            }

        is_paper_broker = self.broker.__class__.__name__ == "PaperBroker"
        if not use_mock and not is_paper_broker and settings.research.research_mode and not settings.research.allow_live_execution:
            lock_msg = (
                "Live broker execution is disabled while RESEARCH_MODE=true and ALLOW_LIVE_EXECUTION=false. "
                "Use paper simulation or explicitly authorize live execution in configuration."
            )
            self._log("RISK", f"🛡️ {lock_msg}", "WARNING")
            return {
                "status": "ERROR_RESEARCH_MODE_LOCKED",
                "message": lock_msg,
            }

        self.use_mock_data = use_mock
        self.is_running = True
        self.was_running = True
        self.started_at = now_ist
        self.current_state = "RUNNING"
        self._save_persistent_state()

        dur_text = f"{self.runtime_minutes} mins" if self.runtime_minutes > 0 else "Full Session"
        self._log(
            "SYSTEM",
            f"🟢 Trading Started | {len(self.watchlist)} NSE Stocks | Max Loss: ₹{self.max_loss_inr:,.0f} | Profit Goal: ₹{self.target_profit_inr:,.0f} | Duration: {dur_text}",
            "SUCCESS",
        )

        self._task = asyncio.create_task(self._main_loop())
        self._position_monitor_task = asyncio.create_task(self._fast_position_monitor_loop())
        return {"status": "STARTED", "message": "Autonomous trading started successfully."}

    async def stop(self) -> Dict[str, Any]:
        """Gracefully stops the continuous background trading loop."""
        if not self.is_running:
            return {"status": "ALREADY_STOPPED", "message": "Autonomous trading is not running."}

        self.is_running = False
        self.was_running = False
        self.current_state = "STOPPED"
        self._save_persistent_state()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

        if self._position_monitor_task:
            self._position_monitor_task.cancel()
            try:
                await self._position_monitor_task
            except asyncio.CancelledError:
                pass
            self._position_monitor_task = None

        self._log("SYSTEM", "🛑 Autonomous Trading gracefully stopped by operator.", "WARNING")
        return {"status": "STOPPED", "message": "Autonomous trading stopped."}

    async def _main_loop(self):
        """Continuous execution loop running indefinitely until cancelled."""
        while self.is_running:
            try:
                now_ist = IndianMarketCalendar.now_ist()
                self.last_scan_at = now_ist

                # 1. Kill Switch Check
                if self.kill_switch.is_active:
                    self.current_state = "HALTED_KILL_SWITCH"
                    self._log("RISK", f"🚨 Emergency Kill Switch is ACTIVE ({self.kill_switch.reason}). Skipping scan cycle.", "ERROR")
                    await self._sleep_interruptible(10)
                    continue

                # 2. Broker Authentication Gate
                if hasattr(self.broker, "is_authenticated") and not self.broker.is_authenticated:
                    self.current_state = "HALTED_AUTH_REQUIRED"
                    auth_err = getattr(self.broker, "_last_auth_error", "") or "API token expired or invalid"
                    self._log("GROWW", f"⚠️ Groww authentication required ({auth_err}). Pausing scan cycle. Update daily Access Token in Settings to resume.", "WARNING")
                    await self._sleep_interruptible(15)
                    continue

                # 2. Check Run Time Duration Limit
                if self.runtime_minutes > 0 and self.started_at:
                    elapsed_mins = (now_ist - self.started_at).total_seconds() / 60.0
                    if elapsed_mins >= self.runtime_minutes:
                        self._log("SYSTEM", f"⏰ Configured Run Time limit of {self.runtime_minutes} minutes reached. Stopping autonomous trading.", "SUCCESS")
                        await self.stop()
                        break

                # 3. Check Max Loss & Target Profit Limits against Groww Wallet P&L
                port = self.broker.get_portfolio_state()
                
                # Integration of Rust/Python Complex Algorithmic Analytics
                self.sklearn_gbm = SklearnHistogramGBMClassifier()
                
                if self.max_loss_inr > 0 and port.daily_total_pnl <= -self.max_loss_inr:
                    self._log("RISK", f"🚨 Max Loss Limit reached (₹{port.daily_total_pnl:,.2f} <= -₹{self.max_loss_inr:,.2f})! Halting to preserve capital.", "ERROR")
                    self.kill_switch.trigger(f"Max Loss Limit reached: ₹{port.daily_total_pnl:,.2f}")
                    await self.stop()
                    break

                if self.target_profit_inr > 0 and port.daily_total_pnl >= self.target_profit_inr:
                    self._log("RISK", f"🎯 Target Profit Goal reached (₹{port.daily_total_pnl:,.2f} >= ₹{self.target_profit_inr:,.2f})! Halting to lock in gains.", "SUCCESS")
                    await self.stop()
                    break

                # 4. Position Management & Exit Checks (SL, Target, Trailing Stop, 15:15 IST Square-off)
                await self._manage_active_positions(now_ist)

                # 3. Market Timing Gate
                is_market_open = IndianMarketCalendar.is_market_open(now_ist)
                is_entry_allowed = IndianMarketCalendar.is_entry_allowed(now_ist)

                if not is_market_open and not self.use_mock_data:
                    self.current_state = "STANDBY_MARKET_CLOSED"
                    await self._sleep_interruptible(min(self.scan_interval_seconds, 60))
                    continue

                self.current_state = "RUNNING"

                # 4. Sub-Second Whole-Market News & Macro Sentiment Analysis (< 1 sec)
                news = None if self.use_mock_data else await asyncio.to_thread(self.market_news.fetch_market_news)
                if news and news.get("top_headlines"):
                    top_h = news["top_headlines"][0]
                    time_desc = f"{news.get('elapsed_ms', 0):.0f}ms" if not news.get("cached") else "< 1ms (live cache)"
                    self._log("NEWS", f"📰 WHOLE-MARKET NEWS ({time_desc} | Sentiment: {news.get('sentiment')} {news.get('score'):+.2f}): {top_h}", "INFO")

                # 5. Whole-Market Intelligent Screening:
                # Calculate available buying power (with 5x MIS intraday leverage)
                port_state = self.broker.get_portfolio_state()
                avail_cash = max(0.0, port_state.cash)

                # Capital Adequacy Gate: Ensure enough cash to cover minimum margin plus fees buffer (₹30)
                if avail_cash < 30.0 and not self.use_mock_data:
                    self._log(
                        "GROWW",
                        f"⚠️ Available cash in Groww wallet is ₹{avail_cash:.2f} (Below minimum ₹30.00 required for trade margin + fees buffer). Pausing new entries until account is funded.",
                        "WARNING",
                    )
                    await self._sleep_interruptible(min(self.scan_interval_seconds, 60))
                    continue

                # Reserve ₹25 buffer for fees so screener max_price strictly fits within usable capital
                usable_cash = max(0.0, avail_cash - 25.0) if not self.use_mock_data else avail_cash
                buying_power = usable_cash * 5.0  # 5x intraday MIS leverage

                # Determine universe to scan:
                # If operator provided a small custom watchlist (<15 stocks), respect it; otherwise screen whole 50+ broad NSE market
                use_custom_watchlist = bool(self.watchlist) and len(self.watchlist) < 15 and (set(self.watchlist) != set(self.DEFAULT_WATCHLIST))
                universe_pool = self.watchlist if use_custom_watchlist else self.market_scanner.BROAD_NSE_UNIVERSE

                # Fast batch screen: filter by buying power and rank by momentum score in ~2 seconds
                max_price = buying_power if buying_power > 0 else (5000.0 if self.use_mock_data else 0.0)
                if max_price <= 0 and not self.use_mock_data:
                    self._log("RISK", f"⚠️ Buying power is ₹0.00 (Usable cash: ₹{usable_cash:.2f}). Skipping scan cycle.", "INFO")
                    await self._sleep_interruptible(min(self.scan_interval_seconds, 30))
                    continue

                candidates = await asyncio.to_thread(
                    self.market_scanner.scan_market,
                    max_price_inr=max_price,
                    top_n=25,
                    universe=universe_pool,
                    use_mock=self.use_mock_data,
                )

                # Dynamic Multi-Tier Whole-Market Exploration:
                # 1. Take top 2 highest-momentum candidates from screener
                top_momentum = [c["symbol"] for c in (candidates or [])[:2]]

                # 2. Take 4 rotating candidates from the broad universe so EVERY stock is explored across cycles
                batch_size = 4
                n_stocks = len(universe_pool)
                rot_start = self._universe_scan_offset % n_stocks
                rotating_slice = [universe_pool[(rot_start + i) % n_stocks] for i in range(batch_size)]
                self._universe_scan_offset = (rot_start + batch_size) % n_stocks

                # Combine uniquely
                combined: List[str] = []
                for s in top_momentum + rotating_slice:
                    if s not in combined:
                        combined.append(s)

                now_ts = time.time()
                available_symbols = [s for s in combined if now_ts >= self._symbol_cooldown.get(_normalize_symbol(s), 0.0)]
                if not available_symbols:
                    available_symbols = sorted(combined, key=lambda s: self._symbol_cooldown.get(_normalize_symbol(s), 0.0))

                symbols_to_evaluate = available_symbols[:6]
                names_preview = ", ".join([s.replace(".NS", "") for s in symbols_to_evaluate])
                self._log("GROWW", f"⚡ WHOLE-MARKET ROTATION: Scanned {len(universe_pool)} stocks. Evaluating setups: {names_preview}", "INFO")

                # Evaluate selected top opportunities in parallel for sub-2-second execution
                forced_strat = self._resolve_forced_strategy()
                eval_tasks = [
                    self._evaluate_symbol_safe(sym, now_ist, is_entry_allowed, strategy=forced_strat)
                    for sym in symbols_to_evaluate[:6]
                ]
                eval_results = await asyncio.gather(*eval_tasks, return_exceptions=True)
                for res_err in eval_results:
                    if isinstance(res_err, Exception):
                        logger.error(f"Error in evaluation task: {res_err}", exc_info=True)
                        self._log("SYSTEM", f"⚠️ Candidate evaluation error: {res_err}", "WARNING")

                self.current_symbol = None
                self.cycles_completed += 1
                self._save_persistent_state()

            except asyncio.CancelledError:
                break
            except Exception as e:
                self._log("SYSTEM", f"Error in autonomous loop cycle: {e}", "ERROR")

            # Sleep until next scan cycle
            await self._sleep_interruptible(self.scan_interval_seconds)

    async def _fast_position_monitor_loop(self):
        """Dedicated high-frequency position monitor loop running every 1.5 seconds.
        
        Decoupled from the 15-45s screening/analysis cycle to ensure Stop-Loss,
        Profit Target, Trailing Breakeven Locks, and 15:15 IST Square-off are executed
        with sub-second responsiveness.
        """
        while self.is_running:
            try:
                now_ist = IndianMarketCalendar.now_ist()
                port = self.broker.get_portfolio_state()
                has_open = bool(port.positions and any(p.quantity != 0 for p in port.positions.values()))
                if has_open:
                    await self._manage_active_positions(now_ist)
                    await asyncio.sleep(1.5)
                else:
                    await asyncio.sleep(2.0)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in fast position monitor loop: {e}", exc_info=True)
                await asyncio.sleep(2.0)

    async def _manage_active_positions(self, now_ist: datetime):
        """Monitors and enforces exits (Stop-Loss, Target, Trailing Exit, 15:15 IST MIS Square-off)."""
        portfolio = self.broker.get_portfolio_state()
        if not portfolio.positions:
            return

        now_ts = time.time()
        if self._last_position_log_ts == 0.0 or (now_ts - self._last_position_log_ts >= 30.0):
            active_list = []
            for s, p in portfolio.positions.items():
                if p.quantity != 0:
                    c_p = p.current_price if p.current_price > 0 else p.average_entry_price
                    p_pnl = (c_p - p.average_entry_price) * p.quantity if p.quantity > 0 else (p.average_entry_price - c_p) * abs(p.quantity)
                    active_list.append(f"{s} ({p.quantity} @ ₹{p.average_entry_price:,.2f} | LTP ₹{c_p:,.2f} | P&L: {'+' if p_pnl>=0 else ''}₹{p_pnl:,.2f})")
            if active_list:
                self._log("POSITIONS", f"📊 TRACKING POSITIONS: {', '.join(active_list)}", "INFO")
                self._last_position_log_ts = now_ts

        for sym, pos in list(portfolio.positions.items()):
            if pos.quantity == 0:
                continue

            norm_sym = _normalize_symbol(sym)
            if norm_sym in self._in_flight_symbols:
                continue

            # Fetch fresh real-time price using live quote for sub-second accuracy
            current_price = 0.0
            try:
                quote = (self.mock_source if self.use_mock_data else self.data_source).get_quote(sym)
                if quote and quote.last_price > 0:
                    current_price = quote.last_price
            except Exception as exc:
                logger.debug("Quote lookup skipped for %s: %s", sym, exc)

            if current_price <= 0:
                current_price = pos.current_price

            if current_price <= 0:
                try:
                    bars = (self.mock_source if self.use_mock_data else self.data_source).get_historical_bars(sym, limit=1)
                    if bars:
                        current_price = bars[-1].close
                except Exception as exc:
                    logger.debug("Fallback bar close lookup skipped for %s: %s", sym, exc)

            if current_price <= 0:
                current_price = pos.average_entry_price

            is_sqoff = IndianMarketCalendar.is_squareoff_time(now_ist)
            exit_order = self.exit_manager.evaluate_position_exits(
                position=pos,
                current_price=current_price,
                force_eod_squareoff=is_sqoff,
                current_time=now_ist,
            )

            if exit_order:
                async with self.lock:
                    if norm_sym in self._in_flight_symbols:
                        continue
                    self._in_flight_symbols.add(norm_sym)
                    try:
                        clean_sym = _normalize_symbol(sym)
                        filled = await asyncio.to_thread(self.broker.place_order, exit_order)
                        exit_p = current_price if current_price > 0 else pos.average_entry_price
                        pnl = (exit_p - pos.average_entry_price) * pos.quantity if pos.quantity > 0 else (pos.average_entry_price - exit_p) * abs(pos.quantity)
                        exit_side = "SELL" if pos.quantity > 0 else "BUY"

                        # Track statutory taxes & brokerage for realized closed trade only when accepted by broker
                        if filled.status in (OrderStatus.SUBMITTED, OrderStatus.FILLED):
                            qty = abs(pos.quantity)
                            is_short = pos.quantity < 0
                            costs = self.cost_calculator.calculate_roundtrip_costs(
                                quantity=qty,
                                entry_price=pos.average_entry_price,
                                exit_price=exit_p,
                                is_short=is_short,
                                product=pos.product,
                            )
                            net_pnl = pnl - costs["total_charges"]
                            self._record_order_event(
                                filled,
                                strategy=self.current_strategy_label or self.strategy_name,
                                reason="15:15_MIS_SQUAREOFF" if is_sqoff else "STOP_OR_TARGET",
                                net_pnl=net_pnl,
                                charges=costs["total_charges"],
                            )
                            net_pnl_str = f"+₹{net_pnl:,.2f}" if net_pnl >= 0 else f"-₹{abs(net_pnl):,.2f}"
                            gross_pnl_str = f"+₹{pnl:,.2f}" if pnl >= 0 else f"-₹{abs(pnl):,.2f}"

                            self._log(
                                "EXIT",
                                f"🔔 EXIT EXECUTED: {clean_sym} | {exit_side} {qty} shares @ ₹{exit_p:,.2f} | Net P&L: {net_pnl_str} (Gross {gross_pnl_str} - ₹{costs['total_charges']:.2f} Groww charges & taxes)",
                                "SUCCESS" if net_pnl >= 0 else "WARNING",
                            )
                            self.accumulated_charges += costs["total_charges"]
                            self.accumulated_brokerage += costs["brokerage"]
                            self.accumulated_taxes += (costs["total_charges"] - costs["brokerage"])
                            self.accumulated_stt += costs["stt"]
                            self.accumulated_exchange_charges += costs["exchange_charges"]
                            self.accumulated_gst += costs["gst"]
                            self.accumulated_stamp_duty += costs["stamp_duty"]
                            self.accumulated_sebi += (costs["sebi_charges"] + costs.get("ipft_charges", 0.0))
                            self._save_persistent_state()

                            # Evolve strategy metrics on trade completion
                            side_str = "BUY" if pos.quantity > 0 else "SELL"
                            exit_reason = "15:15_MIS_SQUAREOFF" if is_sqoff else "STOP_OR_TARGET"
                            self.evolution_engine.record_completed_trade(
                                symbol=clean_sym,
                                strategy_key=self.current_strategy_label or "trend_following",
                                side=side_str,
                                quantity=qty,
                                entry_price=pos.average_entry_price,
                                exit_price=exit_p,
                                pnl=pnl,
                                exit_reason=exit_reason,
                                product=pos.product.value if hasattr(pos.product, "value") else str(pos.product),
                            )
                        else:
                            self._symbol_cooldown[norm_sym] = time.time() + 60.0
                            rej_str = filled.rejection_reason or "Broker rejected exit order"
                            if "auth" in rej_str.lower() or "token" in rej_str.lower():
                                self._log(
                                    "GROWW",
                                    f"❌ EXIT REJECTED for {clean_sym}: Groww Access Token is expired or invalid. Update token in Settings.",
                                    "ERROR",
                                )
                            else:
                                self._log(
                                    "GROWW",
                                    f"❌ EXIT REJECTED by Groww for {clean_sym} (Cooldown 60s): {rej_str}",
                                    "ERROR",
                                )
                    finally:
                        self._in_flight_symbols.discard(norm_sym)

    async def _evaluate_symbol_safe(
        self,
        symbol: str,
        now_ist: datetime,
        is_entry_allowed: bool,
        strategy: Any = None,
    ):
        """Safely evaluates a single symbol candidate without breaking concurrent batch execution."""
        if not self.is_running:
            return
        norm_sym = _normalize_symbol(symbol)
        now_ts = time.time()
        cooldown_until = self._symbol_cooldown.get(norm_sym, 0.0)
        if now_ts < cooldown_until:
            logger.debug(f"Skipping {norm_sym}: on cooldown for another {int(cooldown_until - now_ts)}s")
            return
        self.current_symbol = symbol
        try:
            await self._evaluate_symbol(symbol, strategy, now_ist, is_entry_allowed)
        except Exception as e_sym:
            logger.warning(f"Skipping symbol {symbol} due to evaluation error: {e_sym}")
            self._log("STRATEGY", f"⚠️ Error evaluating {norm_sym}: {e_sym}", "WARNING")

    async def _evaluate_symbol(
        self,
        symbol: str,
        arg2: Any = None,
        arg3: Any = None,
        arg4: Any = None,
    ):
        """Evaluates single symbol through the complete 10-layer pipeline.
        
        Supports both signatures:
        _evaluate_symbol(symbol, now_ist, is_entry_allowed)
        _evaluate_symbol(symbol, strategy, now_ist, is_entry_allowed)
        """
        if isinstance(arg2, datetime):
            now_ist = arg2
            is_entry_allowed = bool(arg3)
            strategy = None
        else:
            strategy = arg2
            now_ist = arg3 if isinstance(arg3, datetime) else IndianMarketCalendar.now_ist()
            is_entry_allowed = bool(arg4) if arg4 is not None else IndianMarketCalendar.is_entry_allowed(now_ist)

        norm_sym = _normalize_symbol(symbol)
        if norm_sym in self._in_flight_symbols:
            return

        if hasattr(self.broker, "is_authenticated") and not self.broker.is_authenticated:
            return

        end_dt = now_ist
        start_dt = end_dt - timedelta(days=60)

        # 1. Market Data Fetch
        if self.use_mock_data:
            bars = await asyncio.to_thread(self.mock_source.get_historical_bars, symbol.split(".")[0], start_date=start_dt, end_date=end_dt)
        else:
            is_market_active = IndianMarketCalendar.is_market_open(now_ist)
            if is_market_active:
                # Use live 5m intraday bars during active market hours for real-time responsiveness
                intraday_start = now_ist - timedelta(days=5)
                bars = await asyncio.to_thread(self.data_source.get_historical_bars, symbol, start_date=intraday_start, end_date=now_ist, interval="5m")
                if not bars or len(bars) < 20:
                    bars = await asyncio.to_thread(self.data_source.get_historical_bars, symbol, start_date=start_dt, end_date=end_dt, interval="1d")
            else:
                bars = await asyncio.to_thread(self.data_source.get_historical_bars, symbol, start_date=start_dt, end_date=end_dt, interval="1d")

        if not bars or len(bars) < 20:
            return

        records = [b.model_dump() for b in bars]
        df = pd.DataFrame(records)
        df.set_index("timestamp", inplace=True)

        # 2. Autonomous Regime Identification & Multi-Strategy Opportunity Exploration
        signal: StrategySignal
        if strategy is None:
            strat, strat_label, rationale = self.select_intelligent_strategy(symbol, df)
            self.current_strategy_label = strat_label
            signal = strat.generate_signal(symbol, df)

            # If primary regime strategy gave HOLD, explore alternative high-edge strategies in priority order
            if signal.action == "HOLD":
                ranked_strats = sorted(
                    [
                        ("vwap_reversion", self.strategies["vwap_reversion"], "VWAP Institutional Reversion"),
                        ("momentum_breakout", self.strategies["momentum_breakout"], "Momentum Breakout (Surge)"),
                        ("trend_following", self.strategies["trend_following"], "Trend Following (Dual EMA + Supertrend)"),
                        ("volatility_breakout", self.strategies["volatility_breakout"], "Volatility Breakout (Squeeze)"),
                        ("mean_reversion", self.strategies["mean_reversion"], "Mean Reversion (Oversold/Overbought)"),
                    ],
                    key=lambda item: self.evolution_engine.get_strategy_weight(item[0]),
                    reverse=True
                )
                for _s_key, s_obj, s_name in ranked_strats:
                    if s_obj == strat:
                        continue
                    alt_signal = s_obj.generate_signal(symbol, df)
                    if alt_signal.action in ("BUY", "SELL"):
                        strat = s_obj
                        strat_label = s_name
                        signal = alt_signal
                        self.current_strategy_label = s_name
                        logger.info(f"Multi-strategy exploration activated: {s_name} found active {alt_signal.action} for {norm_sym}")
                        break
        else:
            strat = strategy
            strat_label = getattr(strat, "name", "Configured Strategy")
            signal = strat.generate_signal(symbol, df)

        last_price = bars[-1].close
        if signal.action == "HOLD":
            self._symbol_cooldown[norm_sym] = time.time() + 90.0
            self._log("STRATEGY", f"🔍 {norm_sym} (₹{last_price:.2f}) [{strat_label}]: Signal HOLD (Awaiting breakout confirmation)", "INFO")
            return

        # Check entry window
        if not is_entry_allowed and not self.use_mock_data:
            self._log("TIMING", f"⏳ {norm_sym}: Signal {signal.action} generated but outside entry window (09:15 - 15:15 IST)", "WARNING")
            return

        # Cash segment: only allow naked short sell during market hours as MIS
        is_market_open = IndianMarketCalendar.is_market_open(now_ist)
        if signal.action == "SELL" and not is_market_open and not self.use_mock_data:
            self._log("TIMING", f"⏳ {norm_sym}: Intraday Short SELL requires active market hours", "WARNING")
            return

        # Real-time symbol news catalyst check (< 1ms)
        sym_news = self.market_news.get_symbol_news(symbol)
        signal.indicators["macro_sentiment"] = sym_news.get("market_sentiment", "NEUTRAL")
        signal.indicators["has_news_catalyst"] = sym_news.get("has_breaking_news", False)

        # 3. Gemini AI Analysis
        ai_decision = await asyncio.to_thread(self.ai_analyst.analyze, symbol, signal.indicators, proposed_signal=signal)

        # 4. Confidence Consensus Gatekeeper
        consensus_ok, consensus_reason = self.confidence_filter.evaluate(signal, ai_decision)
        if not consensus_ok:
            self._symbol_cooldown[norm_sym] = time.time() + 90.0
            self._log("AI", f"🛡️ AI CONSENSUS: {norm_sym} ({consensus_reason})", "INFO")
            return

        # 5. Position Sizing
        portfolio = self.broker.get_portfolio_state()
        order_product = ProductType.MIS if is_market_open else ProductType.CNC
        qty, risk_amt, size_reason = self.risk_engine.position_sizer.calculate_quantity(
            symbol=symbol,
            entry_price=last_price,
            stop_loss_price=signal.suggested_stop_loss,
            portfolio=portfolio,
            bar_volume=bars[-1].volume,
            product=order_product,
        )

        if qty > 0:
            strat_key = "vwap_reversion" if "vwap" in strat_label.lower() else (
                "momentum_breakout" if "momentum" in strat_label.lower() else (
                    "mean_reversion" if "mean" in strat_label.lower() else (
                        "volatility_breakout" if "volatility" in strat_label.lower() else "trend_following"
                    )
                )
            )
            macro_sent = sym_news.get("market_sentiment", "BULLISH")
            risk_mult = self.evolution_engine.get_risk_multiplier(strat_key, market_sentiment=macro_sent)
            if risk_mult != 1.0:
                adj_qty = max(1, int(round(qty * risk_mult)))
                logger.info(f"Evolution risk multiplier ({risk_mult:.2f}x) scaled qty {qty} -> {adj_qty} for {norm_sym}")
                qty = adj_qty

        if qty <= 0:
            self._symbol_cooldown[norm_sym] = time.time() + 60.0
            self._log("RISK", f"⚠️ Capital sizing for {norm_sym} (₹{last_price:.2f}): 0 shares ({size_reason} | Avail Cash: ₹{portfolio.cash:,.2f})", "WARNING")
            logger.info(f"Position sizing for {symbol} returned qty=0: {size_reason}")
            return

        # 5b. Cost-Adjusted Target Calculation:
        # Estimate roundtrip transaction friction so target placement accounts for statutory charges
        min_net_profit_floor = max(2.50, 0.003 * last_price * qty)
        est_target = signal.suggested_target if signal.suggested_target > 0 else (last_price * 1.01 if signal.action == "BUY" else last_price * 0.99)
        est_costs = self.cost_calculator.calculate_roundtrip_costs(
            quantity=qty,
            entry_price=last_price,
            exit_price=est_target,
            is_short=(signal.action == "SELL"),
            product=order_product,
        )
        total_roundtrip_charges = est_costs.get("total_charges", 2.0)
        min_required_pts = round((total_roundtrip_charges + min_net_profit_floor) / qty, 2)

        if signal.action == "BUY":
            strat_pts = max(0.0, signal.suggested_target - last_price)
            fee_adjusted_target = round(last_price + max(strat_pts, min_required_pts), 2)
        else:
            strat_pts = max(0.0, last_price - signal.suggested_target)
            fee_adjusted_target = round(last_price - max(strat_pts, min_required_pts), 2)

        order = Order(
            order_id=f"AUTO_{int(datetime.now().timestamp())}_{norm_sym}",
            symbol=symbol,
            side=OrderSide.BUY if signal.action == "BUY" else OrderSide.SELL,
            order_type=OrderType.MARKET,
            product=order_product,
            quantity=qty,
            price=last_price,
            stop_loss=signal.suggested_stop_loss,
            target_price=fee_adjusted_target,
        )

        # 6. Independent Risk Engine Hard Veto + Broker Quote/Instrument Verification
        instrument = (
            self.mock_source.get_instrument(symbol)
            if self.use_mock_data
            else self.data_source.get_instrument(symbol, price=last_price)
        )
        live_quote = None
        if not self.use_mock_data and self.broker_mode == "GROWW" and hasattr(self.broker, "get_quote"):
            try:
                live_quote, _q_meta = await asyncio.to_thread(self.broker.get_quote, symbol)
                if live_quote is not None and live_quote.last_price > 0:
                    last_price = live_quote.last_price
                    order.price = last_price
                if hasattr(self.broker, "get_instrument"):
                    gw_inst = await asyncio.to_thread(self.broker.get_instrument, symbol)
                    if gw_inst is not None:
                        instrument = gw_inst
            except Exception as exc:
                logger.debug("Groww quote/instrument enrichment skipped for %s: %s", symbol, exc)

        if hasattr(self.broker, "validate_order") and not self.use_mock_data:
            val_res = self.broker.validate_order(order, instrument=instrument)
            if not val_res.valid:
                msg = f"Broker payload validation rejected order: {'; '.join(val_res.errors)}"
                order.status = OrderStatus.REJECTED
                order.rejection_reason = msg
                self._record_order_event(order, strategy=strat_label, reason=msg)
                self._log("RISK", f"🛡️ {msg}", "WARNING")
                return
            if val_res.snapped_price > 0:
                order.price = val_res.snapped_price

        risk_decision = self.risk_engine.evaluate_order(
            order=order,
            portfolio=portfolio,
            instrument=instrument,
            quote=live_quote,
            context={"is_live_broker": self.broker_mode != "PAPER"},
            skip_market_hours=self.use_mock_data,
        )

        if not risk_decision.approved:
            self._symbol_cooldown[norm_sym] = time.time() + 90.0
            order.status = OrderStatus.REJECTED
            order.rejection_reason = risk_decision.reason
            self._record_order_event(order, strategy=strat_label, reason=risk_decision.reason)
            self._log("RISK", f"🛡️ Order for {norm_sym} rejected by risk engine: {risk_decision.reason}", "WARNING")
            return

        # 7. Broker Execution (Groww or Paper) with Mutex & In-Flight Tracking
        clean_name = _normalize_symbol(order.symbol)
        leverage_str = "5x Intraday (MIS)" if order.product == ProductType.MIS else "1x Delivery (CNC)"
        val_inr = order.quantity * order.price
        async with self.lock:
            if norm_sym in self._in_flight_symbols:
                return
            self._in_flight_symbols.add(norm_sym)
            try:
                # Re-verify live cash adequacy inside mutex before sending order to broker
                if not self.use_mock_data:
                    fresh_port = self.broker.get_portfolio_state()
                    order_lev = 5.0 if order.product == ProductType.MIS else 1.0
                    needed_margin = (order.quantity * order.price) / order_lev
                    fees_buf = 20.0
                    total_req = needed_margin + fees_buf
                    if fresh_port.cash < total_req:
                        self._symbol_cooldown[norm_sym] = time.time() + 90.0
                        msg = f"Insufficient available cash (Need ₹{total_req:.2f} incl ₹{fees_buf:.0f} fees, Have ₹{fresh_port.cash:.2f})."
                        order.status = OrderStatus.REJECTED
                        order.rejection_reason = msg
                        self._record_order_event(order, strategy=strat_label, reason=msg)
                        self._log("RISK", f"⚠️ Order placement skipped for {clean_name}: {msg}", "WARNING")
                        return

                executed = await asyncio.to_thread(self.broker.place_order, order)
                if executed.status in (OrderStatus.SUBMITTED, OrderStatus.FILLED):
                    self._symbol_cooldown.pop(norm_sym, None)
                    self._record_order_event(executed, strategy=strat_label, reason=f"AI {ai_decision.confidence:.0%} | {strat_label}")
                    exec_tag = "GROWW LIVE ORDER" if self.broker_mode == "GROWW" else ("KITE LIVE ORDER" if self.broker_mode == "KITE" else "PAPER SIMULATION ORDER")
                    self._log(
                        "TRADE",
                        f"[{exec_tag}] {executed.side.value} {qty} {clean_name} @ ₹{float(executed.average_fill_price or order.price):,.2f} (Val: ₹{val_inr:,.2f}) | {leverage_str} | ID: {executed.order_id}",
                        "SUCCESS",
                    )
                else:
                    self._symbol_cooldown[norm_sym] = time.time() + 180.0
                    rej_msg = executed.rejection_reason or "Broker rejected order"
                    self._record_order_event(executed, strategy=strat_label, reason=rej_msg)
                    rej_lower = rej_msg.lower()
                    if "auth" in rej_lower or "token" in rej_lower:
                        self._log("GROWW", f"❌ ORDER NOT PLACED for {clean_name}: Groww session expired/invalid. Update credentials in Groww API panel.", "ERROR")
                    elif "unregistered ip" in rej_lower or "whitelist" in rej_lower:
                        pub_ip = getattr(self.broker, "_public_ip", None) or "active IP"
                        self._log("GROWW", f"❌ ORDER NOT PLACED for {clean_name}: IP not whitelisted ({pub_ip}).", "WARNING")
                    elif any(w in rej_lower for w in ("insufficient", "funds", "margin", "balance")):
                        self._log("GROWW", f"❌ ORDER NOT PLACED for {clean_name}: Insufficient funds ({rej_msg}).", "WARNING")
                    else:
                        self._log("GROWW", f"❌ BROKER REJECTION for {clean_name} (Cooldown 3m): {rej_msg}", "ERROR")
            finally:
                self._in_flight_symbols.discard(norm_sym)

    async def _sleep_interruptible(self, seconds: int):
        """Sleeps in 1-second chunks so operator stop is instant."""
        for _ in range(int(seconds)):
            if not self.is_running:
                break
            await asyncio.sleep(1)

    def manual_close_position(self, symbol: str) -> Dict[str, Any]:
        """Manually closes an individual open position from the web UI."""
        portfolio = self.broker.get_portfolio_state()
        norm_target = _normalize_symbol(symbol)

        # Canonical lookup across positions
        pos = None
        matched_key = symbol
        for k, p in portfolio.positions.items():
            if _normalize_symbol(k) == norm_target:
                pos = p
                matched_key = k
                break

        if not pos or pos.quantity == 0:
            return {"status": "ERROR", "message": f"No open position found for {symbol}"}

        if norm_target in self._in_flight_symbols:
            return {"status": "ERROR", "message": f"Order already in flight for {symbol}"}

        self._in_flight_symbols.add(norm_target)
        try:
            exit_side = OrderSide.SELL if pos.quantity > 0 else OrderSide.BUY
            order = Order(
                order_id=f"MANUAL_EXIT_{int(datetime.now().timestamp())}_{norm_target}",
                symbol=matched_key,
                side=exit_side,
                order_type=OrderType.MARKET,
                product=pos.product,
                quantity=abs(pos.quantity),
                price=pos.current_price,
            )
            filled = self.broker.place_order(order)
            clean_name = _normalize_symbol(matched_key)
            exit_p = pos.current_price if pos.current_price > 0 else pos.average_entry_price
            pnl = (exit_p - pos.average_entry_price) * pos.quantity if pos.quantity > 0 else (pos.average_entry_price - exit_p) * abs(pos.quantity)
            if filled.status in (OrderStatus.SUBMITTED, OrderStatus.FILLED):
                exit_p = pos.current_price if pos.current_price > 0 else pos.average_entry_price
                qty = abs(pos.quantity)
                is_short = pos.quantity < 0
                costs = self.cost_calculator.calculate_roundtrip_costs(
                    quantity=qty,
                    entry_price=pos.average_entry_price,
                    exit_price=exit_p,
                    is_short=is_short,
                    product=pos.product,
                )
                net_pnl = pnl - costs["total_charges"]
                self._record_order_event(
                    filled,
                    strategy="manual_exit",
                    reason="MANUAL_EXIT",
                    net_pnl=net_pnl,
                    charges=costs["total_charges"],
                )
                net_pnl_str = f"+₹{net_pnl:,.2f}" if net_pnl >= 0 else f"-₹{abs(net_pnl):,.2f}"
                gross_pnl_str = f"+₹{pnl:,.2f}" if pnl >= 0 else f"-₹{abs(pnl):,.2f}"

                self._log(
                    "EXIT",
                    f"👤 MANUAL EXIT EXECUTED: {clean_name} | {qty} shares @ ₹{exit_p:,.2f} | Net P&L: {net_pnl_str} (Gross {gross_pnl_str} - ₹{costs['total_charges']:.2f} Groww charges & taxes)",
                    "SUCCESS" if net_pnl >= 0 else "WARNING",
                )
                self.accumulated_charges += costs["total_charges"]
                self.accumulated_brokerage += costs["brokerage"]
                self.accumulated_taxes += (costs["total_charges"] - costs["brokerage"])
                self.accumulated_stt += costs["stt"]
                self.accumulated_exchange_charges += costs["exchange_charges"]
                self.accumulated_gst += costs["gst"]
                self.accumulated_stamp_duty += costs["stamp_duty"]
                self.accumulated_sebi += (costs["sebi_charges"] + costs.get("ipft_charges", 0.0))
                self._save_persistent_state()

                # Evolve strategy metrics on manual exit
                side_str = "BUY" if pos.quantity > 0 else "SELL"
                self.evolution_engine.record_completed_trade(
                    symbol=clean_name,
                    strategy_key="manual_exit",
                    side=side_str,
                    quantity=qty,
                    entry_price=pos.average_entry_price,
                    exit_price=exit_p,
                    pnl=pnl,
                    exit_reason="MANUAL",
                    product=pos.product.value if hasattr(pos.product, "value") else str(pos.product),
                )
                return {"status": "SUCCESS", "order_id": filled.order_id, "message": f"Successfully closed position for {clean_name}"}
            else:
                rej_str = filled.rejection_reason or "Order rejected by Groww"
                if "auth" in rej_str.lower() or "token" in rej_str.lower():
                    self._log("GROWW", f"❌ MANUAL EXIT REJECTED for {clean_name}: Groww Access Token is expired/invalid. Update token in Settings.", "ERROR")
                else:
                    self._log("GROWW", f"❌ MANUAL EXIT REJECTED by Groww for {clean_name}: {rej_str}", "ERROR")
                return {"status": "ERROR", "order_id": filled.order_id, "message": rej_str}
        finally:
            self._in_flight_symbols.discard(norm_target)

    def close_all_positions(self) -> Dict[str, Any]:
        """Emergency close of all active open positions from the web UI."""
        portfolio = self.broker.get_portfolio_state()
        closed_count = 0
        for sym, pos in list(portfolio.positions.items()):
            if pos.quantity != 0:
                self.manual_close_position(sym)
                closed_count += 1
        self._log("EXIT", f"Emergency Close All: liquidating {closed_count} open positions.", "WARNING")
        return {"status": "SUCCESS", "closed_count": closed_count}

    def get_status(self) -> Dict[str, Any]:
        """Returns comprehensive status for web UI polling."""
        uptime_seconds = (IndianMarketCalendar.now_ist() - self.started_at).total_seconds() if self.started_at and self.is_running else 0
        hours, rem = divmod(int(uptime_seconds), 3600)
        minutes, seconds = divmod(rem, 60)
        uptime_formatted = f"{hours:02d}:{minutes:02d}:{seconds:02d}"

        remaining_seconds = max(0, int(self.runtime_minutes * 60 - uptime_seconds)) if self.runtime_minutes > 0 and self.is_running else None
        if remaining_seconds is not None:
            r_hrs, r_rem = divmod(remaining_seconds, 3600)
            r_mins, r_secs = divmod(r_rem, 60)
            remaining_formatted = f"{r_hrs:02d}:{r_mins:02d}:{r_secs:02d}"
        else:
            remaining_formatted = "Unlimited"

        return {
            "is_running": self.is_running,
            "state": self.current_state,
            "cycles_completed": self.cycles_completed,
            "current_symbol": self.current_symbol,
            "uptime": uptime_formatted,
            "remaining_time": remaining_formatted,
            "runtime_minutes": self.runtime_minutes,
            "max_loss_inr": self.max_loss_inr,
            "target_profit_inr": self.target_profit_inr,
            "watchlist": self.watchlist,
            "strategy": self.current_strategy_label or self.strategy_name,
            "strategy_mode": self.strategy_name,
            "manual_strategy_selection": False if self._resolve_forced_strategy() is None else True,
            "scan_interval": self.scan_interval_seconds,
            "broker_type": self.broker_mode,
            "orders_recorded": len(self.order_history),
            "accumulated_charges": round(self.accumulated_charges, 2),
            "accumulated_brokerage": round(self.accumulated_brokerage, 2),
            "accumulated_taxes": round(self.accumulated_taxes, 2),
            "accumulated_stt": round(self.accumulated_stt, 2),
            "accumulated_exchange_charges": round(self.accumulated_exchange_charges, 2),
            "accumulated_gst": round(self.accumulated_gst, 2),
            "accumulated_stamp_duty": round(self.accumulated_stamp_duty, 2),
            "accumulated_sebi": round(self.accumulated_sebi, 4),
            "last_scan_at": self.last_scan_at.strftime("%H:%M:%S IST") if self.last_scan_at else "Never",
            "evolution": self.evolution_engine.get_evolution_summary(),
        }

    def get_logs(self, limit: int = 100) -> List[Dict[str, str]]:
        """Returns latest event stream for web terminal."""
        events = list(self.event_logs)
        return [e.to_dict() for e in events[-limit:]]
