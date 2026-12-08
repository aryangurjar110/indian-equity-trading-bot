"""Provider-independent LLM & Hybrid Planning Abstraction with Circuit Breaker and Metrics."""

from __future__ import annotations

import json
import re
import threading
import time
from typing import Any, Dict, List, Optional, Protocol, Type, TypeVar, runtime_checkable

from pydantic import BaseModel

from ..core.config import settings
from .contracts import ExecutionPlan, PlanStep, ToolSpec
from .security import sanitize_external_text

T = TypeVar("T", bound=BaseModel)


@runtime_checkable
class ModelProvider(Protocol):
    """Provider-independent interface decoupling autonomous orchestration from specific LLM vendors."""

    provider_name: str
    default_model: str

    def is_available(self) -> bool:
        ...

    def health_snapshot(self) -> Dict[str, Any]:
        ...

    def generate_structured(
        self,
        prompt: str,
        system_prompt: str,
        response_schema: Type[T],
        task_tier: str = "analysis",
        timeout_seconds: float = 15.0,
    ) -> Optional[T]:
        ...


class ProviderMetricsTracker:
    """Tracks call counts, failures, latency, token estimates, and circuit-breaker state."""

    def __init__(self, failure_threshold: int = 3, reset_seconds: float = 60.0) -> None:
        self._lock = threading.Lock()
        self.failure_threshold = failure_threshold
        self.reset_seconds = reset_seconds
        self.calls_total = 0
        self.calls_succeeded = 0
        self.calls_failed = 0
        self.consecutive_failures = 0
        self.circuit_open_until = 0.0
        self.total_latency_ms = 0.0
        self.estimated_tokens = 0
        self.last_error = ""

    def allow_call(self) -> bool:
        with self._lock:
            if self.circuit_open_until > time.monotonic():
                return False
            return True

    def record_success(self, latency_ms: float, est_tokens: int = 0) -> None:
        with self._lock:
            self.calls_total += 1
            self.calls_succeeded += 1
            self.consecutive_failures = 0
            self.circuit_open_until = 0.0
            self.total_latency_ms += max(0.0, latency_ms)
            self.estimated_tokens += max(0, est_tokens)
            self.last_error = ""

    def record_failure(self, latency_ms: float, error: str) -> None:
        with self._lock:
            self.calls_total += 1
            self.calls_failed += 1
            self.consecutive_failures += 1
            self.total_latency_ms += max(0.0, latency_ms)
            self.last_error = error[:300]
            if self.consecutive_failures >= self.failure_threshold:
                self.circuit_open_until = time.monotonic() + self.reset_seconds

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            avg_ms = (self.total_latency_ms / self.calls_total) if self.calls_total > 0 else 0.0
            return {
                "calls_total": self.calls_total,
                "calls_succeeded": self.calls_succeeded,
                "calls_failed": self.calls_failed,
                "consecutive_failures": self.consecutive_failures,
                "circuit_open": self.circuit_open_until > time.monotonic(),
                "avg_latency_ms": round(avg_ms, 2),
                "estimated_tokens": self.estimated_tokens,
                "last_error": self.last_error,
            }


class GeminiModelProvider:
    """Google GenAI structured provider with retries, circuit breaker, and safe fallback."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        max_retries: int = 2,
    ) -> None:
        self.api_key = api_key if api_key is not None else settings.ai.api_key
        self.default_model = model_name or settings.ai.model_name
        self.max_retries = max_retries
        self.metrics = ProviderMetricsTracker(failure_threshold=3, reset_seconds=60.0)
        self._client: Any = None
        if self.api_key:
            try:
                from google import genai

                self._client = genai.Client(api_key=self.api_key)
            except Exception:
                self._client = None

    def is_available(self) -> bool:
        return bool(self._client and self.api_key and self.metrics.allow_call())

    def select_model(self, task_tier: str) -> str:
        """Selects model variant cleanly by workload tier while respecting env override."""
        if task_tier == "planning":
            return self.default_model
        if task_tier == "extraction":
            return self.default_model
        return self.default_model

    def generate_structured(
        self,
        prompt: str,
        system_prompt: str,
        response_schema: Type[T],
        task_tier: str = "analysis",
        timeout_seconds: float = 15.0,
    ) -> Optional[T]:
        if not self.is_available():
            return None

        clean_prompt, _ = sanitize_external_text(prompt, max_len=6000)
        model_id = self.select_model(task_tier)
        t0 = time.perf_counter()

        for attempt in range(max(1, self.max_retries)):
            try:
                from google.genai import types

                resp = self._client.models.generate_content(
                    model=model_id,
                    contents=clean_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        response_mime_type="application/json",
                        response_schema=response_schema,
                        temperature=0.1,
                    ),
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if not resp or not getattr(resp, "text", None):
                    self.metrics.record_failure(elapsed_ms, "Empty response from Gemini provider")
                    return None
                raw_obj = json.loads(resp.text)
                parsed = response_schema(**raw_obj)
                est_tok = (len(clean_prompt) + len(resp.text)) // 4
                self.metrics.record_success(elapsed_ms, est_tokens=est_tok)
                return parsed
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                err_s = str(exc)
                transient = any(code in err_s for code in ("503", "429", "UNAVAILABLE", "TIMEOUT", "timed out"))
                if attempt + 1 < self.max_retries and transient:
                    continue
                self.metrics.record_failure(elapsed_ms, err_s)
                return None
        return None

    def health_snapshot(self) -> Dict[str, Any]:
        snap = self.metrics.snapshot()
        return {
            "provider": self.provider_name,
            "configured": bool(self.api_key),
            "client_ready": self._client is not None,
            "available": self.is_available(),
            "model": self.default_model,
            **snap,
        }


class DeterministicHeuristicProvider:
    """Zero-dependency offline fallback planner operating purely on typed schemas & NSE entities."""

    provider_name = "deterministic_heuristic"
    default_model = "apexquant-rule-planner-v1"

    def __init__(self) -> None:
        self.metrics = ProviderMetricsTracker(failure_threshold=10, reset_seconds=5.0)

    def is_available(self) -> bool:
        return True

    def generate_structured(
        self,
        prompt: str,
        system_prompt: str,
        response_schema: Type[T],
        task_tier: str = "analysis",
        timeout_seconds: float = 15.0,
    ) -> Optional[T]:
        # Rule provider synthesizes ExecutionPlan only cleanly via planner logic
        return None

    def build_plan(
        self,
        objective: str,
        available_tools: List[ToolSpec],
        symbol_hint: Optional[str] = None,
        use_mock: bool = False,
        prior_context: Optional[Dict[str, Any]] = None,
    ) -> ExecutionPlan:
        """Builds an ordered multi-step research/execution plan from natural-language intent."""
        from ..core.symbols import format_nse_symbol
        from ..intelligence.entity_resolution import ENTITY_PATTERNS

        clean_obj, _ = sanitize_external_text(objective, max_len=1500)
        low = clean_obj.lower()
        upper = clean_obj.upper()
        tool_names = {t.name for t in available_tools}

        detected: List[str] = []
        if symbol_hint and symbol_hint.strip():
            detected.append(format_nse_symbol(symbol_hint))
        for pat, _, sym in ENTITY_PATTERNS:
            if re.search(pat, upper) and sym not in detected:
                detected.append(sym)
        # Match explicit .NS/.BO symbols in any case, and bare uppercase ticker tokens in original text
        for tok in re.findall(r"\b([A-Z]{2,14}\.(?:NS|BO))\b", upper):
            cand = format_nse_symbol(tok)
            if cand not in detected and len(detected) < 3:
                detected.append(cand)
        _stop = {
            "BUY", "SELL", "HOLD", "NSE", "BSE", "MIS", "CNC", "AND", "THE", "FOR",
            "WITH", "FROM", "TEST", "RUN", "RISK", "CHECK", "AI", "ALL", "TOP",
            "DATA", "LIVE", "PAPER", "PORTFOLIO", "HOLDINGS", "REPORT", "STATUS",
            "API", "OOS", "ROC", "AUC", "FDR", "HAC", "VAR", "CVAR", "DAG", "SSE",
            "ANALYZE", "VOLATILITY", "REGIME", "STRATEGY", "STRATEGIES",
            "BACKTEST", "HYPOTHESIS", "BASELINE", "INR", "USD", "RBI", "SEBI",
        }
        for tok in re.findall(r"\b([A-Z]{2,14}(?:\.NS|\.BO)?)\b", clean_obj):
            if tok in _stop:
                continue
            cand = format_nse_symbol(tok)
            if cand not in detected and len(detected) < 3:
                detected.append(cand)

        primary_sym = detected[0] if detected else "RELIANCE.NS"
        steps: List[PlanStep] = []

        wants_diagnostics = any(w in low for w in ("health", "diagnos", "storage", "audit", "system"))
        wants_portfolio = any(w in low for w in ("portfolio", "balance", "cash", "margin", "holding", "position", "risk"))
        wants_scan = any(w in low for w in ("scan", "discover", "opportunity", "opportunities", "screener", "find stocks", "market"))
        wants_news = any(w in low for w in ("news", "event", "headline", "sentiment", "announcement", "catalyst"))
        wants_backtest = any(w in low for w in ("backtest", "simulate", "simulation", "compare strateg", "strategies", "ema", "walk-forward"))
        wants_hypothesis = any(w in low for w in ("hypothesis", "statist", "p-value", "cointegrat", "stationar", "adf", "roc-auc", "model", "drift", "baseline"))
        wants_regime = any(w in low for w in ("regime", "volatil", "stress", "trend"))

        # Default comprehensive research pipeline when objective is broad (e.g. "analyze RELIANCE")
        explicit_count = sum([wants_diagnostics, wants_portfolio, wants_scan, wants_news, wants_backtest, wants_hypothesis, wants_regime])
        broad_equity_research = bool(detected) and explicit_count == 0

        idx = 1

        def add_step(tool: str, purpose: str, args: Dict[str, Any], deps: List[str]) -> Optional[str]:
            nonlocal idx
            if tool not in tool_names:
                return None
            sid = f"step_{idx}"
            idx += 1
            steps.append(PlanStep(step_id=sid, tool_name=tool, purpose=purpose, arguments=args, depends_on=deps))
            return sid

        if wants_diagnostics:
            add_step("system_diagnostics", "Inspect platform storage, provider health, and execution safety posture", {}, [])

        s_port = None
        if wants_portfolio or broad_equity_research:
            s_port = add_step("inspect_portfolio_state", "Check real cash, equity, positions, and execution mode", {}, [])

        s_scan = None
        if wants_scan or (explicit_count == 0 and not detected):
            s_scan = add_step("scan_nse_market", "Screen NSE universe within available buying power and liquidity filters", {"top_n": 10, "use_mock": use_mock}, [])

        s_news = None
        if wants_news or wants_scan or broad_equity_research:
            s_news = add_step("analyze_market_news", "Inspect Indian business news headlines with prompt-injection sanitization", {"symbol": primary_sym}, [])
            add_step(
                "classify_event_intelligence",
                "Classify headline/event into 14-class financial taxonomy and compute novelty score",
                {"title": f"{primary_sym} market & sector event scan", "symbol": primary_sym},
                [s_news] if s_news else [],
            )

        s_ohlcv = add_step(
            "fetch_market_data",
            f"Ingest & quality-audit OHLCV history for {primary_sym}",
            {"symbol": primary_sym, "days": 210, "use_mock": use_mock},
            [s for s in (s_scan,) if s],
        )

        s_tech = None
        if s_ohlcv and (broad_equity_research or wants_regime or wants_portfolio or wants_backtest or not wants_diagnostics):
            s_tech = add_step(
                "technical_indicator_snapshot",
                f"Compute causal EMA/RSI/MACD/ADX/ATR/VWAP feature snapshot for {primary_sym}",
                {"symbol": primary_sym, "days": 210, "use_mock": use_mock},
                [s_ohlcv],
            )

        s_reg = None
        if s_ohlcv and (wants_regime or broad_equity_research or wants_backtest):
            s_reg = add_step(
                "detect_market_regime",
                f"Classify chronological market regime & volatility clustering for {primary_sym}",
                {"symbol": primary_sym, "days": 210, "use_mock": use_mock},
                [s_ohlcv],
            )

        if s_ohlcv and (broad_equity_research or wants_scan or wants_backtest):
            add_step(
                "evaluate_strategies",
                f"Evaluate all 5 quantitative strategies & consensus alignment on {primary_sym}",
                {"symbol": primary_sym, "days": 210, "use_mock": use_mock},
                [s for s in (s_ohlcv, s_tech, s_reg) if s],
            )

        if s_ohlcv and (wants_backtest or broad_equity_research):
            add_step(
                "run_controlled_backtest",
                f"Execute next-open historical simulation & cost sensitivity sweep for {primary_sym}",
                {"symbol": primary_sym, "strategy": "trend_following", "days": 210, "use_mock": use_mock},
                [s_ohlcv],
            )

        if s_ohlcv and wants_hypothesis:
            add_step(
                "test_statistical_hypothesis",
                f"Run chronological hypothesis evaluation with OLS-HAC, FDR correction, and baseline comparison for {primary_sym}",
                {"symbol": primary_sym, "days": 210, "horizon_bars": 5, "use_mock": use_mock},
                [s_ohlcv],
            )
            add_step(
                "evaluate_quant_model",
                f"Evaluate ML classifier calibration (Brier/ECE) & baseline ROC-AUC lift for {primary_sym}",
                {"symbol": primary_sym, "days": 210, "use_mock": use_mock},
                [s_ohlcv],
            )

        if s_ohlcv and (wants_portfolio or "trade" in low or "buy" in low or "sell" in low):
            deps = [s for s in (s_port, s_tech) if s]
            add_step(
                "assess_trade_risk",
                f"Validate hypothetical paper trade proposal for {primary_sym} through deterministic RiskEngine",
                {"symbol": primary_sym, "side": "SELL" if "short" in low or "sell" in low else "BUY", "use_mock": use_mock},
                deps,
            )

        if "universe" in low or "sector" in low or "corporate" in low or "fundamental" in low:
            add_step(
                "inspect_fundamental_and_universe",
                f"Check NSE sector mapping, point-in-time universe status, and data coverage limits for {primary_sym}",
                {"symbol": primary_sym},
                [],
            )

        if not steps:
            add_step("system_diagnostics", "Collect full platform health & posture summary", {}, [])

        # Always finish with evidence-separated report generation
        all_prev = [st.step_id for st in steps]
        add_step(
            "generate_research_report",
            "Compile verified evidence-separated conclusion with limitations",
            {"objective": clean_obj, "symbol": primary_sym},
            all_prev,
        )

        self.metrics.record_success(1.0, est_tokens=0)
        return ExecutionPlan(
            objective=clean_obj,
            planner_mode="deterministic_heuristic",
            rationale_summary=(
                f"Decomposed objective into {len(steps)} ordered analytical step(s) targeting {', '.join(detected) if detected else primary_sym} "
                f"with epistemic separation and deterministic verification."
            ),
            detected_symbols=detected or [primary_sym],
            steps=steps,
        )

    def health_snapshot(self) -> Dict[str, Any]:
        return {
            "provider": self.provider_name,
            "configured": True,
            "client_ready": True,
            "available": True,
            "model": self.default_model,
            **self.metrics.snapshot(),
        }
