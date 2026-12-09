"""Typed Agent Tool Registry & Adapters bridging existing ApexQuant quantitative modules."""

from __future__ import annotations

import concurrent.futures
import threading
import time
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, TypeVar

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from ..backtesting import VectorizedPortfolioEngine
from ..core.symbols import format_nse_symbol, normalize_symbol
from ..intelligence import analyze_sentiment_disagreement, assess_event_novelty_and_analogs
from ..market import NSE_SECTOR_MAP, PointInTimeUniverse
from ..observability import collect_system_health
from .contracts import PermissionTier, ToolExecutionResult, ToolSpec
from .security import AgentPolicyGuard, sanitize_external_text, sanitize_payload

InputT = TypeVar("InputT", bound=BaseModel)


class RegisteredTool:
    """Internal runtime entry pairing ToolSpec, Pydantic validator, and execution callable."""

    def __init__(
        self,
        spec: ToolSpec,
        input_model: Type[BaseModel],
        handler: Callable[[Any, Dict[str, Any]], Dict[str, Any]],
    ) -> None:
        self.spec = spec
        self.input_model = input_model
        self.handler = handler
        self.call_count = 0
        self.failure_count = 0
        self.total_latency_ms = 0.0


class ToolRegistry:
    """Central typed registry enforcing schema validation, permissions, timeouts, and telemetry."""

    def __init__(self) -> None:
        self._tools: Dict[str, RegisteredTool] = {}
        self._lock = threading.Lock()

    def register(
        self,
        spec: ToolSpec,
        input_model: Type[InputT],
        handler: Callable[[InputT, Dict[str, Any]], Dict[str, Any]],
    ) -> None:
        ok, err = AgentPolicyGuard.authorize_tool(spec.name, spec.permission)
        if not ok:
            raise ValueError(err or f"Tool {spec.name} rejected by policy guard.")
        with self._lock:
            self._tools[spec.name] = RegisteredTool(spec=spec, input_model=input_model, handler=handler)

    def get_spec(self, name: str) -> Optional[ToolSpec]:
        entry = self._tools.get(name)
        return entry.spec if entry else None

    def list_specs(self) -> List[ToolSpec]:
        return [t.spec for t in self._tools.values()]

    def list_catalog(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for entry in self._tools.values():
            avg_ms = (entry.total_latency_ms / entry.call_count) if entry.call_count > 0 else 0.0
            out.append(
                {
                    **entry.spec.model_dump(mode="json"),
                    "calls_total": entry.call_count,
                    "failures_total": entry.failure_count,
                    "avg_latency_ms": round(avg_ms, 2),
                }
            )
        return out

    def execute(
        self,
        tool_name: str,
        step_id: str,
        arguments: Dict[str, Any],
        task_context: Optional[Dict[str, Any]] = None,
        per_task_counts: Optional[Dict[str, int]] = None,
    ) -> ToolExecutionResult:
        """Validates inputs, verifies permission and call budgets, and runs inside bounded timeout."""
        entry = self._tools.get(tool_name)
        if not entry:
            return ToolExecutionResult(
                tool_name=tool_name,
                step_id=step_id,
                success=False,
                status="VALIDATION_ERROR",
                error=f"Unknown tool '{tool_name}'.",
            )

        ok, auth_err = AgentPolicyGuard.authorize_tool(entry.spec.name, entry.spec.permission)
        if not ok:
            return ToolExecutionResult(
                tool_name=tool_name,
                step_id=step_id,
                success=False,
                status="PERMISSION_DENIED",
                error=auth_err,
            )

        if per_task_counts is not None:
            prior = per_task_counts.get(tool_name, 0)
            if prior >= entry.spec.max_calls_per_task:
                return ToolExecutionResult(
                    tool_name=tool_name,
                    step_id=step_id,
                    success=False,
                    status="PERMISSION_DENIED",
                    error=f"Tool '{tool_name}' exceeded per-task call limit ({entry.spec.max_calls_per_task}).",
                )

        try:
            validated = entry.input_model(**(arguments or {}))
        except ValidationError as exc:
            return ToolExecutionResult(
                tool_name=tool_name,
                step_id=step_id,
                success=False,
                status="VALIDATION_ERROR",
                error=f"Invalid tool input arguments: {exc.errors()}",
            )

        ctx = task_context if task_context is not None else {}
        t0 = time.perf_counter()
        timeout_s = float(entry.spec.timeout_seconds)

        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = pool.submit(entry.handler, validated, ctx)
        try:
            raw_res = future.result(timeout=timeout_s)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if per_task_counts is not None:
                per_task_counts[tool_name] = per_task_counts.get(tool_name, 0) + 1
            with self._lock:
                entry.call_count += 1
                entry.total_latency_ms += elapsed_ms
            if not isinstance(raw_res, dict):
                raw_res = {"value": raw_res}
            clean_out = sanitize_payload(raw_res.get("output", raw_res))
            success = bool(raw_res.get("success", True))
            if not success:
                with self._lock:
                    entry.failure_count += 1
            return ToolExecutionResult(
                tool_name=tool_name,
                step_id=step_id,
                success=success,
                status=raw_res.get("status", "OK" if success else "ERROR"),
                elapsed_ms=round(elapsed_ms, 2),
                data_source_type=str(raw_res.get("data_source_type", "SYSTEM")),
                summary=str(sanitize_payload(raw_res.get("summary", f"Executed {tool_name}"))),
                output=clean_out,
                error=raw_res.get("error"),
                warnings=list(raw_res.get("warnings", [])),
            )
        except concurrent.futures.TimeoutError:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                entry.call_count += 1
                entry.failure_count += 1
                entry.total_latency_ms += elapsed_ms
            return ToolExecutionResult(
                tool_name=tool_name,
                step_id=step_id,
                success=False,
                status="TIMEOUT",
                elapsed_ms=round(elapsed_ms, 2),
                error=f"Tool '{tool_name}' timed out after {timeout_s:.1f}s.",
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                entry.call_count += 1
                entry.failure_count += 1
                entry.total_latency_ms += elapsed_ms
            return ToolExecutionResult(
                tool_name=tool_name,
                step_id=step_id,
                success=False,
                status="ERROR",
                elapsed_ms=round(elapsed_ms, 2),
                error=str(sanitize_payload(str(exc))),
            )
        finally:
            pool.shutdown(wait=False, cancel_futures=True)


# --- Strict Pydantic Input Schemas ---

class EmptyInput(BaseModel):
    pass


class ScanMarketInput(BaseModel):
    max_price_inr: Optional[float] = Field(default=None, gt=0)
    top_n: int = Field(default=10, ge=1, le=50)
    use_mock: bool = False


class MarketDataInput(BaseModel):
    symbol: str = Field(min_length=2, max_length=24)
    days: int = Field(default=210, ge=30, le=750)
    interval: str = Field(default="1d")
    use_mock: bool = False


class LiveQuotesInput(BaseModel):
    symbols: List[str] = Field(default_factory=lambda: ["RELIANCE.NS", "TCS.NS"], min_length=1, max_length=10)


class MarketNewsInput(BaseModel):
    symbol: Optional[str] = None
    force_refresh: bool = False


class EventClassifyInput(BaseModel):
    title: str = Field(min_length=3, max_length=500)
    body: str = ""
    source: str = "google_rss"
    symbol: Optional[str] = None


class HypothesisInput(BaseModel):
    symbol: str = Field(default="RELIANCE.NS", min_length=2, max_length=24)
    days: int = Field(default=210, ge=60, le=750)
    horizon_bars: int = Field(default=5, ge=1, le=30)
    model_family: str = Field(default="logistic_regression")
    use_mock: bool = False
    seed: int = 42
    falsify: bool = False


class BacktestInput(BaseModel):
    symbol: str = Field(default="RELIANCE.NS", min_length=2, max_length=24)
    strategy: str = Field(default="trend_following")
    days: int = Field(default=210, ge=80, le=750)
    initial_capital: float = Field(default=500000.0, gt=1000.0)
    use_mock: bool = False


class RiskAssessInput(BaseModel):
    symbol: str = Field(default="RELIANCE.NS", min_length=2, max_length=24)
    side: str = Field(default="BUY")
    quantity: Optional[int] = Field(default=None, ge=1, le=100000)
    use_mock: bool = False


class SymbolInfoInput(BaseModel):
    symbol: str = Field(default="RELIANCE.NS", min_length=2, max_length=24)


class ReportInput(BaseModel):
    objective: str = Field(min_length=3, max_length=2000)
    symbol: Optional[str] = None


def build_default_tool_registry(runtime_provider: Optional[Callable[[], Dict[str, Any]]] = None) -> ToolRegistry:
    """Creates the central ToolRegistry binding existing ApexQuant engines safely."""
    from indian_equity_agent.backtest import BacktestEngine, BacktestResearchSuite, ChronologicalSplitter
    from indian_equity_agent.config import settings
    from indian_equity_agent.core.models import Order, OrderSide, OrderType, PortfolioState, ProductType
    from indian_equity_agent.core.research_models import HypothesisSpec, VerificationStatus
    from indian_equity_agent.data_platform import MarketDataPipeline
    from indian_equity_agent.execution.cost_calculator import IndianCostCalculator
    from indian_equity_agent.features import FEATURE_VERSION, QuantFeatureEngine
    from indian_equity_agent.indicators.price_action import extract_features, get_latest_feature_snapshot
    from indian_equity_agent.intelligence import EventIntelligenceEngine
    from indian_equity_agent.market_data.calendar import IndianMarketCalendar
    from indian_equity_agent.market_data.market_news import MarketNewsEngine
    from indian_equity_agent.market_data.market_scanner import MarketScanner
    from indian_equity_agent.market_data.mock_live_source import MockMarketDataSource
    from indian_equity_agent.market_data.yfinance_source import YFinanceSource
    from indian_equity_agent.models import (
        GradientBoostedClassifier,
        LogisticRegressionModel,
        MajorityClassBaseline,
        QuantModelRegistry,
    )
    from indian_equity_agent.regimes import MarketRegimeEngine
    from indian_equity_agent.research import ExperimentTracker, StatisticalResearchEngine
    from indian_equity_agent.risk.engine import RiskEngine
    from indian_equity_agent.risk.kill_switch import KillSwitch
    from indian_equity_agent.storage import AnalyticalDatasetStore, MetadataStore
    from indian_equity_agent.strategies.mean_reversion import MeanReversionStrategy
    from indian_equity_agent.strategies.momentum_breakout import MomentumBreakoutStrategy
    from indian_equity_agent.strategies.trend_following import TrendFollowingStrategy
    from indian_equity_agent.strategies.volatility_breakout import VolatilityBreakoutStrategy
    from indian_equity_agent.strategies.vwap_reversion import VWAPReversionStrategy

    registry = ToolRegistry()

    def _get_services(ctx: Dict[str, Any]) -> Dict[str, Any]:
        rt = runtime_provider() if runtime_provider else {}
        if "services" in ctx:
            return {**rt, **ctx["services"]}
        meta = MetadataStore()
        ana = AnalyticalDatasetStore()
        yf_src = YFinanceSource()
        mock_src = MockMarketDataSource(seed=42)
        pipe = MarketDataPipeline(providers={"yfinance": yf_src, "mock_synthetic": mock_src}, metadata_store=meta, analytical_store=ana)
        svcs = {
            "metadata_store": meta,
            "analytical_store": ana,
            "yfinance_source": yf_src,
            "mock_source": mock_src,
            "data_pipeline": pipe,
            "scanner": MarketScanner(),
            "news_engine": MarketNewsEngine(),
            "event_engine": EventIntelligenceEngine(),
            "feature_engine": QuantFeatureEngine(),
            "stats_engine": StatisticalResearchEngine(),
            "regime_engine": MarketRegimeEngine(random_seed=settings.research.default_random_seed),
            "model_registry": QuantModelRegistry(metadata_store=meta),
            "experiment_tracker": ExperimentTracker(metadata_store=meta),
            "cost_calculator": IndianCostCalculator(),
            "strategies": {
                "trend_following": TrendFollowingStrategy(),
                "momentum_breakout": MomentumBreakoutStrategy(),
                "mean_reversion": MeanReversionStrategy(),
                "volatility_breakout": VolatilityBreakoutStrategy(),
                "vwap_reversion": VWAPReversionStrategy(),
            },
            **rt,
        }
        ctx["services"] = svcs
        return svcs

    def _load_df(args: Any, ctx: Dict[str, Any]) -> Tuple[pd.DataFrame, str, Dict[str, Any]]:
        svcs = _get_services(ctx)
        sym = format_nse_symbol(args.symbol)
        cache = ctx.setdefault("ohlcv_cache", {})
        use_mock = bool(getattr(args, "use_mock", False) or ctx.get("use_mock", False))
        ck = (sym, int(args.days), "mock" if use_mock else "live")
        if ck in cache:
            return cache[ck]

        end_dt = IndianMarketCalendar.now_ist()
        start_dt = end_dt - timedelta(days=int(args.days))
        priority = ["mock_synthetic"] if use_mock else ["yfinance"]
        df, prov, qual = svcs["data_pipeline"].ingest_ohlcv(
            symbol=sym,
            category="historical_ohlcv",
            interval=getattr(args, "interval", "1d"),
            start_date=start_dt,
            end_date=end_dt,
            provider_priority=priority,
            persist=True,
        )
        src_type = "SAMPLE_SYNTHETIC_DATA" if prov.provider == "mock_synthetic" else "OBSERVED_YFINANCE_DATA"
        meta = {"provider": prov.provider, "dataset_version": prov.dataset_version, "quality": qual.model_dump(mode="json")}
        if not df.empty:
            cache[ck] = (df, src_type, meta)
        return df, src_type, meta

    # 1. scan_nse_market
    def _h_scan(args: ScanMarketInput, ctx: Dict[str, Any]) -> Dict[str, Any]:
        svcs = _get_services(ctx)
        use_mock = bool(args.use_mock or ctx.get("use_mock", False))
        res = svcs["scanner"].scan_market(max_price_inr=args.max_price_inr, top_n=args.top_n, use_mock=use_mock)
        return {
            "success": bool(res),
            "status": "OK" if res else "UNAVAILABLE",
            "data_source_type": "SAMPLE_SYNTHETIC_DATA" if use_mock else "OBSERVED_YFINANCE_DATA",
            "summary": f"Screened NSE universe and ranked {len(res)} candidate(s).",
            "output": {"candidates": res, "count": len(res), "use_mock": use_mock},
        }

    registry.register(
        ToolSpec(
            name="scan_nse_market",
            description="Screens broad liquid NSE equities within optional capital bounds and ranks momentum candidates.",
            category="market_discovery",
            permission=PermissionTier.READ_ONLY,
            timeout_seconds=25.0,
            input_schema=ScanMarketInput.model_json_schema(),
            requires_network=True,
        ),
        ScanMarketInput,
        _h_scan,
    )

    # 2. fetch_market_data
    def _h_fetch_data(args: MarketDataInput, ctx: Dict[str, Any]) -> Dict[str, Any]:
        df, src_type, meta = _load_df(args, ctx)
        if df.empty:
            return {
                "success": False,
                "status": "UNAVAILABLE",
                "data_source_type": src_type,
                "error": f"No observed OHLCV bars returned for {args.symbol}.",
                "output": {"symbol": format_nse_symbol(args.symbol), "rows": 0, **meta},
            }
        latest = df.iloc[-1]
        return {
            "success": True,
            "data_source_type": src_type,
            "summary": f"Ingested {len(df)} audited bars for {format_nse_symbol(args.symbol)} (latest close INR {float(latest['close']):.2f}).",
            "output": {
                "symbol": format_nse_symbol(args.symbol),
                "rows": len(df),
                "latest_close": round(float(latest["close"]), 2),
                "start_date": str(df.index[0]),
                "end_date": str(df.index[-1]),
                **meta,
            },
        }

    registry.register(
        ToolSpec(
            name="fetch_market_data",
            description="Acquires historical OHLCV bars, normalizes IST timestamps, runs quality audit, and versions dataset.",
            category="market_data",
            permission=PermissionTier.READ_ONLY,
            timeout_seconds=25.0,
            input_schema=MarketDataInput.model_json_schema(),
            requires_network=True,
        ),
        MarketDataInput,
        _h_fetch_data,
    )

    # 3. fetch_live_quotes
    def _h_quotes(args: LiveQuotesInput, ctx: Dict[str, Any]) -> Dict[str, Any]:
        svcs = _get_services(ctx)
        yf_src = svcs["yfinance_source"]
        quotes: List[Dict[str, Any]] = []
        for s in args.symbols:
            sym = format_nse_symbol(s)
            try:
                tk = yf_src.get_quote(sym)
                quotes.append({"symbol": sym, "last_price": tk.last_price, "volume": tk.volume, "status": "OK", "timestamp": tk.timestamp.isoformat()})
            except Exception as exc:
                quotes.append({"symbol": sym, "status": "UNAVAILABLE", "error": str(exc)})
        ok_cnt = sum(1 for q in quotes if q.get("status") == "OK")
        return {
            "success": ok_cnt > 0,
            "status": "OK" if ok_cnt > 0 else "UNAVAILABLE",
            "data_source_type": "OBSERVED_YFINANCE_DATA",
            "summary": f"Retrieved live/latest quotes for {ok_cnt}/{len(args.symbols)} symbol(s).",
            "output": {"quotes": quotes},
        }

    registry.register(
        ToolSpec(
            name="fetch_live_quotes",
            description="Retrieves live or last-known NSE stock quotes without fabricating unavailable ticks.",
            category="market_data",
            permission=PermissionTier.READ_ONLY,
            timeout_seconds=20.0,
            input_schema=LiveQuotesInput.model_json_schema(),
            requires_network=True,
        ),
        LiveQuotesInput,
        _h_quotes,
    )

    # 4. analyze_market_news
    def _h_news(args: MarketNewsInput, ctx: Dict[str, Any]) -> Dict[str, Any]:
        svcs = _get_services(ctx)
        raw = svcs["news_engine"].fetch_market_news(force_refresh=args.force_refresh)
        sanitized_headlines: List[str] = []
        inj_hits: List[str] = []
        for h in raw.get("top_headlines", []):
            ch, hits = sanitize_external_text(str(h), max_len=300)
            sanitized_headlines.append(ch)
            inj_hits.extend(hits)
        sym_specific: List[str] = []
        if args.symbol:
            sn = svcs["news_engine"].get_symbol_news(format_nse_symbol(args.symbol))
            for h in sn.get("headlines", []):
                ch, hits = sanitize_external_text(str(h), max_len=300)
                sym_specific.append(ch)
                inj_hits.extend(hits)
        return {
            "success": True,
            "data_source_type": "OBSERVED_MARKET_DATA",
            "summary": f"Analyzed {raw.get('total_headlines', 0)} news headline(s): sentiment={raw.get('sentiment')} ({raw.get('score', 0.0):+.2f}).",
            "warnings": [f"Sanitized {len(inj_hits)} suspicious external text pattern(s)."] if inj_hits else [],
            "output": {
                "sentiment": raw.get("sentiment"),
                "score": raw.get("score"),
                "bullish_headlines": raw.get("bullish_headlines"),
                "bearish_headlines": raw.get("bearish_headlines"),
                "top_headlines": sanitized_headlines,
                "symbol_headlines": sym_specific,
                "injection_patterns_stripped": len(inj_hits),
            },
        }

    registry.register(
        ToolSpec(
            name="analyze_market_news",
            description="Scores Indian business news headlines with prompt-injection sanitization.",
            category="intelligence",
            permission=PermissionTier.READ_ONLY,
            timeout_seconds=12.0,
            input_schema=MarketNewsInput.model_json_schema(),
            requires_network=True,
        ),
        MarketNewsInput,
        _h_news,
    )

    # 5. technical_indicator_snapshot
    def _h_tech(args: MarketDataInput, ctx: Dict[str, Any]) -> Dict[str, Any]:
        df, src_type, meta = _load_df(args, ctx)
        if df.empty or len(df) < 20:
            return {"success": False, "status": "UNAVAILABLE", "error": "Insufficient OHLCV bars for indicators."}
        enriched = extract_features(df)
        snap = get_latest_feature_snapshot(enriched)
        return {
            "success": True,
            "data_source_type": src_type,
            "summary": f"Computed technical snapshot for {format_nse_symbol(args.symbol)}: RSI={snap.get('rsi_14', 50):.1f}, ADX={snap.get('adx', 0):.1f}, Close={snap.get('close', 0):.2f}.",
            "output": {"symbol": format_nse_symbol(args.symbol), "snapshot": snap, "dataset_version": meta["dataset_version"]},
        }

    registry.register(
        ToolSpec(
            name="technical_indicator_snapshot",
            description="Computes causal EMA, RSI-14, MACD, ADX, ATR-14, Bollinger Bands, Supertrend, and VWAP snapshot.",
            category="features",
            permission=PermissionTier.COMPUTE,
            timeout_seconds=20.0,
            input_schema=MarketDataInput.model_json_schema(),
        ),
        MarketDataInput,
        _h_tech,
    )

    # 6. inspect_fundamental_and_universe
    def _h_fund(args: SymbolInfoInput, ctx: Dict[str, Any]) -> Dict[str, Any]:
        sym = format_nse_symbol(args.symbol)
        uni = PointInTimeUniverse()
        audit = uni.survivorship_audit(datetime(2020, 1, 1).date(), IndianMarketCalendar.now_ist().date())
        sector = NSE_SECTOR_MAP.get(sym, "Unclassified")
        return {
            "success": True,
            "data_source_type": "OBSERVED_MARKET_DATA",
            "summary": f"Inspected universe metadata for {sym} (Sector: {sector}).",
            "output": {
                "symbol": sym,
                "canonical": normalize_symbol(sym),
                "sector": sector,
                "survivorship_audit": audit,
                "financial_statements_status": "UNAVAILABLE (audited fundamental feed not connected; do not infer P/E or EPS without source).",
            },
        }

    registry.register(
        ToolSpec(
            name="inspect_fundamental_and_universe",
            description="Checks NSE sector taxonomy, point-in-time survivorship membership, and fundamental data availability.",
            category="market_reference",
            permission=PermissionTier.READ_ONLY,
            timeout_seconds=10.0,
            input_schema=SymbolInfoInput.model_json_schema(),
        ),
        SymbolInfoInput,
        _h_fund,
    )

    # 7. classify_event_intelligence
    def _h_event(args: EventClassifyInput, ctx: Dict[str, Any]) -> Dict[str, Any]:
        svcs = _get_services(ctx)
        clean_title, t_hits = sanitize_external_text(args.title, max_len=400)
        clean_body, b_hits = sanitize_external_text(args.body, max_len=1000)
        rec = svcs["event_engine"].process_raw_item(
            title=clean_title,
            body=clean_body,
            source=args.source,
            symbol_hint=args.symbol,
            verification_status=VerificationStatus.UNVERIFIED,
        )
        prior = svcs["metadata_store"].list_events(symbol=rec.company_id, limit=50)
        novelty = assess_event_novelty_and_analogs(rec, prior)
        disagreement = analyze_sentiment_disagreement([*prior[:20], rec])
        return {
            "success": True,
            "data_source_type": "MODEL_ESTIMATE",
            "summary": f"Classified event into {rec.event_category.value} (sentiment={rec.sentiment_score:+.2f}, novelty={novelty.get('novelty_score', 1.0):.2f}).",
            "warnings": ["Stripped untrusted instructions from event text."] if (t_hits or b_hits) else [],
            "output": {"event": rec.model_dump(mode="json"), "novelty": novelty, "disagreement": disagreement},
        }

    registry.register(
        ToolSpec(
            name="classify_event_intelligence",
            description="Classifies news/disclosure text into 14 Indian equity event categories with entity resolution and novelty check.",
            category="intelligence",
            permission=PermissionTier.COMPUTE,
            timeout_seconds=10.0,
            input_schema=EventClassifyInput.model_json_schema(),
        ),
        EventClassifyInput,
        _h_event,
    )

    # 8. detect_market_regime
    def _h_regime(args: MarketDataInput, ctx: Dict[str, Any]) -> Dict[str, Any]:
        df, src_type, _ = _load_df(args, ctx)
        if df.empty or len(df) < 35:
            return {"success": False, "status": "UNAVAILABLE", "error": "Insufficient OHLCV observations for regime inference."}
        svcs = _get_services(ctx)
        regimes = svcs["regime_engine"].classify_series_chronological(df, symbol=format_nse_symbol(args.symbol))
        latest = regimes[-1].model_dump(mode="json") if regimes else {}
        return {
            "success": bool(regimes),
            "data_source_type": src_type,
            "summary": f"Detected latest chronological regime: {latest.get('regime_label', 'UNCERTAIN')} (vol={latest.get('realized_volatility_ann', 0.0):.2%}).",
            "output": {"latest_regime": latest, "observations_classified": len(regimes)},
        }

    registry.register(
        ToolSpec(
            name="detect_market_regime",
            description="Runs chronological GMM/HMM volatility & trend regime classification strictly without look-ahead leakage.",
            category="research",
            permission=PermissionTier.COMPUTE,
            timeout_seconds=15.0,
            input_schema=MarketDataInput.model_json_schema(),
        ),
        MarketDataInput,
        _h_regime,
    )

    # 9. evaluate_strategies
    def _h_strats(args: MarketDataInput, ctx: Dict[str, Any]) -> Dict[str, Any]:
        df, src_type, _ = _load_df(args, ctx)
        if df.empty or len(df) < 30:
            return {"success": False, "status": "UNAVAILABLE", "error": "Insufficient OHLCV bars for strategy evaluation."}
        svcs = _get_services(ctx)
        sym = format_nse_symbol(args.symbol)
        signals: Dict[str, Any] = {}
        buy_n = 0
        sell_n = 0
        for name, strat in svcs["strategies"].items():
            sig = strat.generate_signal(sym, df)
            signals[name] = sig.model_dump(mode="json")
            if sig.action == "BUY":
                buy_n += 1
            elif sig.action == "SELL":
                sell_n += 1
        return {
            "success": True,
            "data_source_type": src_type,
            "summary": f"Evaluated 5 strategies on {sym}: {buy_n} BUY, {sell_n} SELL, {5 - buy_n - sell_n} HOLD.",
            "output": {"symbol": sym, "buy_votes": buy_n, "sell_votes": sell_n, "signals": signals},
        }

    registry.register(
        ToolSpec(
            name="evaluate_strategies",
            description="Runs all 5 quantitative technical strategies side-by-side and aggregates directional consensus.",
            category="strategies",
            permission=PermissionTier.COMPUTE,
            timeout_seconds=15.0,
            input_schema=MarketDataInput.model_json_schema(),
        ),
        MarketDataInput,
        _h_strats,
    )

    # 10. run_controlled_backtest
    def _h_backtest(args: BacktestInput, ctx: Dict[str, Any]) -> Dict[str, Any]:
        df, src_type, meta = _load_df(args, ctx)
        if df.empty or len(df) < 60:
            return {"success": False, "status": "UNAVAILABLE", "error": "Insufficient bars for backtest."}
        svcs = _get_services(ctx)
        sym = format_nse_symbol(args.symbol)
        strat = svcs["strategies"].get(args.strategy, svcs["strategies"]["trend_following"])
        bars = []
        from indian_equity_agent.core.models import Bar

        for ts, row in df.iterrows():
            bars.append(
                Bar(
                    symbol=sym,
                    timestamp=ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts,
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=int(row["volume"]),
                )
            )
        engine = BacktestEngine(strategy=strat, initial_capital=args.initial_capital, execution_timing="next_open")
        bt = engine.run(sym, bars)
        suite = BacktestResearchSuite(initial_capital=args.initial_capital)
        wf = suite.run_walk_forward_oos(strat, sym, bars, n_windows=3, warmup_bars=50)
        px_df = pd.DataFrame({sym: df["close"].astype(float)}, index=df.index)
        vec = VectorizedPortfolioEngine(initial_capital=args.initial_capital, one_way_cost_and_slippage_bps=8.0)
        sweep = vec.run_ema_crossover_grid(px_df, fast_windows=[5, 10], slow_windows=[20, 50])
        return {
            "success": "error" not in bt,
            "data_source_type": "HISTORICAL_SIMULATION",
            "summary": (
                f"Historical simulation ({args.strategy} on {sym}): return={bt.get('total_return_pct', 0):.2f}%, "
                f"benchmark={bt.get('benchmark_return_pct', 0):.2f}%, trades={bt.get('total_trades', 0)}."
            ),
            "output": {
                "symbol": sym,
                "strategy": args.strategy,
                "underlying_data": src_type,
                "dataset_version": meta["dataset_version"],
                "total_return_pct": bt.get("total_return_pct"),
                "benchmark_return_pct": bt.get("benchmark_return_pct"),
                "sharpe_ratio": bt.get("sharpe_ratio"),
                "max_drawdown_pct": bt.get("max_drawdown_pct"),
                "total_trades": bt.get("total_trades"),
                "win_rate_pct": bt.get("win_rate_pct"),
                "walk_forward_windows": len(wf.get("windows", [])),
                "vectorized_ema_sweep": sweep,
                "limitations": bt.get("limitations", []),
            },
        }

    registry.register(
        ToolSpec(
            name="run_controlled_backtest",
            description="Executes chronological next-open simulation, walk-forward OOS, and vectorized EMA sweep with fees.",
            category="backtesting",
            permission=PermissionTier.SIMULATION,
            timeout_seconds=35.0,
            input_schema=BacktestInput.model_json_schema(),
        ),
        BacktestInput,
        _h_backtest,
    )

    # 11. test_statistical_hypothesis
    def _h_hyp(args: HypothesisInput, ctx: Dict[str, Any]) -> Dict[str, Any]:
        df, src_type, meta = _load_df(args, ctx)
        if df.empty or len(df) < 60:
            return {"success": False, "status": "UNAVAILABLE", "error": "Insufficient bars for hypothesis test."}
        svcs = _get_services(ctx)
        sym = format_nse_symbol(args.symbol)
        feat_df = svcs["feature_engine"].build_feature_matrix(df)
        fcols = ["ret_1", "ret_5", "ret_20", "realized_vol_20", "parkinson_vol_20", "volume_z_20", "drawdown_20", "rsi_14"]
        from ..research import QuantitativeHypothesisRunner

        runner = QuantitativeHypothesisRunner(
            stats_engine=svcs["stats_engine"],
            model_registry=svcs["model_registry"],
            experiment_tracker=svcs["experiment_tracker"],
        )
        model = GradientBoostedClassifier(seed=args.seed) if "boost" in args.model_family else LogisticRegressionModel(seed=args.seed)
        spec = HypothesisSpec(
            research_question=f"Do causal price/volatility features predict {args.horizon_bars}-bar return in {sym} better than baseline?",
            null_hypothesis="No incremental OOS predictive power above MajorityClassBaseline.",
            alternative_hypothesis="Positive calibrated OOS lift with HAC/FDR statistical support.",
            dataset_definition=f"{sym} ({src_type})",
            measurement_period=f"{args.days}d",
            feature_definitions=fcols,
            statistical_method="OLS-HAC + Benjamini-Hochberg FDR + Bayesian Beta-Binomial",
        )
        if args.falsify:
            from ..falsify import ApexQuantFalsifyEngine

            use_m = bool(args.use_mock or ctx.get("use_mock"))
            feng = ApexQuantFalsifyEngine(
                data_pipeline=svcs["data_pipeline"],
                stats_engine=svcs["stats_engine"],
                experiment_tracker=svcs["experiment_tracker"],
                metadata_store=svcs["metadata_store"],
            )
            batch = feng.run_autonomous_batch(
                symbols=[sym],
                days=max(160, args.days),
                horizon_bars=args.horizon_bars,
                use_mock=use_m,
                seed=args.seed,
                n_folds=3,
                n_permutations=30,
                max_hypotheses=3,
                persist=True,
            )
            return {
                "success": True,
                "data_source_type": batch.data_source_type.value,
                "summary": batch.honest_executive_summary,
                "output": {
                    "batch_id": batch.batch_id,
                    "falsified_count": batch.falsified_count,
                    "inconclusive_count": batch.inconclusive_count,
                    "survived_provisional_count": batch.survived_provisional_count,
                    "critical_bias_count": batch.critical_bias_count,
                    "multiple_testing_summary": batch.multiple_testing_summary,
                    "verdicts": [
                        {
                            "id": r.hypothesis.hypothesis_id,
                            "verdict": r.verdict.value,
                            "conclusion": r.honest_conclusion,
                        }
                        for r in batch.reports
                    ],
                },
            }

        res = runner.evaluate(
            spec=spec,
            feat_df=feat_df,
            feature_cols=fcols,
            model=model,
            horizon_bars=args.horizon_bars,
            dataset_version=meta["dataset_version"],
            feature_version=FEATURE_VERSION,
            seed=args.seed,
        )
        return {
            "success": True,
            "data_source_type": "STATISTICAL_ASSOCIATION",
            "summary": res["experiment"].results_summary,
            "output": {
                "experiment_id": res["experiment"].experiment_id,
                "metrics": res["model_metadata"].metrics,
                "calibration": res["model_metadata"].calibration_metrics,
                "fdr_significant_count": sum(1 for r in res["multiple_testing"].get("rejected", []) if r),
                "conditional_returns": res["conditional_returns"],
                "bayesian_hit_rate": res["bayesian_hit_rate"],
                "limitations": res["experiment"].limitations,
            },
        }

    registry.register(
        ToolSpec(
            name="test_statistical_hypothesis",
            description="Tests predictive factor hypotheses with Newey-West HAC, BH FDR multiple-testing control, and baseline comparison.",
            category="research",
            permission=PermissionTier.COMPUTE,
            timeout_seconds=35.0,
            input_schema=HypothesisInput.model_json_schema(),
        ),
        HypothesisInput,
        _h_hyp,
    )

    # 12. evaluate_quant_model
    def _h_model(args: HypothesisInput, ctx: Dict[str, Any]) -> Dict[str, Any]:
        df, src_type, meta = _load_df(args, ctx)
        if df.empty or len(df) < 60:
            return {"success": False, "status": "UNAVAILABLE", "error": "Insufficient observations for model evaluation."}
        svcs = _get_services(ctx)
        feat_df = svcs["feature_engine"].build_feature_matrix(df)
        fwd_ret = (feat_df["close"].shift(-args.horizon_bars) / feat_df["close"]) - 1.0
        fcols = ["ret_1", "ret_5", "realized_vol_20", "volume_z_20", "rsi_14"]
        valid = feat_df[fcols].notna().all(axis=1) & fwd_ret.notna()
        X_all = feat_df.loc[valid, fcols]
        y_bin = (fwd_ret.loc[valid] > 0.0).astype(int)
        if len(X_all) < 40:
            return {"success": False, "status": "UNAVAILABLE", "error": "Too few aligned feature rows."}
        tr_sl, va_sl, te_sl = ChronologicalSplitter.train_val_test_split(len(X_all), 0.55, 0.25, purge_gap=args.horizon_bars)
        X_tr = X_all.iloc[tr_sl]
        y_tr = y_bin.iloc[tr_sl]
        X_eval = X_all.iloc[va_sl.start : te_sl.stop]
        y_eval = y_bin.iloc[va_sl.start : te_sl.stop]
        if len(X_tr) < 10 or len(X_eval) < 5:
            return {"success": False, "status": "UNAVAILABLE", "error": "Insufficient post-split rows for model evaluation."}

        def _fmt_period(idx: Any) -> str:
            a, b = idx[0], idx[-1]
            sa = str(a.date()) if hasattr(a, "date") else str(a)
            sb = str(b.date()) if hasattr(b, "date") else str(b)
            return f"{sa}..{sb}"

        m = LogisticRegressionModel(seed=args.seed)
        base = MajorityClassBaseline(seed=args.seed)
        m_meta, _ = svcs["model_registry"].train_and_evaluate_chronological(
            model=m,
            baseline_model=base,
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_eval,
            y_val=y_eval,
            dataset_version=meta["dataset_version"],
            feature_version=FEATURE_VERSION,
            training_period=_fmt_period(X_tr.index),
            validation_period=_fmt_period(X_eval.index),
        )
        return {
            "success": True,
            "data_source_type": "MODEL_ESTIMATE",
            "summary": f"Model {m_meta.model_id} OOS ROC-AUC={m_meta.metrics.get('roc_auc', 0.5):.3f}, Brier={m_meta.calibration_metrics.get('brier_score', 0.25):.3f}.",
            "output": {"model_id": m_meta.model_id, "metrics": m_meta.metrics, "calibration": m_meta.calibration_metrics, "limitations": m_meta.limitations},
        }

    registry.register(
        ToolSpec(
            name="evaluate_quant_model",
            description="Trains & calibrates an out-of-sample model strictly chronologically against MajorityClassBaseline.",
            category="models",
            permission=PermissionTier.COMPUTE,
            timeout_seconds=30.0,
            input_schema=HypothesisInput.model_json_schema(),
        ),
        HypothesisInput,
        _h_model,
    )

    # 13. inspect_portfolio_state
    def _h_portfolio(args: EmptyInput, ctx: Dict[str, Any]) -> Dict[str, Any]:
        svcs = _get_services(ctx)
        broker = svcs.get("shared_broker")
        ks = svcs.get("kill_switch")
        if broker is not None:
            port = broker.get_portfolio_state()
            wallet = broker.get_wallet_margins()
            holdings = broker.get_holdings()
            mode = "LIVE_GROWW" if (not settings.research.research_mode and settings.research.allow_live_execution and broker.__class__.__name__ == "GrowwBroker") else "PAPER"
            return {
                "success": True,
                "data_source_type": "OBSERVED_MARKET_DATA",
                "summary": f"Portfolio ({mode}): Cash INR {port.cash:,.2f}, Equity INR {port.total_equity:,.2f}, Open Positions {len(port.positions)}.",
                "output": {
                    "trading_mode": mode,
                    "cash": port.cash,
                    "total_equity": port.total_equity,
                    "open_positions": len(port.positions),
                    "holdings_count": len(holdings),
                    "daily_total_pnl": port.daily_total_pnl,
                    "drawdown_pct": round(port.current_drawdown_pct * 100.0, 2),
                    "kill_switch_active": bool(ks.is_active) if ks else False,
                    "wallet_status": wallet.get("status"),
                },
            }
        return {
            "success": True,
            "data_source_type": "SYSTEM",
            "summary": "Standalone paper posture inspected (no live web broker session attached).",
            "output": {"trading_mode": "PAPER", "cash": settings.broker.paper_initial_capital, "total_equity": settings.broker.paper_initial_capital},
        }

    registry.register(
        ToolSpec(
            name="inspect_portfolio_state",
            description="Reads real active portfolio funds, positions, holdings, drawdown, and kill-switch status.",
            category="portfolio",
            permission=PermissionTier.READ_ONLY,
            timeout_seconds=10.0,
            input_schema=EmptyInput.model_json_schema(),
        ),
        EmptyInput,
        _h_portfolio,
    )

    # 14. assess_trade_risk (STRICTLY PROPOSAL ONLY - NEVER EXECUTES BROKER ORDER)
    def _h_risk(args: RiskAssessInput, ctx: Dict[str, Any]) -> Dict[str, Any]:
        svcs = _get_services(ctx)
        df, src_type, _ = _load_df(MarketDataInput(symbol=args.symbol, days=90, use_mock=args.use_mock), ctx)
        if df.empty:
            return {"success": False, "status": "UNAVAILABLE", "error": "Cannot assess trade risk without market price."}
        sym = format_nse_symbol(args.symbol)
        last_p = float(df["close"].iloc[-1])
        broker = svcs.get("shared_broker")
        port = broker.get_portfolio_state() if broker else PortfolioState(cash=500000.0, total_equity=500000.0, peak_equity=500000.0, daily_starting_equity=500000.0)
        risk_eng = svcs.get("risk_engine") or RiskEngine(kill_switch=svcs.get("kill_switch") or KillSwitch())
        is_short = args.side.strip().upper() == "SELL"
        sl = round(last_p * (1.02 if is_short else 0.98), 2)
        tgt = round(last_p * (0.97 if is_short else 1.03), 2)
        qty = args.quantity
        if qty is None:
            qty, _, _ = risk_eng.position_sizer.calculate_quantity(sym, last_p, sl, port, int(df["volume"].iloc[-1]), ProductType.MIS)
        qty = max(1, int(qty))
        proposal = Order(
            order_id=f"PROPOSAL_{int(time.time())}",
            symbol=sym,
            side=OrderSide.SELL if is_short else OrderSide.BUY,
            order_type=OrderType.MARKET,
            product=ProductType.MIS,
            quantity=qty,
            price=last_p,
            stop_loss=sl,
            target_price=tgt,
        )
        decision = risk_eng.evaluate_order(proposal, port, context={"is_live_broker": False}, skip_market_hours=bool(args.use_mock or ctx.get("use_mock")))
        costs = svcs["cost_calculator"].calculate_roundtrip_costs(qty, last_p, tgt, is_short=is_short, product=ProductType.MIS)
        return {
            "success": True,
            "data_source_type": "RISK_VALIDATION",
            "summary": f"RiskEngine verdict for {proposal.side.value} {qty} {sym} @ INR {last_p:.2f}: {'APPROVED (Paper Proposal)' if decision.approved else 'REJECTED'} - {decision.reason}",
            "output": {
                "proposal_only": True,
                "order_placed": False,
                "approved": decision.approved,
                "reason": decision.reason,
                "checked_rules": decision.checked_rules,
                "quantity": qty,
                "estimated_price": last_p,
                "stop_loss": sl,
                "target": tgt,
                "estimated_roundtrip_charges": costs["total_charges"],
                "data_source": src_type,
            },
        }

    registry.register(
        ToolSpec(
            name="assess_trade_risk",
            description="Validates a hypothetical trade proposal against deterministic RiskEngine & statutory fee calculator (never places orders).",
            category="risk",
            permission=PermissionTier.RISK_PROPOSAL_ONLY,
            timeout_seconds=15.0,
            input_schema=RiskAssessInput.model_json_schema(),
        ),
        RiskAssessInput,
        _h_risk,
    )

    # 15. generate_research_report
    def _h_report(args: ReportInput, ctx: Dict[str, Any]) -> Dict[str, Any]:
        step_results: List[ToolExecutionResult] = ctx.get("step_results", [])
        observed: List[str] = []
        associations: List[str] = []
        estimates: List[str] = []
        simulations: List[str] = []
        warnings: List[str] = []
        sources = sorted({r.data_source_type for r in step_results if r.success})
        for r in step_results:
            if not r.success:
                warnings.append(f"{r.tool_name} ({r.status}): {r.error or 'failed'}")
                continue
            if "OBSERVED" in r.data_source_type or "SYSTEM" in r.data_source_type:
                observed.append(f"[{r.tool_name}] {r.summary}")
            elif "STATISTICAL" in r.data_source_type:
                associations.append(f"[{r.tool_name}] {r.summary}")
            elif "HISTORICAL_SIMULATION" in r.data_source_type:
                simulations.append(f"[{r.tool_name}] {r.summary}")
            else:
                estimates.append(f"[{r.tool_name}] {r.summary}")
        return {
            "success": True,
            "data_source_type": "RESEARCH_REPORT",
            "summary": f"Compiled structured report across {len(step_results)} executed step(s).",
            "output": {
                "objective": args.objective,
                "symbol": format_nse_symbol(args.symbol) if args.symbol else None,
                "generated_at_ist": IndianMarketCalendar.now_ist().isoformat(),
                "data_sources_used": sources,
                "observed_facts": observed,
                "statistical_associations": associations,
                "historical_simulations": simulations,
                "model_and_risk_estimates": estimates,
                "contradicting_or_failed_checks": warnings,
                "epistemic_disclaimer": "Statistical associations and historical simulations do not prove causation or guarantee future profits.",
            },
        }

    registry.register(
        ToolSpec(
            name="generate_research_report",
            description="Compiles audited evidence-separated research summary from verified step outputs.",
            category="reporting",
            permission=PermissionTier.COMPUTE,
            timeout_seconds=10.0,
            input_schema=ReportInput.model_json_schema(),
        ),
        ReportInput,
        _h_report,
    )

    # 16. system_diagnostics
    def _h_diag(args: EmptyInput, ctx: Dict[str, Any]) -> Dict[str, Any]:
        svcs = _get_services(ctx)
        health = collect_system_health(svcs["data_pipeline"], svcs["metadata_store"])
        return {
            "success": True,
            "data_source_type": "SYSTEM",
            "summary": f"System diagnostics OK (storage={svcs['metadata_store'].backend}, research_mode={settings.research.research_mode}).",
            "output": health,
        }

    registry.register(
        ToolSpec(
            name="system_diagnostics",
            description="Inspects database dialect health, storage connectivity, security posture, and manifest metadata.",
            category="diagnostics",
            permission=PermissionTier.READ_ONLY,
            timeout_seconds=10.0,
            input_schema=EmptyInput.model_json_schema(),
        ),
        EmptyInput,
        _h_diag,
    )

    return registry
