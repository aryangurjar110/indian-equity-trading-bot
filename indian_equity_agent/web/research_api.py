"""Quantitative Research, Model Laboratory, Event Intelligence, and Observability API Router."""

from __future__ import annotations

import logging
import sqlite3
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from apexquant.api.security import verify_api_access
from apexquant.backtesting import VectorizedPortfolioEngine
from apexquant.core.versioning import get_environment_manifest
from apexquant.falsify import ApexQuantFalsifyEngine, ConditionClause, GeneratedHypothesis
from apexquant.intelligence import analyze_sentiment_disagreement, assess_event_novelty_and_analogs
from apexquant.market import NSE_BENCHMARK_INDICES, NSE_SECTOR_MAP, PointInTimeUniverse
from apexquant.observability import collect_system_health

from ..backtest import BacktestEngine, BacktestResearchSuite, ChronologicalSplitter
from ..config import settings
from ..core.research_models import EpistemicStatus, VerificationStatus
from ..data_platform import MarketDataPipeline
from ..features import FEATURE_VERSION, QuantFeatureEngine
from ..intelligence import EventIntelligenceEngine
from ..market_data.calendar import IndianMarketCalendar
from ..market_data.mock_live_source import MockMarketDataSource
from ..market_data.yfinance_source import YFinanceSource
from ..models import (
    BaseQuantModel,
    GradientBoostedClassifier,
    LogisticRegressionModel,
    MajorityClassBaseline,
    QuantModelRegistry,
    RandomForestStumpsClassifier,
)
from ..models.evaluation import ModelEvaluator
from ..monitoring.audit_logger import AuditLogger
from ..regimes import MarketRegimeEngine
from ..research import ExperimentTracker, StatisticalResearchEngine
from ..storage import AnalyticalDatasetStore, MetadataStore
from ..strategies.mean_reversion import MeanReversionStrategy
from ..strategies.momentum_breakout import MomentumBreakoutStrategy
from ..strategies.trend_following import TrendFollowingStrategy
from ..strategies.volatility_breakout import VolatilityBreakoutStrategy
from ..strategies.vwap_reversion import VWAPReversionStrategy

logger = logging.getLogger("indian_equity_agent.web.research_api")

research_router = APIRouter(prefix="/api/research", tags=["quantitative-research"])


class ResearchContext:
    """Lazy-initialized shared research services container."""

    def __init__(self):
        self.metadata_store = MetadataStore()
        self.analytical_store = AnalyticalDatasetStore()
        self.yfinance_source = YFinanceSource()
        self.mock_source = MockMarketDataSource(seed=42)
        self.data_pipeline = MarketDataPipeline(
            providers={
                "yfinance": self.yfinance_source,
                "mock_synthetic": self.mock_source,
            },
            metadata_store=self.metadata_store,
            analytical_store=self.analytical_store,
        )
        self.event_engine = EventIntelligenceEngine()
        self.feature_engine = QuantFeatureEngine()
        self.stats_engine = StatisticalResearchEngine()
        self.regime_engine = MarketRegimeEngine(random_seed=settings.research.default_random_seed)
        self.model_registry = QuantModelRegistry(metadata_store=self.metadata_store)
        self.experiment_tracker = ExperimentTracker(metadata_store=self.metadata_store)
        self.falsify_engine = ApexQuantFalsifyEngine(
            data_pipeline=self.data_pipeline,
            stats_engine=self.stats_engine,
            experiment_tracker=self.experiment_tracker,
            metadata_store=self.metadata_store,
        )
        self.audit_logger = AuditLogger()


_ctx: Optional[ResearchContext] = None


def get_research_context() -> ResearchContext:
    global _ctx
    if _ctx is None:
        _ctx = ResearchContext()
    return _ctx


# Request schemas
class ClassifyEventRequest(BaseModel):
    title: str = Field(min_length=5, max_length=500)
    body: str = ""
    source: str = "google_rss"
    symbol_hint: Optional[str] = None
    earnings_surprise_pct: Optional[float] = None
    persist: bool = True


class RunHypothesisRequest(BaseModel):
    symbol: str = "RELIANCE.NS"
    days: int = Field(default=180, ge=60, le=750)
    horizon_bars: int = Field(default=5, ge=1, le=30)
    model_family: str = "logistic_regression"  # logistic_regression | random_forest | gradient_boosting
    use_mock: bool = True
    seed: int = 42


class RunCointegrationRequest(BaseModel):
    symbol_a: str = "HDFCBANK.NS"
    symbol_b: str = "ICICIBANK.NS"
    days: int = Field(default=200, ge=60, le=750)
    use_mock: bool = True


class RunBacktestRequest(BaseModel):
    symbol: str = "RELIANCE.NS"
    strategy: str = "trend_following"
    days: int = Field(default=210, ge=80, le=750)
    initial_capital: float = Field(default=500000.0, gt=1000.0)
    execution_timing: str = "next_open"
    use_mock: bool = True


def _resolve_strategy(name: str):
    nm = name.lower()
    if "momentum" in nm:
        return MomentumBreakoutStrategy()
    if "mean" in nm:
        return MeanReversionStrategy()
    if "volatility" in nm:
        return VolatilityBreakoutStrategy()
    if "vwap" in nm:
        return VWAPReversionStrategy()
    return TrendFollowingStrategy()


@research_router.get("/overview")
def research_overview() -> Dict[str, Any]:
    """System health, data freshness, recent experiments, model status, and data quality summary."""
    ctx = get_research_context()
    obs = ctx.data_pipeline.get_observability_snapshot()
    exps = ctx.experiment_tracker.compare_experiments()[:10]
    models = [m.model_dump() for m in ctx.metadata_store.list_models(limit=10)]
    events = [e.model_dump() for e in ctx.metadata_store.list_events(limit=10)]

    return {
        "timestamp_ist": IndianMarketCalendar.now_ist().isoformat(),
        "epistemic_notice": "Metrics distinguish historical simulation, statistical association, and sample data.",
        "system": {
            "research_mode": settings.research.research_mode,
            "allow_live_execution": settings.research.allow_live_execution,
            "broker_configured": settings.broker.broker_type,
            "ai_configured": bool(settings.ai.api_key),
            "storage": obs["storage"],
        },
        "counts": {
            "datasets": len(obs["recent_datasets"]),
            "experiments": len(exps),
            "registered_models": len(models),
            "events": len(events),
        },
        "latest_experiments": exps[:5],
        "latest_models": models[:5],
        "recent_datasets": obs["recent_datasets"][:5],
    }


@research_router.get("/observatory")
@research_router.get("/observability")
def research_observability() -> Dict[str, Any]:
    """Data Observatory: provider reliability, dataset coverage, missingness, duplicates, freshness."""
    ctx = get_research_context()
    return ctx.data_pipeline.get_observability_snapshot()


@research_router.get("/intelligence")
def list_intelligence_events(symbol: Optional[str] = None, category: Optional[str] = None, limit: int = 50) -> Dict[str, Any]:
    """Market Intelligence: stored classified events + source-tier sentiment disagreement summary."""
    ctx = get_research_context()
    items = ctx.metadata_store.list_events(symbol=symbol, category=category, limit=limit)
    return {
        "count": len(items),
        "disagreement_summary": analyze_sentiment_disagreement(items),
        "events": [i.model_dump() for i in items],
    }


@research_router.post("/intelligence/classify", dependencies=[Depends(verify_api_access)])
def classify_intelligence_event(req: ClassifyEventRequest) -> Dict[str, Any]:
    """Classifies raw financial text, assesses novelty & historical analogs, and persists."""
    ctx = get_research_context()
    rec = ctx.event_engine.process_raw_item(
        title=req.title,
        body=req.body,
        source=req.source,
        symbol_hint=req.symbol_hint,
        earnings_surprise_pct=req.earnings_surprise_pct,
        verification_status=VerificationStatus.UNVERIFIED,
    )
    prior = ctx.metadata_store.list_events(symbol=rec.company_id, limit=100)
    novelty = assess_event_novelty_and_analogs(rec, prior)
    saved = 0
    if req.persist:
        saved = ctx.metadata_store.save_events([rec])
    return {"event": rec.model_dump(), "persisted_new": saved == 1, "novelty": novelty}


@research_router.post("/hypothesis/evaluate", dependencies=[Depends(verify_api_access)])
def evaluate_hypothesis(req: RunHypothesisRequest) -> Dict[str, Any]:
    """Runs an end-to-end chronological quantitative experiment comparing model vs baseline."""
    ctx = get_research_context()
    end_dt = IndianMarketCalendar.now_ist()
    start_dt = end_dt - timedelta(days=req.days)
    priority = ["mock_synthetic"] if req.use_mock else ["yfinance", "mock_synthetic"]

    df, prov, qual = ctx.data_pipeline.ingest_ohlcv(
        symbol=req.symbol,
        category="historical_ohlcv",
        interval="1d",
        start_date=start_dt,
        end_date=end_dt,
        provider_priority=priority,
        persist=True,
    )
    if df.empty or len(df) < 60:
        raise HTTPException(status_code=422, detail=f"Insufficient OHLCV observations for {req.symbol} ({len(df)} rows).")

    feat_df = ctx.feature_engine.build_feature_matrix(df)
    horizon = req.horizon_bars
    fwd_ret = (feat_df["close"].shift(-horizon) / feat_df["close"]) - 1.0
    target_up = (fwd_ret > 0.0).astype(float)

    feature_cols = ["ret_1", "ret_5", "ret_20", "realized_vol_20", "parkinson_vol_20", "volume_z_20", "drawdown_20", "rsi_14"]
    valid = feat_df[feature_cols].notna().all(axis=1) & fwd_ret.notna()
    X_all = feat_df.loc[valid, feature_cols]
    y_bin = target_up.loc[valid].astype(int)
    y_ret = fwd_ret.loc[valid]

    if len(X_all) < 50:
        raise HTTPException(status_code=422, detail="Too few valid aligned feature rows after warmup.")

    tr_sl, va_sl, te_sl = ChronologicalSplitter.train_val_test_split(len(X_all), 0.55, 0.25, purge_gap=horizon)
    X_tr, y_tr = X_all.iloc[tr_sl], y_bin.iloc[tr_sl]
    X_eval = X_all.iloc[va_sl.start : te_sl.stop]
    y_eval = y_bin.iloc[va_sl.start : te_sl.stop]

    if len(X_tr) < 25 or len(X_eval) < 20:
        raise HTTPException(status_code=422, detail="Insufficient split observations after purge gap.")

    model: BaseQuantModel
    if req.model_family == "random_forest":
        model = RandomForestStumpsClassifier(seed=req.seed)
    elif req.model_family == "gradient_boosting":
        model = GradientBoostedClassifier(seed=req.seed)
    else:
        model = LogisticRegressionModel(seed=req.seed)

    baseline = MajorityClassBaseline(seed=req.seed)
    model_meta, calibrator = ctx.model_registry.train_and_evaluate_chronological(
        model=model,
        baseline_model=baseline,
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_eval,
        y_val=y_eval,
        dataset_version=prov.dataset_version,
        feature_version=FEATURE_VERSION,
        training_period=f"{X_tr.index[0].date()}..{X_tr.index[-1].date()}",
        validation_period=f"{X_eval.index[0].date()}..{X_eval.index[-1].date()}",
    )

    # Evaluate statistical test on conditional forward returns predicted > 0.5
    raw_probs = model.predict_raw(X_eval)
    cal_probs = calibrator.transform(raw_probs) if calibrator else raw_probs
    cond_res = ctx.stats_engine.conditional_return_analysis(
        returns=y_ret.iloc[va_sl.start : te_sl.stop].to_numpy(),
        condition_mask=(cal_probs >= 0.5),
        condition_name=f"{req.model_family}_P>=0.5",
    )
    regimes = ctx.regime_engine.classify_series_chronological(df, symbol=req.symbol)

    exp = ctx.experiment_tracker.record_experiment(
        experiment_name=f"{req.symbol}_{req.model_family}_{horizon}d",
        research_hypothesis=f"Do causal technical/volatility features predict {horizon}-bar positive returns in {req.symbol} beyond majority baseline?",
        dataset_version=prov.dataset_version,
        feature_version=FEATURE_VERSION,
        model_version=model_meta.model_id,
        training_period=model_meta.training_period,
        validation_period=model_meta.validation_period,
        test_period="chronological_holdout_evaluated",
        random_seed=req.seed,
        configuration={"symbol": req.symbol, "horizon": horizon, "features": feature_cols, "use_mock": req.use_mock},
        metrics=model_meta.metrics,
        results_summary=(
            f"OOS ROC-AUC={model_meta.metrics.get('roc_auc', 0.5):.3f} vs baseline={model_meta.metrics.get('baseline_roc_auc', 0.5):.3f}, "
            f"Brier={model_meta.calibration_metrics.get('brier_score', 0.25):.3f}."
        ),
        limitations=[
            "Synthetic mock price series reflects random walk test patterns and has zero real alpha."
            if req.use_mock
            else "Single-symbol daily OHLCV sample; survivorship and multiple-testing adjustments required.",
            "Gross forward returns before Indian statutory charges and market impact.",
        ],
        epistemic_status=EpistemicStatus.STATISTICAL_ASSOCIATION,
    )

    return {
        "data_source_type": "SAMPLE_SYNTHETIC_DATA" if req.use_mock else "OBSERVED_YFINANCE_DATA",
        "provenance": prov.model_dump(),
        "quality": qual.model_dump(),
        "experiment": exp.model_dump(),
        "model_metadata": model_meta.model_dump(),
        "conditional_return_test": cond_res,
        "latest_regime": regimes[-1].model_dump() if regimes else None,
        "reliability_curve": ModelEvaluator.classification_metrics(y_eval, cal_probs)["reliability_bins"],
    }


@research_router.post("/cointegration", dependencies=[Depends(verify_api_access)])
def run_cointegration_study(req: RunCointegrationRequest) -> Dict[str, Any]:
    """Runs Engle-Granger residual stationarity cointegration test on two series."""
    ctx = get_research_context()
    end_dt = IndianMarketCalendar.now_ist()
    start_dt = end_dt - timedelta(days=req.days)
    priority = ["mock_synthetic"] if req.use_mock else ["yfinance", "mock_synthetic"]

    df_a, prov_a, _ = ctx.data_pipeline.ingest_ohlcv(req.symbol_a, start_date=start_dt, end_date=end_dt, provider_priority=priority, persist=False)
    df_b, prov_b, _ = ctx.data_pipeline.ingest_ohlcv(req.symbol_b, start_date=start_dt, end_date=end_dt, provider_priority=priority, persist=False)

    aligned = pd.concat([df_a["close"].rename("a"), df_b["close"].rename("b")], axis=1).dropna()
    if len(aligned) < 30:
        raise HTTPException(status_code=422, detail="Insufficient aligned observations for cointegration.")

    res = ctx.stats_engine.engle_granger_cointegration(aligned["a"], aligned["b"])
    return {
        "data_source_type": "SAMPLE_SYNTHETIC_DATA" if req.use_mock else "OBSERVED_YFINANCE_DATA",
        "symbol_a": req.symbol_a,
        "symbol_b": req.symbol_b,
        "provider_a": prov_a.provider,
        "provider_b": prov_b.provider,
        "result": res,
    }


@research_router.get("/experiments")
def list_experiments() -> Dict[str, Any]:
    ctx = get_research_context()
    return {"experiments": ctx.experiment_tracker.compare_experiments()}


@research_router.get("/models")
def list_models() -> Dict[str, Any]:
    ctx = get_research_context()
    return {"models": [m.model_dump() for m in ctx.metadata_store.list_models(limit=100)]}


@research_router.post("/backtest/run", dependencies=[Depends(verify_api_access)])
def run_research_backtest(req: RunBacktestRequest) -> Dict[str, Any]:
    """Executes chronological simulation with benchmark comparison, sensitivity sweep, and regime attribution."""
    ctx = get_research_context()
    end_dt = IndianMarketCalendar.now_ist()
    start_dt = end_dt - timedelta(days=req.days)
    src = ctx.mock_source if req.use_mock else ctx.yfinance_source
    bars = src.get_historical_bars(req.symbol, start_date=start_dt, end_date=end_dt, interval="1d")
    if len(bars) < 60:
        raise HTTPException(status_code=422, detail=f"Insufficient bars retrieved ({len(bars)}).")

    strat = _resolve_strategy(req.strategy)
    timing = "next_open" if req.execution_timing == "next_open" else "close"
    engine = BacktestEngine(strategy=strat, initial_capital=req.initial_capital, execution_timing=timing)  # type: ignore[arg-type]
    res = engine.run(req.symbol, bars)
    if "error" in res:
        raise HTTPException(status_code=422, detail=res["error"])

    suite = BacktestResearchSuite(initial_capital=req.initial_capital)
    sensitivity = suite.run_cost_and_slippage_sensitivity(
        strat, req.symbol, bars, slippage_grid=[0.0005, 0.0010, 0.0020], cost_multipliers=[1.0, 1.5]
    )
    walk_forward = suite.run_walk_forward_oos(strat, req.symbol, bars, n_windows=3, warmup_bars=50)
    regime_breakdown = suite.analyze_regime_performance(req.symbol, bars, res["equity_curve"], min_lookback=50)

    px_df = pd.DataFrame({req.symbol: [float(b.close) for b in bars]}, index=[b.timestamp for b in bars])
    vec_engine = VectorizedPortfolioEngine(initial_capital=req.initial_capital, one_way_cost_and_slippage_bps=8.0)
    vec_sweep = vec_engine.run_ema_crossover_grid(px_df, fast_windows=[5, 10, 20], slow_windows=[20, 50])

    return {
        "data_source_type": "SAMPLE_SYNTHETIC_DATA" if req.use_mock else "OBSERVED_YFINANCE_DATA",
        "backtest": res,
        "sensitivity": sensitivity,
        "walk_forward": walk_forward,
        "regime_attribution": regime_breakdown,
        "vectorized_ema_sweep": vec_sweep,
    }


class RunSeriesStatsRequest(BaseModel):
    symbol: str = "RELIANCE.NS"
    days: int = Field(default=200, ge=60, le=750)
    use_mock: bool = True


class RunFalsifyRequest(BaseModel):
    symbols: List[str] = Field(default_factory=lambda: ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS"])
    days: int = Field(default=365, ge=120, le=1800)
    horizon_bars: int = Field(default=5, ge=1, le=30)
    n_folds: int = Field(default=4, ge=2, le=6)
    n_permutations: int = Field(default=50, ge=20, le=200)
    max_hypotheses: int = Field(default=6, ge=1, le=10)
    use_mock: bool = False
    seed: int = 42
    custom_title: Optional[str] = None
    custom_feature: Optional[str] = None
    custom_operator: str = ">"
    custom_threshold: float = 0.0


@research_router.get("/market-observatory")
def indian_market_observatory() -> Dict[str, Any]:
    """Indian Market Observatory: NSE session status, benchmark indices, sectors, and survivorship audit."""
    now_ist = IndianMarketCalendar.now_ist()
    uni = PointInTimeUniverse()
    return {
        "timestamp_ist": now_ist.isoformat(),
        "is_market_open": IndianMarketCalendar.is_market_open(now_ist),
        "is_entry_allowed": IndianMarketCalendar.is_entry_allowed(now_ist),
        "benchmark_indices": NSE_BENCHMARK_INDICES,
        "sector_counts": {sec: sum(1 for v in NSE_SECTOR_MAP.values() if v == sec) for sec in sorted(set(NSE_SECTOR_MAP.values()))},
        "survivorship_audit": uni.survivorship_audit(date(2020, 1, 1), now_ist.date()),
    }


@research_router.post("/statistics/series", dependencies=[Depends(verify_api_access)])
def analyze_return_series(req: RunSeriesStatsRequest) -> Dict[str, Any]:
    """Computes descriptive normality, ADF stationarity, Ljung-Box ACF, and volatility clustering diagnostics."""
    ctx = get_research_context()
    end_dt = IndianMarketCalendar.now_ist()
    start_dt = end_dt - timedelta(days=req.days)
    priority = ["mock_synthetic"] if req.use_mock else ["yfinance", "mock_synthetic"]
    df, prov, qual = ctx.data_pipeline.ingest_ohlcv(
        symbol=req.symbol, start_date=start_dt, end_date=end_dt, provider_priority=priority, persist=False
    )
    if df.empty or len(df) < 35:
        raise HTTPException(status_code=422, detail=f"Insufficient OHLCV observations for {req.symbol}.")
    rets = df["close"].astype(float).pct_change().dropna().to_numpy()
    return {
        "data_source_type": "SAMPLE_SYNTHETIC_DATA" if req.use_mock else "OBSERVED_YFINANCE_DATA",
        "symbol": req.symbol,
        "provider": prov.provider,
        "descriptive": ctx.stats_engine.descriptive_statistics(rets, name=f"{req.symbol}_ret_1"),
        "adf_returns": ctx.stats_engine.adf_stationarity_test(rets, lags=2),
        "adf_prices": ctx.stats_engine.adf_stationarity_test(df["close"].astype(float).to_numpy(), lags=2),
        "autocorrelation": ctx.stats_engine.autocorrelation_analysis(rets, max_lag=10),
        "volatility": ctx.stats_engine.volatility_analysis(rets),
    }


@research_router.get("/health")
def research_system_health() -> Dict[str, Any]:
    """Returns live system health, security posture, storage dialect, and environment manifest."""
    ctx = get_research_context()
    return collect_system_health(ctx.data_pipeline, ctx.metadata_store)


@research_router.get("/reports")
def research_reports_summary() -> Dict[str, Any]:
    """Generates transparent reproducibility summary across experiments, models, and limitations."""
    ctx = get_research_context()
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "epistemic_standard": "Correlations/models never imply causation; historical backtests never guarantee future profit.",
        "environment_manifest": get_environment_manifest(repo_root=settings.project_root),
        "experiments": ctx.experiment_tracker.compare_experiments()[:20],
        "models": [m.model_dump() for m in ctx.metadata_store.list_models(limit=20)],
    }


@research_router.get("/audit")
def list_audit_records(limit: int = 50) -> Dict[str, Any]:
    """Returns audit trail events, recent decisions, and dataset lineage."""
    ctx = get_research_context()
    events = []
    decisions = []
    try:
        conn = sqlite3.connect(ctx.audit_logger.db_path)
        try:
            conn.row_factory = sqlite3.Row
            ev_rows = conn.execute("SELECT timestamp, event_type, symbol, payload FROM audit_events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            dec_rows = conn.execute("SELECT timestamp, symbol, strategy, strategy_action, ai_action, ai_confidence, risk_approved, risk_reason FROM trade_decisions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            events = [dict(r) for r in ev_rows]
            decisions = [dict(r) for r in dec_rows]
        finally:
            conn.close()
    except Exception as e:
        logger.warning("Audit log read notice: %s", e)

    return {
        "audit_events": events,
        "trade_decisions": decisions,
        "dataset_lineage": ctx.metadata_store.list_dataset_versions(limit=25),
    }


@research_router.post("/falsify/run", dependencies=[Depends(verify_api_access)])
def run_falsify_suite(req: RunFalsifyRequest) -> Dict[str, Any]:
    """Runs APEXQUANT FALSIFY autonomous hypothesis generation, leakage detection, walk-forward, and cost stress."""
    ctx = get_research_context()
    custom_hyps: Optional[List[GeneratedHypothesis]] = None
    if req.custom_title and req.custom_feature:
        from apexquant.core.schemas import HypothesisSpec

        op_val = req.custom_operator if req.custom_operator in (
            ">", ">=", "<", "<=", "gt_expanding_median", "gt_expanding_p75", "lt_expanding_p25"
        ) else ">"
        custom_features = list(dict.fromkeys([req.custom_feature, "ret_5", "realized_vol_20"]))
        custom_hyps = [
            GeneratedHypothesis(
                hypothesis_id="HYP_CUSTOM_USER",
                title=req.custom_title,
                category="custom",
                spec=HypothesisSpec(
                    research_question=f"Custom hypothesis: {req.custom_title} ({req.custom_feature} {op_val} {req.custom_threshold})",
                    null_hypothesis="Custom feature signal fails baseline parity, permutation placebo, or NSE cost checks.",
                    alternative_hypothesis="Custom hypothesis survives causality, FDR, walk-forward, and statutory friction.",
                    dataset_definition=", ".join(req.symbols),
                    measurement_period=f"{req.days}d",
                    feature_definitions=custom_features,
                    statistical_method="APEXQUANT FALSIFY Suite",
                ),
                feature_names=custom_features,
                signal_conditions=[
                    ConditionClause(
                        feature=req.custom_feature,
                        operator=op_val,  # type: ignore[arg-type]
                        threshold=req.custom_threshold,
                        description=req.custom_title,
                    )
                ],
                horizon_bars=req.horizon_bars,
            )
        ]

    batch = ctx.falsify_engine.run_autonomous_batch(
        symbols=req.symbols,
        days=req.days,
        horizon_bars=req.horizon_bars,
        use_mock=req.use_mock,
        seed=req.seed,
        n_folds=req.n_folds,
        n_permutations=req.n_permutations,
        custom_hypotheses=custom_hyps,
        max_hypotheses=req.max_hypotheses,
        persist=True,
    )
    return batch.model_dump(mode="json")


@research_router.post("/falsify/leakage-probe", dependencies=[Depends(verify_api_access)])
def run_falsify_leakage_probe(seed: int = 42) -> Dict[str, Any]:
    """Executes deliberate canary look-ahead & target-correlation leakage detection probes."""
    ctx = get_research_context()
    return ctx.falsify_engine.probe_synthetic_leakage_detection(seed=seed)


@research_router.get("/falsify/reports")
def list_falsify_reports(limit: int = 20) -> Dict[str, Any]:
    """Lists persisted APEXQUANT FALSIFY dossiers from MetadataStore."""
    ctx = get_research_context()
    return {"reports": ctx.metadata_store.list_falsify_reports(limit=limit)}


@research_router.get("/falsify/reports/{batch_id}")
def get_falsify_report_detail(batch_id: str) -> Dict[str, Any]:
    """Retrieves full structured JSON + Markdown dossier for a persisted FALSIFY run."""
    ctx = get_research_context()
    rep = ctx.metadata_store.get_falsify_report(batch_id)
    if not rep:
        raise HTTPException(status_code=404, detail=f"FALSIFY report '{batch_id}' not found.")
    return rep
