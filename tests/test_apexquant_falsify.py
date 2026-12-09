"""Tests for APEXQUANT FALSIFY autonomous hypothesis falsification & leakage detection engine."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi import HTTPException

from apexquant.agent.tools import build_default_tool_registry
from apexquant.api.security import verify_api_access
from apexquant.core.schemas import EpistemicStatus, HypothesisSpec
from apexquant.data.storage import AnalyticalDatasetStore, MetadataStore
from apexquant.falsify import (
    ApexQuantFalsifyEngine,
    ConditionClause,
    FalsificationVerdict,
    GeneratedHypothesis,
    HypothesisGenerator,
)
from indian_equity_agent.data_platform import MarketDataPipeline
from indian_equity_agent.market_data.mock_live_source import MockMarketDataSource
from indian_equity_agent.models import QuantModelRegistry
from indian_equity_agent.research import ExperimentTracker, StatisticalResearchEngine
from indian_equity_agent.web import research_api


@pytest.fixture()
def isolated_falsify_env(tmp_path: Path):
    store = MetadataStore(db_path=tmp_path / "falsify_meta.db")
    analytical = AnalyticalDatasetStore(base_dir=tmp_path / "analytical")
    mock_src = MockMarketDataSource(seed=42)
    pipeline = MarketDataPipeline(
        providers={"mock_synthetic": mock_src, "yfinance": mock_src},
        metadata_store=store,
        analytical_store=analytical,
    )
    stats = StatisticalResearchEngine()
    tracker = ExperimentTracker(metadata_store=store)
    engine = ApexQuantFalsifyEngine(
        data_pipeline=pipeline,
        stats_engine=stats,
        experiment_tracker=tracker,
        metadata_store=store,
    )
    return engine, store, pipeline, tmp_path


def test_hypothesis_generator_catalog_and_custom_spec():
    gen = HypothesisGenerator()
    hyps = gen.generate(
        universe_symbols=["RELIANCE.NS", "TCS.NS"],
        horizon_bars=5,
        max_hypotheses=6,
    )
    assert len(hyps) == 6
    ids = [h.hypothesis_id for h in hyps]
    assert len(set(ids)) == 6
    assert all(h.feature_names for h in hyps)

    custom = GeneratedHypothesis(
        hypothesis_id="HYP_USER_TEST",
        title="Custom RSI test",
        category="custom",
        spec=HypothesisSpec(
            research_question="Does low RSI predict 5-day bounce?",
            null_hypothesis="No edge.",
            alternative_hypothesis="Positive net edge.",
            dataset_definition="RELIANCE.NS",
            measurement_period="365d",
            feature_definitions=["rsi_14"],
            statistical_method="FALSIFY",
        ),
        feature_names=["rsi_14", "ret_5"],
        signal_conditions=[ConditionClause(feature="rsi_14", operator="<", threshold=35.0)],
        horizon_bars=5,
    )
    with_custom = gen.generate(
        universe_symbols=["RELIANCE.NS"],
        horizon_bars=5,
        include_custom=[custom],
        max_hypotheses=4,
    )
    assert any(h.hypothesis_id == "HYP_USER_TEST" for h in with_custom)


def test_leakage_canary_and_forced_leaky_feature_falsification(isolated_falsify_env):
    engine, _, pipeline, _ = isolated_falsify_env
    probe = engine.probe_synthetic_leakage_detection(seed=42)
    assert probe["canary_passed"] is True
    assert probe["production_pipeline_clean"] is True
    assert probe["leaky_prefix_probe"]["detected"] is True
    assert probe["leaky_target_corr_probe"]["detected"] is True

    # Build a synthetic panel and inject deliberate future close shift directly
    bars = MockMarketDataSource(seed=7).get_historical_bars("RELIANCE.NS", limit=240)
    raw_df = pd.DataFrame([b.model_dump() for b in bars]).set_index("timestamp")

    def leaky_builder(df: pd.DataFrame) -> pd.DataFrame:
        out = engine.feature_registry.compute_market_features(df)
        close = df["close"].astype(float)
        out["leaky_fut_ret"] = (close.shift(-1) / close) - 1.0
        return out

    feat_df = leaky_builder(raw_df)
    feat_df["_symbol"] = "RELIANCE.NS"
    feat_df = feat_df.reset_index()

    leaky_hyp = GeneratedHypothesis(
        hypothesis_id="HYP_LEAKY_ORACLE",
        title="Deliberate Future-Shift Leakage Oracle",
        category="custom",
        spec=HypothesisSpec(
            research_question="Can FALSIFY catch look-ahead leakage despite near-perfect signal fit?",
            null_hypothesis="No valid causal signal.",
            alternative_hypothesis="Leaky oracle appears profitable.",
            dataset_definition="RELIANCE.NS synthetic",
            measurement_period="240 bars",
            feature_definitions=["leaky_fut_ret", "ret_5"],
            statistical_method="Canary test",
        ),
        feature_names=["leaky_fut_ret", "ret_5"],
        signal_conditions=[ConditionClause(feature="leaky_fut_ret", operator=">", threshold=0.0)],
        horizon_bars=5,
    )

    report = engine.falsify_single(
        hypothesis=leaky_hyp,
        panel=feat_df,
        epistemic=EpistemicStatus.SAMPLE_SYNTHETIC_DATA,
        quality_reports=[],
        dataset_version="ds_canary_v1",
        dataset_checksum="0" * 64,
        date_range="2025-01-01..2025-12-31",
        raw_sample_df=raw_df,
        seed=42,
        n_folds=3,
        n_permutations=15,
        feature_builder_for_audit=leaky_builder,
    )
    assert report.critical_leakage_detected is True
    assert report.verdict == FalsificationVerdict.FALSIFIED
    assert any(b.detected and b.severity == "CRITICAL" for b in report.bias_findings)


def test_autonomous_batch_disproves_synthetic_noise_and_persists_dossier(isolated_falsify_env):
    engine, store, _, _ = isolated_falsify_env
    batch = engine.run_autonomous_batch(
        symbols=["RELIANCE.NS", "TCS.NS"],
        days=260,
        horizon_bars=5,
        use_mock=True,
        seed=42,
        n_folds=3,
        n_permutations=20,
        max_hypotheses=4,
        persist=True,
    )
    assert batch.data_source_type == EpistemicStatus.SAMPLE_SYNTHETIC_DATA
    assert batch.total_generated == 4
    # Synthetic non-evidence guard must never certify genuine market edge
    assert batch.survived_provisional_count == 0
    assert batch.falsified_count + batch.inconclusive_count + batch.rejected_invalid_data_count == 4
    assert "APEXQUANT FALSIFY" in batch.markdown_report

    for rep in batch.reports:
        if rep.walk_forward_folds:
            assert all(f.purge_gap_bars >= 5 for f in rep.walk_forward_folds)
        if rep.cost_sensitivity is not None:
            assert len(rep.cost_sensitivity.tiers) == 4
            labels = [t.label for t in rep.cost_sensitivity.tiers]
            assert any("Frictionless" in lb for lb in labels)
            assert any("2.0x" in lb for lb in labels)

    # DB Persistence check
    listed = store.list_falsify_reports(limit=10)
    assert len(listed) == 1
    assert listed[0]["batch_id"] == batch.batch_id
    loaded = store.get_falsify_report(batch.batch_id)
    assert loaded is not None
    assert loaded["batch_id"] == batch.batch_id
    assert len(loaded["reports"]) == 4


def test_falsify_api_routes_auth_and_workstation_wiring(tmp_path: Path, monkeypatch):
    # Verify POST routes keep verify_api_access dependency guard
    for route in research_api.research_router.routes:
        methods = getattr(route, "methods", set())
        path = getattr(route, "path", "")
        if "POST" in methods and "/falsify/" in path:
            deps = [dep.dependency for dep in getattr(route, "dependencies", [])]
            assert verify_api_access in deps, f"{path} missing verify_api_access"

    # Patch isolated context
    store = MetadataStore(db_path=tmp_path / "api_meta.db")
    analytical = AnalyticalDatasetStore(base_dir=tmp_path / "api_ana")
    mock_src = MockMarketDataSource(seed=17)

    ctx = research_api.ResearchContext.__new__(research_api.ResearchContext)
    ctx.metadata_store = store
    ctx.analytical_store = analytical
    ctx.mock_source = mock_src
    ctx.yfinance_source = mock_src
    ctx.data_pipeline = MarketDataPipeline(
        providers={"yfinance": mock_src, "mock_synthetic": mock_src},
        metadata_store=store,
        analytical_store=analytical,
    )
    ctx.stats_engine = StatisticalResearchEngine()
    ctx.model_registry = QuantModelRegistry(metadata_store=store)
    ctx.experiment_tracker = ExperimentTracker(metadata_store=store)
    ctx.falsify_engine = ApexQuantFalsifyEngine(
        data_pipeline=ctx.data_pipeline,
        stats_engine=ctx.stats_engine,
        experiment_tracker=ctx.experiment_tracker,
        metadata_store=store,
    )
    monkeypatch.setattr(research_api, "_ctx", ctx)

    probe_out = research_api.run_falsify_leakage_probe(seed=42)
    assert probe_out["canary_passed"] is True

    req = research_api.RunFalsifyRequest(
        symbols=["RELIANCE.NS", "TCS.NS"],
        days=240,
        horizon_bars=5,
        n_folds=3,
        n_permutations=20,
        max_hypotheses=3,
        use_mock=True,
        custom_title="Custom Liquidity Check",
        custom_feature="ret_5",
        custom_operator=">",
        custom_threshold=0.0,
    )
    res = research_api.run_falsify_suite(req)
    assert res["batch_id"].startswith("FLSBATCH_")
    assert res["survived_provisional_count"] == 0
    assert len(res["reports"]) == 3

    listed = research_api.list_falsify_reports(limit=10)
    assert any(item["batch_id"] == res["batch_id"] for item in listed["reports"])

    detail = research_api.get_falsify_report_detail(res["batch_id"])
    assert detail["batch_id"] == res["batch_id"]

    with pytest.raises(HTTPException) as exc_info:
        research_api.get_falsify_report_detail("FALSIFY_NON_EXISTENT")
    assert exc_info.value.status_code == 404

    # Check workstation UI hooks match API JSON contract
    html = Path("frontend/workstation.html").read_text(encoding="utf-8")
    for token in (
        "runFalsifyBatch",
        "runFalsifyLeakageProbe",
        "loadFalsifyHistory",
        "candidate_roc_auc",
        "baseline_roc_auc",
        "bh_fdr_adjusted_p",
        "check_name",
    ):
        assert token in html


def test_agent_tool_integrates_falsify_while_preserving_16_tools(isolated_falsify_env, monkeypatch):
    engine, store, pipeline, _ = isolated_falsify_env
    ctx = research_api.ResearchContext.__new__(research_api.ResearchContext)
    ctx.metadata_store = store
    ctx.data_pipeline = pipeline
    ctx.stats_engine = StatisticalResearchEngine()
    ctx.experiment_tracker = ExperimentTracker(metadata_store=store)
    ctx.falsify_engine = engine
    monkeypatch.setattr(research_api, "_ctx", ctx)

    registry = build_default_tool_registry()
    assert len(registry.list_specs()) == 16

    result = registry.execute(
        tool_name="test_statistical_hypothesis",
        step_id="step_falsify_1",
        arguments={
            "symbol": "RELIANCE.NS",
            "symbols": ["RELIANCE.NS", "TCS.NS"],
            "days": 240,
            "horizon_bars": 5,
            "n_folds": 3,
            "n_permutations": 20,
            "max_hypotheses": 3,
            "use_mock": True,
            "falsify": True,
        },
    )
    assert result.success is True
    assert result.data_source_type == EpistemicStatus.SAMPLE_SYNTHETIC_DATA.value
    payload = result.output
    assert payload["batch_id"].startswith("FLSBATCH_")
    assert payload["survived_provisional_count"] == 0
    assert len(payload["verdicts"]) == 3
