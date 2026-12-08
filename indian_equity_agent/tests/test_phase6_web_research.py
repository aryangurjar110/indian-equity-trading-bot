"""Phase 6 Tests: Research API Endpoints, Workstation UI, Hypothesis & Backtest API Flows."""

import pytest

from indian_equity_agent.storage import AnalyticalDatasetStore, MetadataStore
from indian_equity_agent.web import research_api
from indian_equity_agent.web.app import get_settings, get_status, research_workstation_html
from indian_equity_agent.web.research_api import (
    ClassifyEventRequest,
    ResearchContext,
    RunBacktestRequest,
    RunCointegrationRequest,
    RunHypothesisRequest,
    classify_intelligence_event,
    evaluate_hypothesis,
    list_audit_records,
    list_experiments,
    list_intelligence_events,
    list_models,
    research_observability,
    research_overview,
    run_cointegration_study,
    run_research_backtest,
)


@pytest.fixture
def isolated_research_ctx(tmp_path, monkeypatch):
    ctx = ResearchContext()
    ctx.metadata_store = MetadataStore(db_path=tmp_path / "res_meta.db")
    ctx.analytical_store = AnalyticalDatasetStore(base_dir=tmp_path / "res_ds")
    ctx.data_pipeline.metadata_store = ctx.metadata_store
    ctx.data_pipeline.analytical_store = ctx.analytical_store
    ctx.model_registry.metadata_store = ctx.metadata_store
    ctx.experiment_tracker.metadata_store = ctx.metadata_store
    monkeypatch.setattr(research_api, "_ctx", ctx)
    return ctx


def test_research_workstation_endpoints_and_ui(isolated_research_ctx):
    html = research_workstation_html()
    assert "ApexQuant" in html
    assert "Quantitative Research" in html
    assert "Model Laboratory" in html
    assert "Data Observatory" in html

    st = get_status()
    assert st["research_mode"] is True
    assert st["broker_type"] == "PAPER"

    s = get_settings()
    assert s["allow_live_execution"] is False

    ov = research_overview()
    assert "system" in ov and "counts" in ov
    assert ov["system"]["allow_live_execution"] is False

    ev_res = classify_intelligence_event(ClassifyEventRequest(
        title="Infosys wins multi-year cloud transformation contract and upgrades revenue outlook",
        source="reuters",
        persist=True,
    ))
    assert ev_res["persisted_new"] is True
    assert ev_res["event"]["company_id"] == "INFY"
    listed = list_intelligence_events(symbol="INFY")
    assert listed["count"] == 1

    hyp = evaluate_hypothesis(RunHypothesisRequest(
        symbol="RELIANCE.NS",
        days=220,
        horizon_bars=5,
        model_family="logistic_regression",
        use_mock=True,
    ))
    assert hyp["data_source_type"] == "SAMPLE_SYNTHETIC_DATA"
    assert "roc_auc" in hyp["model_metadata"]["metrics"]
    assert len(list_experiments()["experiments"]) == 1
    assert len(list_models()["models"]) == 1

    coint = run_cointegration_study(RunCointegrationRequest(
        symbol_a="RELIANCE.NS",
        symbol_b="TCS.NS",
        days=220,
        use_mock=True,
    ))
    assert "residual_adf_statistic" in coint["result"]

    bt = run_research_backtest(RunBacktestRequest(
        symbol="RELIANCE.NS",
        strategy="trend_following",
        days=220,
        execution_timing="next_open",
        use_mock=True,
    ))
    assert bt["backtest"]["epistemic_status"] == "HISTORICAL_SIMULATION"
    assert len(bt["sensitivity"]) == 6

    obs = research_observability()
    assert len(obs["recent_datasets"]) >= 1

    aud = list_audit_records()
    assert len(aud["dataset_lineage"]) >= 1
