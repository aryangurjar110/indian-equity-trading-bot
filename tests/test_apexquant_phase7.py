"""ApexQuant V2 Phase 7 Tests: 12-Section Frontend Workstation, XSS Escaping, V2 Research APIs & Health."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from indian_equity_agent.config import settings
from indian_equity_agent.storage import AnalyticalDatasetStore, MetadataStore
from indian_equity_agent.web import research_api
from indian_equity_agent.web.app import research_workstation_html
from indian_equity_agent.web.research_api import (
    RunBacktestRequest,
    RunSeriesStatsRequest,
    analyze_return_series,
    indian_market_observatory,
    research_observability,
    research_reports_summary,
    research_system_health,
    run_research_backtest,
)


@pytest.fixture
def isolated_ctx(tmp_path, monkeypatch):
    ctx = research_api.ResearchContext()
    ctx.metadata_store = MetadataStore(db_path=tmp_path / "p7_meta.db")
    ctx.analytical_store = AnalyticalDatasetStore(base_dir=tmp_path / "p7_ds")
    ctx.data_pipeline.metadata_store = ctx.metadata_store
    ctx.data_pipeline.analytical_store = ctx.analytical_store
    ctx.model_registry.metadata_store = ctx.metadata_store
    ctx.experiment_tracker.metadata_store = ctx.metadata_store
    monkeypatch.setattr(research_api, "_ctx", ctx)
    return ctx


def test_workstation_12_sections_and_xss_escaping():
    html = research_workstation_html()
    required_labels = [
        "1. Research Overview",
        "2. Indian Market Observatory",
        "3. Event Intelligence",
        "4. Quantitative Research Lab",
        "5. Statistical Analysis",
        "6. Model Laboratory",
        "7. Experiment Registry",
        "8. Historical Simulation",
        "9. Data Observatory",
        "10. Research Reports",
        "11. System Health",
        "12. Audit History",
    ]
    for label in required_labels:
        assert label in html
    assert "function esc(" in html


def test_v2_research_endpoints_and_post_auth_enforcement(isolated_ctx, monkeypatch):
    mkt = indian_market_observatory()
    assert "^NSEI" in mkt["benchmark_indices"].values()
    assert "HDFC.NS" in mkt["survivorship_audit"]["delisted_or_merged_in_window"]

    st = analyze_return_series(RunSeriesStatsRequest(symbol="RELIANCE.NS", days=160, use_mock=True))
    assert "adf_returns" in st and "autocorrelation" in st and "volatility" in st

    hlth = research_system_health()
    assert hlth["epistemic_posture"]["research_mode"] is True
    assert hlth["epistemic_posture"]["allow_live_execution"] is False

    obs = research_observability()
    assert "providers" in obs and "recent_datasets" in obs
    obs_paths = [getattr(r, "path", "") for r in research_api.research_router.routes]
    assert "/api/research/observatory" in obs_paths
    assert "/api/research/observability" in obs_paths

    rep = research_reports_summary()
    assert "environment_manifest" in rep

    bt = run_research_backtest(RunBacktestRequest(symbol="RELIANCE.NS", days=160, use_mock=True))
    assert len(bt["vectorized_ema_sweep"]) == 5

    # Verify /api/research/* POST routes declare _verify_api_access / verify_api_access dependency
    post_routes = [
        r for r in research_api.research_router.routes
        if "POST" in getattr(r, "methods", set())
    ]
    assert len(post_routes) >= 5
    for route in post_routes:
        deps = [d.dependency.__name__ for d in route.dependencies]
        assert "verify_api_access" in deps

    monkeypatch.setattr(settings.security, "api_auth_token", "strict-v2-token")
    from apexquant.api.security import verify_api_access
    with pytest.raises(HTTPException):
        verify_api_access(authorization=None)
