"""ApexQuant V2 Phase 1 Tests: Package layout, core interfaces, symbol normalization, and API security."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi import HTTPException

from apexquant import __version__
from apexquant.api.security import RateLimitMiddleware, verify_api_access
from apexquant.core import (
    AnalyticalStoreProtocol,
    MarketDataProvider,
    QuantModelProtocol,
    extract_exchange,
    format_bse_symbol,
    format_nse_symbol,
    get_environment_manifest,
    hash_dataframe,
    hash_dict,
    is_index_symbol,
    normalize_symbol,
    settings,
)
from indian_equity_agent.config import settings as legacy_settings
from indian_equity_agent.data_platform import MarketDataPipeline
from indian_equity_agent.market_data.mock_live_source import MockMarketDataSource
from indian_equity_agent.models import LogisticRegressionModel
from indian_equity_agent.storage import AnalyticalDatasetStore


def test_apexquant_version_and_shim_parity():
    assert __version__ == "2.0.0"
    assert settings.research.research_mode is legacy_settings.research.research_mode
    assert settings.research.allow_live_execution is False
    assert (settings.project_root / "pyproject.toml").exists()


def test_canonical_symbol_utilities():
    assert normalize_symbol(" reliance.ns ") == "RELIANCE"
    assert normalize_symbol("TCS.BO") == "TCS"
    assert normalize_symbol("^NSEI") == "^NSEI"

    assert format_nse_symbol("infy") == "INFY.NS"
    assert format_nse_symbol("INFY.BO") == "INFY.BO"
    assert format_nse_symbol("^NSEI") == "^NSEI"
    assert format_bse_symbol("tcs") == "TCS.BO"

    assert extract_exchange("RELIANCE.NS") == "NSE"
    assert extract_exchange("TCS.BO") == "BSE"
    assert extract_exchange("^INDIAVIX") == "INDEX"
    assert is_index_symbol("^NSEI") is True
    assert is_index_symbol("RELIANCE.NS") is False


def test_protocol_compliance_and_versioning():
    src = MockMarketDataSource(seed=7)
    store = AnalyticalDatasetStore()
    model = LogisticRegressionModel(seed=7)

    assert isinstance(src, MarketDataProvider)
    assert isinstance(store, AnalyticalStoreProtocol)
    assert isinstance(model, QuantModelProtocol)
    assert isinstance(MarketDataPipeline, type)

    h1 = hash_dict({"b": 2, "a": 1})
    h2 = hash_dict({"a": 1, "b": 2})
    assert h1 == h2 and len(h1) == 64

    df1 = pd.DataFrame({"close": [100.0, 101.0], "open": [99.0, 100.0]})
    df2 = pd.DataFrame({"open": [99.0, 100.0], "close": [100.0, 101.0]})
    assert hash_dataframe(df1) == hash_dataframe(df2)

    manifest = get_environment_manifest(repo_root=settings.project_root)
    assert "python_version" in manifest
    assert "numpy" in manifest["packages"]


def test_api_bearer_and_rate_limiting(monkeypatch):
    monkeypatch.setattr(settings.security, "api_auth_token", "tok-123")
    with pytest.raises(HTTPException) as exc:
        verify_api_access(authorization="Bearer wrong")
    assert exc.value.status_code == 401
    verify_api_access(authorization="Bearer tok-123")

    monkeypatch.setattr(settings.security, "max_requests_per_minute", 2)
    mw = RateLimitMiddleware(app=None, max_requests_per_minute=2)

    class _Resp:
        def __init__(self):
            self.status_code = 200
            self.headers = {}

    async def _call_next(_req):
        return _Resp()

    req = SimpleNamespace(client=SimpleNamespace(host="10.0.0.1"))

    def _drive(coro):
        try:
            while True:
                coro.send(None)
        except StopIteration as stop:
            return stop.value

    r1 = _drive(mw.dispatch(req, _call_next))
    r2 = _drive(mw.dispatch(req, _call_next))
    r3 = _drive(mw.dispatch(req, _call_next))
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert r3.headers["X-RateLimit-Limit"] == "2"
