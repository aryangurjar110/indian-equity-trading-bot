"""Phase 1 Foundation Tests: Safety defaults, causal indicators, schemas, redaction, and isolation."""

import numpy as np
import pandas as pd
import pytest

from indian_equity_agent.config import SystemConfig
from indian_equity_agent.core.logging_utils import redact_secrets
from indian_equity_agent.core.research_models import (
    EpistemicStatus,
    EventCategory,
    HypothesisSpec,
)
from indian_equity_agent.indicators.technical import compute_supertrend, compute_vwap
from indian_equity_agent.execution.paper_broker import PaperBroker
from indian_equity_agent.web.trader_service import AutonomousTraderService
from indian_equity_agent.risk.kill_switch import KillSwitch


def test_research_mode_safe_defaults():
    """Verify real-money execution is disabled by default in a clean configuration."""
    cfg = SystemConfig()
    assert cfg.research.research_mode is True
    assert cfg.research.allow_live_execution is False


def test_secret_redaction_filter():
    raw = "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.secret.sig api_key=abc123456 access_token='my_tok'"
    clean = redact_secrets(raw)
    assert "eyJhbGci" not in clean
    assert "abc123456" not in clean
    assert "my_tok" not in clean
    assert "***REDACTED***" in clean


def test_indicators_strictly_causal_no_bfill_leakage():
    """Altering future bars must NEVER change past VWAP or Supertrend values (no bfill leakage)."""
    dates = pd.date_range("2026-09-01 09:15", periods=40, freq="15min")
    df1 = pd.DataFrame({
        "open": np.linspace(100, 120, 40),
        "high": np.linspace(101, 122, 40),
        "low": np.linspace(99, 119, 40),
        "close": np.linspace(100, 121, 40),
        "volume": [0] * 5 + [10000] * 35,
    }, index=dates)

    df2 = df1.copy()
    # Mutate future bars (indices 25..39) drastically
    df2.iloc[25:, df2.columns.get_loc("close")] = 500.0
    df2.iloc[25:, df2.columns.get_loc("high")] = 520.0
    df2.iloc[25:, df2.columns.get_loc("low")] = 480.0
    df2.iloc[25:, df2.columns.get_loc("volume")] = 999999

    vwap1 = compute_vwap(df1)
    vwap2 = compute_vwap(df2)
    pd.testing.assert_series_equal(vwap1.iloc[:25], vwap2.iloc[:25])

    st1, dir1 = compute_supertrend(df1["high"], df1["low"], df1["close"])
    st2, dir2 = compute_supertrend(df2["high"], df2["low"], df2["close"])
    pd.testing.assert_series_equal(st1.iloc[:25], st2.iloc[:25])
    pd.testing.assert_series_equal(dir1.iloc[:25], dir2.iloc[:25])


def test_trader_service_isolates_evolution_files(tmp_path):
    """Passing a custom state_file must isolate strategy evolution & trade journal in tmp_path."""
    ks = KillSwitch(state_file=tmp_path / "ks.json")
    broker = PaperBroker(initial_capital=100000.0)
    svc = AutonomousTraderService(broker=broker, kill_switch=ks, state_file=tmp_path / "trader.json")
    assert svc.evolution_engine.state_file.parent == tmp_path
    assert svc.evolution_engine.history_file.parent == tmp_path


def test_research_models_validation():
    spec = HypothesisSpec(
        research_question="Do earnings surprises shift 5-day abnormal returns?",
        null_hypothesis="Mean 5-day CAR = 0",
        alternative_hypothesis="Mean 5-day CAR != 0",
        dataset_definition="NSE large-cap daily bars 2024-2026",
        measurement_period="2024-01-01 to 2026-01-01",
        feature_definitions=["car_5d", "earnings_surprise_pct"],
        statistical_method="One-sample t-test with Benjamini-Hochberg FDR",
    )
    assert spec.alpha == 0.05
    assert EpistemicStatus.RESEARCH_HYPOTHESIS.value == "RESEARCH_HYPOTHESIS"
    assert EventCategory.EARNINGS_SURPRISE.value == "EARNINGS_SURPRISE"
