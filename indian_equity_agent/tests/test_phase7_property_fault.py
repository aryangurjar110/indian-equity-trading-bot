"""Phase 7 Tests: Invariants, Statistical Properties, Fault Injection, and Security Controls."""

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from indian_equity_agent.config import settings
from indian_equity_agent.core.models import OrderSide, ProductType
from indian_equity_agent.data_platform import MarketDataPipeline
from indian_equity_agent.execution.cost_calculator import IndianCostCalculator
from indian_equity_agent.research import StatisticalResearchEngine, student_t_two_tailed_p
from indian_equity_agent.risk.kill_switch import KillSwitch
from indian_equity_agent.storage import AnalyticalDatasetStore, MetadataStore
from indian_equity_agent.web.app import _verify_api_access


def test_cost_calculator_financial_invariants():
    """Verify exact accounting & statutory invariants across varied quantities, prices, and sides."""
    calc = IndianCostCalculator()
    rng = np.random.default_rng(2026)

    for _ in range(50):
        qty = int(rng.integers(1, 500))
        p_in = float(round(rng.uniform(20.0, 5000.0), 2))
        p_out = float(round(p_in * rng.uniform(0.85, 1.15), 2))
        prod = ProductType.MIS if rng.random() > 0.4 else ProductType.CNC
        is_short = bool(rng.random() > 0.5)

        res = calc.calculate_roundtrip_costs(
            quantity=qty,
            entry_price=p_in,
            exit_price=p_out,
            is_short=is_short,
            product=prod,
        )
        assert res["total_charges"] >= 0.0
        assert res["brokerage"] >= 0.0
        assert res["stt"] >= 0.0
        assert res["gst"] >= 0.0
        assert res["net_pnl"] == pytest.approx(round(res["gross_pnl"] - res["total_charges"], 2), abs=0.02)
        assert res["total_charges"] == pytest.approx(
            round(res["brokerage"] + res.get("dp_charges", 0.0) + res["total_taxes"], 2), abs=0.02
        )

    # Single-leg invariants: MIS Buy has zero STT; MIS Sell has zero Stamp Duty; CNC Sell includes DP charges
    buy_leg = calc.calculate_single_leg_costs(OrderSide.BUY, 25, 1000.0, ProductType.MIS)
    sell_leg = calc.calculate_single_leg_costs(OrderSide.SELL, 25, 1000.0, ProductType.MIS)
    assert buy_leg["stt"] == 0.0 and buy_leg["stamp_duty"] > 0.0 and buy_leg["dp_charges"] == 0.0
    assert sell_leg["stamp_duty"] == 0.0 and sell_leg["stt"] > 0.0 and sell_leg["dp_charges"] == 0.0
    cnc_sell = calc.calculate_single_leg_costs(OrderSide.SELL, 2, 150.0, ProductType.CNC)
    assert cnc_sell["dp_charges"] == pytest.approx(20.0, abs=1e-6)
    cnc_micro_sell = calc.calculate_single_leg_costs(OrderSide.SELL, 1, 50.0, ProductType.CNC)
    assert cnc_micro_sell["dp_charges"] == pytest.approx(3.50, abs=1e-6)


def test_statistical_properties_and_fault_injection(tmp_path):
    """Verify mathematical symmetry/monotonicity and graceful handling of corrupted inputs."""
    stats = StatisticalResearchEngine()

    # t-test symmetry and probability bounds
    for t_val in [0.0, 0.5, 1.96, 3.5, 10.0]:
        p_pos = student_t_two_tailed_p(t_val, 25)
        p_neg = student_t_two_tailed_p(-t_val, 25)
        assert 0.0 <= p_pos <= 1.0
        assert p_pos == pytest.approx(p_neg, abs=1e-12)
    assert student_t_two_tailed_p(0.0, 25) == pytest.approx(1.0, abs=1e-9)

    # Multiple-testing monotonicity: Bonferroni >= Holm >= Benjamini-Hochberg >= raw
    raw = [0.002, 0.015, 0.04, 0.20, 0.65]
    bonf = stats.multiple_testing_correction(raw, "bonferroni")["adjusted_p_values"]
    holm = stats.multiple_testing_correction(raw, "holm")["adjusted_p_values"]
    bh = stats.multiple_testing_correction(raw, "benjamini_hochberg")["adjusted_p_values"]
    for i in range(len(raw)):
        assert raw[i] <= bh[i] <= holm[i] + 1e-6
        assert holm[i] <= bonf[i] + 1e-6
        assert bonf[i] <= 1.0

    # Fault injection: NaN / Inf / constant arrays in stats engine
    res_nan = stats.one_sample_t_test([float("nan"), float("inf"), float("-inf")])
    assert res_nan.sample_size == 0
    assert res_nan.reject_null is False

    corr_const = stats.correlation_analysis([1.0, 1.0, 1.0, 1.0], [2.0, 3.0, 4.0, 5.0])
    assert corr_const.reject_null is False

    # Fault injection: corrupt KillSwitch file on disk fails SAFE (engages circuit breaker)
    corrupt_ks = tmp_path / "corrupt_ks.json"
    corrupt_ks.write_text("{BROKEN_JSON::", encoding="utf-8")
    ks = KillSwitch(state_file=corrupt_ks)
    assert ks.is_active is True

    # Fault injection: empty dataframe audit does not crash
    pipe = MarketDataPipeline(
        metadata_store=MetadataStore(db_path=tmp_path / "m.db"),
        analytical_store=AnalyticalDatasetStore(base_dir=tmp_path / "ds"),
    )
    clean, rep = pipe.audit_ohlcv_dataframe("BAD", pd.DataFrame(), "test", "v0")
    assert clean.empty and rep.is_stale is True


def test_api_bearer_token_enforcement(monkeypatch):
    """Verify state-mutating API dependency blocks missing or mismatched Bearer tokens when enabled."""
    monkeypatch.setattr(settings.security, "api_auth_token", "secret-research-token")

    with pytest.raises(HTTPException) as exc1:
        _verify_api_access(authorization=None)
    assert exc1.value.status_code == 401

    with pytest.raises(HTTPException) as exc2:
        _verify_api_access(authorization="Bearer wrong-token")
    assert exc2.value.status_code == 401

    # Matching bearer token succeeds
    _verify_api_access(authorization="Bearer secret-research-token")
