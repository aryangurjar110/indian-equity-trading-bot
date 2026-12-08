"""Phase 3 Tests: Statistical Inference, Cointegration, Event Studies, and Experiment Tracking."""

from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import pytest

from indian_equity_agent.research import (
    EventStudyEngine,
    EventWindowConfig,
    ExperimentTracker,
    StatisticalResearchEngine,
    student_t_two_tailed_p,
)
from indian_equity_agent.storage import MetadataStore


def test_descriptive_and_hypothesis_tests():
    stats = StatisticalResearchEngine()
    rng = np.random.default_rng(42)
    sample_zero = rng.normal(loc=0.0, scale=0.01, size=200)
    sample_pos = rng.normal(loc=0.02, scale=0.01, size=200)

    desc = stats.descriptive_statistics(sample_zero, "null_returns")
    assert desc["n"] == 200
    assert desc["is_normal_at_05"] is True

    # Two-tailed t(df=10) at t=2.228 is ~0.05
    assert abs(student_t_two_tailed_p(2.228, 10) - 0.05) < 0.002

    res_null = stats.one_sample_t_test(sample_zero, pop_mean=0.0)
    assert res_null.reject_null is False

    res_pos = stats.one_sample_t_test(sample_pos, pop_mean=0.0)
    assert res_pos.reject_null is True
    assert res_pos.effect_size > 1.0

    welch = stats.welch_two_sample_test(sample_pos, sample_zero)
    assert welch.reject_null is True
    mw = stats.mann_whitney_u_test(sample_pos, sample_zero)
    assert mw["p_value"] < 0.001


def test_correlation_regression_and_bootstrap():
    stats = StatisticalResearchEngine()
    rng = np.random.default_rng(123)
    x = rng.normal(0, 1, 150)
    y = 2.5 * x - 1.0 + rng.normal(0, 0.5, 150)

    corr = stats.correlation_analysis(x, y)
    assert corr.effect_size > 0.90
    assert corr.reject_null is True

    ols = stats.ols_regression(y, x.reshape(-1, 1), feature_names=["factor_x"])
    assert abs(ols["coefficients"][0]["estimate"] - (-1.0)) < 0.2
    assert abs(ols["coefficients"][1]["estimate"] - 2.5) < 0.2
    assert ols["r_squared"] > 0.85

    boot = stats.bootstrap_confidence_interval(y, statistic_fn="mean", n_resamples=400, block_size=5, seed=99)
    assert boot["ci_low"] < boot["point_estimate"] < boot["ci_high"]
    # Reproducibility check
    boot2 = stats.bootstrap_confidence_interval(y, statistic_fn="mean", n_resamples=400, block_size=5, seed=99)
    assert boot == boot2


def test_stationarity_cointegration_and_autocorrelation():
    stats = StatisticalResearchEngine()
    rng = np.random.default_rng(7)
    n = 200

    # Stationary AR(1): y_t = 0.4 * y_{t-1} + eps
    ar1 = np.zeros(n)
    for t in range(1, n):
        ar1[t] = 0.4 * ar1[t - 1] + rng.normal(0, 1)
    adf_stat = stats.adf_stationarity_test(ar1, lags=1)
    assert adf_stat["is_stationary_at_05"] is True

    # Non-stationary Random Walk
    rw = np.cumsum(rng.normal(0, 1, n))
    adf_rw = stats.adf_stationarity_test(rw, lags=1)
    assert adf_rw["adf_statistic"] > -2.86

    # Cointegrated pair: A = 2*B + stationary noise
    b = 100.0 + np.cumsum(rng.normal(0, 1, n))
    a = 10.0 + 2.0 * b + 0.3 * ar1
    eg = stats.engle_granger_cointegration(a, b, lags=1)
    assert eg["is_cointegrated_at_05"] is True
    assert abs(eg["hedge_ratio"] - 2.0) < 0.1

    acf = stats.autocorrelation_analysis(ar1, max_lag=5)
    assert acf["serial_dependence_detected_at_05"] is True


def test_multiple_testing_and_bayesian():
    stats = StatisticalResearchEngine()
    raw_p = [0.001, 0.015, 0.04, 0.25, 0.80]
    bh = stats.multiple_testing_correction(raw_p, method="benjamini_hochberg", alpha=0.05)
    bonf = stats.multiple_testing_correction(raw_p, method="bonferroni", alpha=0.05)

    assert bonf["adjusted_p_values"][0] == pytest.approx(0.005, rel=1e-4)
    assert bh["adjusted_p_values"][2] >= raw_p[2]
    assert bh["rejected"][0] is True
    assert bh["rejected"][3] is False

    beta_res = stats.bayesian_beta_binomial(successes=60, trials=100, prior_alpha=2, prior_beta=2)
    assert 0.50 < beta_res["posterior_mean"] < 0.65
    norm_res = stats.bayesian_normal_mean([0.01, 0.02, 0.015, 0.005, 0.01], prior_mean=0.0, prior_std=0.01)
    assert norm_res["posterior_mean"] > 0.0


def test_event_study_detects_abnormal_shock_and_avoids_leakage():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", periods=220, freq="B")
    mkt = pd.Series(rng.normal(0.0005, 0.01, 220), index=dates)

    # Stock follows market with beta=1.2, plus a +4% abnormal shock on event days
    stock_series = {}
    events = []
    for s_idx in range(10):
        sym = f"SYM{s_idx}.NS"
        ret = 1.2 * mkt + pd.Series(rng.normal(0.0, 0.005, 220), index=dates)
        ev_idx = 110 + s_idx * 5
        ret.iloc[ev_idx] += 0.045  # +4.5% shock on event bar
        stock_series[sym] = ret
        events.append((sym, dates[ev_idx]))

    engine = EventStudyEngine(EventWindowConfig(estimation_start=-90, estimation_end=-11, event_start=-1, event_end=3))
    res = engine.run_event_study(stock_series, mkt, events, event_label="earnings_surprise")
    tr = res["test_result"]
    assert tr["sample_size"] == 10
    assert tr["effect_size"] > 0.03
    assert tr["reject_null"] is True


def test_experiment_tracker_persistence_and_negative_reporting(tmp_path):
    store = MetadataStore(db_path=tmp_path / "exp.db")
    tracker = ExperimentTracker(metadata_store=store)

    e1 = tracker.record_experiment(
        experiment_name="Baseline_Momentum_Test",
        research_hypothesis="Does 20-day momentum beat buy-and-hold net of costs?",
        dataset_version="NIFTY50_2025_v1",
        feature_version="feat_v1",
        model_version="baseline_v1",
        training_period="2024-01-01..2025-01-01",
        validation_period="2025-01-02..2025-06-30",
        test_period="2025-07-01..2025-12-31",
        metrics={"sharpe_ratio": -0.25, "net_return_pct": -3.4},
        results_summary="Negative result: transaction costs overwhelmed gross alpha.",
        limitations=["Daily bars ignore intraday bid-ask spread impact."],
    )
    comp = tracker.compare_experiments([e1.experiment_id], metric_keys=["sharpe_ratio", "net_return_pct"])
    assert len(comp) == 1
    assert comp[0]["sharpe_ratio"] == -0.25
    assert comp[0]["net_return_pct"] == -3.4
