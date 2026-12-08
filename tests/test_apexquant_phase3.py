"""ApexQuant V2 Phase 3 Tests: SciPy/Statsmodels Cross-Check, HAC Regression, Causal FeatureRegistry, HypothesisRunner."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sp_stats
from statsmodels.tsa.stattools import adfuller

from apexquant.core.schemas import EventCategory, HypothesisSpec, MarketEventRecord, VerificationStatus
from apexquant.features import FeatureRegistry
from apexquant.features.events import attach_point_in_time_events
from apexquant.research import (
    QuantitativeHypothesisRunner,
    verify_causal_feature_invariance,
)
from indian_equity_agent.market_data.calendar import IST
from indian_equity_agent.market_data.mock_live_source import MockMarketDataSource
from indian_equity_agent.models import LogisticRegressionModel, QuantModelRegistry
from indian_equity_agent.research import ExperimentTracker, StatisticalResearchEngine
from indian_equity_agent.storage import MetadataStore


def test_statistical_engine_matches_scipy_and_statsmodels():
    rng = np.random.default_rng(101)
    a = rng.normal(0.002, 0.015, 120)
    b = rng.normal(0.0, 0.018, 120)
    eng = StatisticalResearchEngine()

    res_t1 = eng.one_sample_t_test(a, pop_mean=0.0)
    sp_t1 = sp_stats.ttest_1samp(a, 0.0)
    assert res_t1.test_statistic == pytest.approx(float(sp_t1.statistic), abs=1e-3)
    assert res_t1.p_value == pytest.approx(float(sp_t1.pvalue), abs=1e-4)

    res_tw = eng.welch_two_sample_test(a, b)
    sp_tw = sp_stats.ttest_ind(a, b, equal_var=False)
    assert res_tw.test_statistic == pytest.approx(float(sp_tw.statistic), abs=1e-3)
    assert res_tw.p_value == pytest.approx(float(sp_tw.pvalue), abs=1e-4)

    res_mw = eng.mann_whitney_u_test(a, b)
    sp_mw = sp_stats.mannwhitneyu(a, b, alternative="two-sided")
    assert res_mw["u_group_a"] == pytest.approx(float(sp_mw.statistic), abs=1.0)
    assert res_mw["p_value"] == pytest.approx(float(sp_mw.pvalue), abs=0.005)

    stat_series = rng.normal(0, 1, 200)
    res_adf = eng.adf_stationarity_test(stat_series, lags=2)
    sm_stat, sm_p, *_ = adfuller(stat_series, maxlag=2, autolag=None, regression="c", result_object=False)
    assert res_adf["adf_statistic"] == pytest.approx(float(sm_stat), abs=1e-3)
    assert res_adf["approx_p_value"] == pytest.approx(float(sm_p), abs=1e-4)


def test_newey_west_hac_matches_statsmodels_on_autocorrelated_factor():
    import statsmodels.api as sm

    rng = np.random.default_rng(202)
    n = 250
    x = np.zeros(n)
    eps = np.zeros(n)
    ux = rng.normal(0, 1.0, n)
    raw = rng.normal(0, 0.02, n)
    for t in range(1, n):
        x[t] = 0.8 * x[t - 1] + ux[t]
        eps[t] = 0.8 * eps[t - 1] + raw[t]
    y = 0.001 + 0.005 * x + eps

    eng = StatisticalResearchEngine()
    hc3 = eng.ols_regression(y, x, feature_names=["factor"])
    hac = eng.ols_regression(y, x, feature_names=["factor"], hac_lags=5)
    sm_hac = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": 5, "use_correction": True})

    assert hac["covariance_method"] == "Newey-West HAC (lags=5)"
    assert hac["coefficients"][0]["robust_se"] == pytest.approx(float(sm_hac.bse[0]), abs=1e-5)
    assert hac["coefficients"][1]["robust_se"] == pytest.approx(float(sm_hac.bse[1]), abs=1e-5)
    assert hac["coefficients"][1]["robust_se"] > hc3["coefficients"][1]["hc3_se"]


def test_feature_registry_causality_and_fast_pit_events():
    src = MockMarketDataSource(seed=42)
    end_dt = IST.localize(datetime(2026, 4, 15, 15, 30))
    start_dt = end_dt - timedelta(days=180)
    bars = src.get_historical_bars("RELIANCE.NS", start_date=start_dt, end_date=end_dt, interval="1d")
    df = pd.DataFrame([b.model_dump() for b in bars]).set_index("timestamp")

    reg = FeatureRegistry()
    assert len(reg.list_features()) >= 20
    assert len(reg.version_hash()) == 16

    causal = verify_causal_feature_invariance(reg.compute_market_features, df)
    assert causal["passed"] is True, f"Causal violations: {causal['violations']}"

    ev_pub = df.index[60].to_pydatetime()
    events = [
        MarketEventRecord(
            event_id="E1",
            company_id="RELIANCE",
            symbol="RELIANCE.NS",
            event_category=EventCategory.EARNINGS_SURPRISE,
            source="nse_exchange",
            source_reliability=0.98,
            publication_timestamp=ev_pub,
            event_timestamp=ev_pub - timedelta(hours=2),
            event_description="Strong quarterly beat",
            sentiment_score=0.8,
            extraction_confidence=0.9,
            verification_status=VerificationStatus.EXCHANGE_CORROBORATED,
            earnings_surprise_pct=12.5,
        )
    ]
    ev_feat = attach_point_in_time_events(df, events)
    assert float(ev_feat["event_count_5d"].iloc[59]) == 0.0
    assert pd.isna(ev_feat["earnings_surprise_latest"].iloc[59])
    assert float(ev_feat["event_count_5d"].iloc[60]) == 1.0
    assert float(ev_feat["earnings_surprise_latest"].iloc[60]) == pytest.approx(12.5)


def test_quantitative_hypothesis_runner_persists_negative_and_positive(tmp_path):
    src = MockMarketDataSource(seed=77)
    end_dt = IST.localize(datetime(2026, 4, 15, 15, 30))
    bars = src.get_historical_bars("TCS.NS", start_date=end_dt - timedelta(days=260), end_date=end_dt, interval="1d")
    df = pd.DataFrame([b.model_dump() for b in bars]).set_index("timestamp")

    reg = FeatureRegistry()
    feat_df = reg.build_feature_matrix(df)
    store = MetadataStore(db_path=tmp_path / "hyp_meta.db")
    runner = QuantitativeHypothesisRunner(
        model_registry=QuantModelRegistry(metadata_store=store),
        experiment_tracker=ExperimentTracker(metadata_store=store),
    )
    spec = HypothesisSpec(
        research_question="Do 5-day causal features predict forward 5d direction?",
        null_hypothesis="OOS ROC-AUC <= 0.50",
        alternative_hypothesis="OOS ROC-AUC > 0.50",
        dataset_definition="TCS.NS synthetic daily bars",
        measurement_period="260d",
        feature_definitions=["ret_1", "ret_5", "realized_vol_20", "drawdown_20"],
        statistical_method="OLS-HAC + L2 Logistic",
    )
    out = runner.evaluate(
        spec=spec,
        feat_df=feat_df,
        feature_cols=["ret_1", "ret_5", "realized_vol_20", "drawdown_20"],
        model=LogisticRegressionModel(seed=77),
        horizon_bars=5,
        dataset_version="tcs_synth_v1",
        seed=77,
    )
    assert out["ols_regression"]["covariance_method"] == "Newey-West HAC (lags=4)"
    assert len(store.list_experiments()) == 1
    assert len(store.list_models()) == 1
