"""Phase 4 Tests: Event Intelligence, Causal Features, Chronological Regimes, ML Models & Drift."""

from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import pytest

from indian_equity_agent.core.research_models import EventCategory, VerificationStatus
from indian_equity_agent.features import QuantFeatureEngine
from indian_equity_agent.intelligence import EventIntelligenceEngine
from indian_equity_agent.models import (
    GradientBoostedClassifier,
    LogisticRegressionModel,
    MajorityClassBaseline,
    QuantModelRegistry,
    RandomForestStumpsClassifier,
    RidgeLinearModel,
)
from indian_equity_agent.models.evaluation import ModelEvaluator
from indian_equity_agent.regimes import MarketRegimeEngine
from indian_equity_agent.storage import MetadataStore


def test_event_intelligence_entity_resolution_and_dedup():
    eng = EventIntelligenceEngine()
    # Must distinguish TCS vs TATASTEEL vs TATAPOWER
    e1 = eng.process_raw_item(
        title="TCS beats Q3 quarterly EPS estimates with record net profit",
        source="nse_exchange",
        publication_timestamp=datetime(2026, 10, 10, 16, 0),
        event_timestamp=datetime(2026, 10, 10, 15, 35),
        verification_status=VerificationStatus.EXCHANGE_CORROBORATED,
    )
    assert e1.company_id == "TCS"
    assert e1.symbol == "TCS.NS"
    assert e1.event_category == EventCategory.EARNINGS_SURPRISE
    assert e1.sentiment_score > 0
    assert e1.publication_timestamp > e1.event_timestamp

    # Duplicate article with lower source reliability should deduplicate cleanly
    e2 = eng.process_raw_item(
        title="TCS beats Q3 quarterly EPS estimates with record net profit!",
        source="google_rss",
        publication_timestamp=datetime(2026, 10, 10, 17, 0),
        event_timestamp=datetime(2026, 10, 10, 15, 35),
    )
    assert e1.dedup_hash == e2.dedup_hash
    deduped = eng.deduplicate_events([e2, e1])
    assert len(deduped) == 1
    assert deduped[0].source == "nse_exchange"


def test_causal_features_and_point_in_time_events():
    dates = pd.date_range("2026-01-01", periods=80, freq="B", tz="Asia/Kolkata")
    rng = np.random.default_rng(42)
    close = 1000.0 * np.exp(np.cumsum(rng.normal(0.001, 0.015, 80)))
    df = pd.DataFrame({
        "open": close * 0.998,
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "volume": rng.integers(50000, 200000, 80),
    }, index=dates)

    # Inject event published at bar 60
    eng = EventIntelligenceEngine()
    ev = eng.process_raw_item(
        title="Reliance Industries announces major expansion capex growth",
        source="reuters",
        publication_timestamp=dates[60].to_pydatetime(),
        event_timestamp=dates[59].to_pydatetime(),
    )

    fe = QuantFeatureEngine(periods_per_year=252)
    fmat = fe.build_feature_matrix(df, benchmark_close=pd.Series(close * 0.9, index=dates), events=[ev])

    # Before publication timestamp (index < 60), event count must be strictly 0!
    assert (fmat["event_count_5d"].iloc[:60] == 0.0).all()
    assert fmat["event_count_5d"].iloc[60] == 1.0
    assert "parkinson_vol_20" in fmat.columns
    assert "amihud_illiq_20" in fmat.columns


def test_chronological_regimes_gmm_hmm_no_future_leak():
    dates = pd.date_range("2026-01-01", periods=100, freq="B", tz="Asia/Kolkata")
    rng = np.random.default_rng(11)
    rets = np.concatenate([rng.normal(0.001, 0.005, 60), rng.normal(-0.002, 0.03, 40)])
    close = 100.0 * np.exp(np.cumsum(rets))
    df1 = pd.DataFrame({"close": close, "volume": np.full(100, 10000)}, index=dates)

    df2 = df1.copy()
    df2.iloc[65:, df2.columns.get_loc("close")] *= 0.5  # Extreme future crash

    reg = MarketRegimeEngine(random_seed=42)
    obs1 = reg.classify_series_chronological(df1, symbol="^NSEI")
    obs2 = reg.classify_series_chronological(df2, symbol="^NSEI")
    # Observations up to bar 64 must be bit-for-bit identical!
    for i in range(65):
        assert obs1[i].regime_label == obs2[i].regime_label
        assert obs1[i].probabilities == obs2[i].probabilities

    hmm = reg.fit_gaussian_hmm_forward(rets, n_states=2)
    assert hmm["n_states"] == 2
    filtered = reg.filter_hmm_causal(hmm, rets)
    assert filtered.shape == (100, 2)
    assert filtered[-1, 1] > filtered[30, 1]  # Higher probability of high-vol state at end


def test_models_calibration_drift_and_registry(tmp_path):
    rng = np.random.default_rng(99)
    n = 240
    X = pd.DataFrame({
        "f_signal": rng.normal(0, 1, n),
        "f_noise": rng.normal(0, 1, n),
    })
    probs_true = 1.0 / (1.0 + np.exp(-1.5 * X["f_signal"]))
    y = pd.Series((rng.uniform(0, 1, n) < probs_true).astype(int))

    # Strict chronological split (never random!)
    split = 140
    X_tr, y_tr = X.iloc[:split], y.iloc[:split]
    X_va, y_va = X.iloc[split:], y.iloc[split:]

    store = MetadataStore(db_path=tmp_path / "models.db")
    reg = QuantModelRegistry(metadata_store=store)

    meta, cal = reg.train_and_evaluate_chronological(
        model=LogisticRegressionModel(seed=42),
        baseline_model=MajorityClassBaseline(seed=42),
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        dataset_version="ds_synth_v1",
        feature_version="feat_v1",
        training_period="0..139",
        validation_period="140..239",
    )
    assert meta.metrics["roc_auc"] > 0.70
    assert meta.metrics["auc_lift_over_baseline"] > 0.15
    assert meta.feature_importance["f_signal"] >= meta.feature_importance["f_noise"]

    gb = GradientBoostedClassifier(n_estimators=20, seed=42).fit(X_tr, y_tr)
    rf = RandomForestStumpsClassifier(n_estimators=20, seed=42).fit(X_tr, y_tr)
    assert ModelEvaluator.classification_metrics(y_va, gb.predict_raw(X_va))["roc_auc"] > 0.65
    assert ModelEvaluator.classification_metrics(y_va, rf.predict_raw(X_va))["roc_auc"] > 0.65

    # Drift detection check
    psi_same = ModelEvaluator.population_stability_index(X["f_signal"].iloc[:120], X["f_signal"].iloc[120:])
    psi_shifted = ModelEvaluator.population_stability_index(X["f_signal"].iloc[:120], X["f_signal"].iloc[120:] + 3.0)
    assert psi_shifted > psi_same
    assert psi_shifted > 0.25
