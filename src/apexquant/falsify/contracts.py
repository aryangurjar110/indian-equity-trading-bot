"""Pydantic v2 contracts and epistemic verdicts for APEXQUANT FALSIFY."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from ..core.schemas import EpistemicStatus, HypothesisSpec


class FalsificationVerdict(str, Enum):
    """Scientifically disciplined outcomes for adversarial hypothesis evaluation."""

    FALSIFIED = "FALSIFIED"
    INCONCLUSIVE = "INCONCLUSIVE"
    SURVIVED_PROVISIONAL = "SURVIVED_PROVISIONAL"
    REJECTED_INVALID_DATA = "REJECTED_INVALID_DATA"


class ConditionClause(BaseModel):
    """Single deterministic signal condition over causal market features."""

    feature: str
    operator: Literal[">", ">=", "<", "<=", "gt_expanding_median", "gt_expanding_p75", "lt_expanding_p25"]
    threshold: float = 0.0
    description: str = ""


class GeneratedHypothesis(BaseModel):
    """Concrete, testable quantitative hypothesis generated autonomously or supplied by a researcher."""

    hypothesis_id: str
    title: str
    category: Literal[
        "momentum",
        "mean_reversion",
        "volatility_clustering",
        "liquidity_illiquidity",
        "relative_strength_beta",
        "volume_breakout",
        "custom",
    ]
    spec: HypothesisSpec
    feature_names: List[str]
    signal_conditions: List[ConditionClause]
    horizon_bars: int = Field(default=5, ge=1, le=60)
    direction: Literal["LONG", "SHORT"] = "LONG"
    model_family: Literal["logistic_regression", "random_forest", "gradient_boosting"] = "logistic_regression"
    holding_threshold_prob: float = Field(default=0.50, ge=0.35, le=0.90)
    requires_benchmark: bool = False
    is_custom: bool = False


class BiasAuditFinding(BaseModel):
    """Individual leakage, bias, survivorship, or statistical-power check outcome."""

    check_name: str
    severity: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"]
    detected: bool
    detail: str
    evidence: Dict[str, Any] = Field(default_factory=dict)


class WalkForwardFoldResult(BaseModel):
    """Metrics for a single purged chronological walk-forward out-of-sample split."""

    fold_index: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    purge_gap_bars: int
    n_train: int
    n_test: int
    candidate_roc_auc: float
    baseline_roc_auc: float
    candidate_log_loss: float
    baseline_log_loss: float
    candidate_brier: float
    baseline_brier: float
    signal_trades: int
    mean_gross_return_pct: float
    mean_net_return_after_cost_pct: float
    buy_hold_return_pct: float
    beat_baseline_log_loss: bool
    beat_zero_after_costs: bool


class CostTierOutcome(BaseModel):
    """Net signal-trading performance under explicit Indian statutory & slippage friction."""

    label: str
    slippage_bps_one_way: float
    cost_multiplier: float
    n_trades: int
    gross_mean_trade_return_pct: float
    estimated_roundtrip_cost_pct: float
    net_mean_trade_return_pct: float
    net_cumulative_return_pct: float
    benchmark_buy_hold_pct: float
    net_sharpe_approx: float
    positive_net_expectancy: bool


class TransactionCostCheck(BaseModel):
    """Cross-friction audit proving whether gross statistical edge survives NSE charges."""

    passed_baseline_friction: bool
    passed_stress_friction: bool
    break_even_cost_erosion_pct: float
    tiers: List[CostTierOutcome] = Field(default_factory=list)
    verdict_note: str = ""


class PlaceboTestResult(BaseModel):
    """Seeded target-permutation null test defeating spurious pattern discovery."""

    permutations: int
    seed: int
    observed_roc_auc: float
    observed_signal_spread_pct: float
    null_auc_mean: float
    null_auc_p95: float
    null_spread_mean_pct: float
    null_spread_p95_pct: float
    empirical_auc_p_value: float
    empirical_spread_p_value: float
    rejected_null_at_alpha: bool


class ReproducibilityManifest(BaseModel):
    """Exact software, data, seed, and git state required to reproduce the falsification attempt."""

    git_commit_hash: str
    random_seed: int
    feature_version: str
    feature_catalog_hash: str
    python_version: str
    code_modules_audited: List[str] = Field(default_factory=list)


class FalsificationAttemptReport(BaseModel):
    """Full scientific report attempting to refute one quantitative hypothesis."""

    report_id: str
    hypothesis: GeneratedHypothesis
    data_source_type: EpistemicStatus
    dataset_version: str
    dataset_checksum_sha256: str
    universe_symbols: List[str]
    date_range: str
    total_aligned_rows: int
    verdict: FalsificationVerdict
    rule_signal_verdict: str = ""
    ml_classifier_verdict: str = ""
    falsification_reasons: List[str] = Field(default_factory=list)
    supporting_signals: List[str] = Field(default_factory=list)
    bias_findings: List[BiasAuditFinding] = Field(default_factory=list)
    critical_leakage_detected: bool = False
    statistical_summary: Dict[str, Any] = Field(default_factory=dict)
    baseline_comparison: Dict[str, Any] = Field(default_factory=dict)
    walk_forward_folds: List[WalkForwardFoldResult] = Field(default_factory=list)
    cost_sensitivity: Optional[TransactionCostCheck] = None
    placebo_test: Optional[PlaceboTestResult] = None
    reproducibility: Optional[ReproducibilityManifest] = None
    limitations: List[str] = Field(default_factory=list)
    honest_conclusion: str
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class FalsifyBatchReport(BaseModel):
    """Multi-hypothesis autonomous scientific falsification dossier."""

    batch_id: str
    data_source_type: EpistemicStatus
    universe_symbols: List[str]
    date_range: str
    seed: int
    total_generated: int
    falsified_count: int
    inconclusive_count: int
    survived_provisional_count: int
    rejected_invalid_data_count: int
    critical_bias_count: int
    multiple_testing_summary: Dict[str, Any] = Field(default_factory=dict)
    reports: List[FalsificationAttemptReport] = Field(default_factory=list)
    honest_executive_summary: str
    epistemic_notice: str = (
        "APEXQUANT FALSIFY prioritizes disproof over confirmation. Passing OOS checks yields PROVISIONAL survival "
        "only — never guaranteed live alpha; synthetic runs validate pipeline behavior and never represent market evidence."
    )
    markdown_report: str = ""
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
