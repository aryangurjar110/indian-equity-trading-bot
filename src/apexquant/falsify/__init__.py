"""APEXQUANT FALSIFY — Autonomous Scientific Research & Hypothesis Falsification Package."""

from .bias_detector import LeakageAndBiasDetector
from .contracts import (
    BiasAuditFinding,
    ConditionClause,
    CostTierOutcome,
    FalsificationAttemptReport,
    FalsificationVerdict,
    FalsifyBatchReport,
    GeneratedHypothesis,
    PlaceboTestResult,
    ReproducibilityManifest,
    TransactionCostCheck,
    WalkForwardFoldResult,
)
from .engine import ApexQuantFalsifyEngine
from .generator import HypothesisGenerator
from .reporter import render_batch_markdown_report

__all__ = [
    "ApexQuantFalsifyEngine",
    "BiasAuditFinding",
    "ConditionClause",
    "CostTierOutcome",
    "FalsificationAttemptReport",
    "FalsificationVerdict",
    "FalsifyBatchReport",
    "GeneratedHypothesis",
    "HypothesisGenerator",
    "LeakageAndBiasDetector",
    "PlaceboTestResult",
    "ReproducibilityManifest",
    "TransactionCostCheck",
    "WalkForwardFoldResult",
    "render_batch_markdown_report",
]
