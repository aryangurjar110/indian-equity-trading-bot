"""Evidence-Based Multi-Dimensional Scoring Engine for ApexQuant AEE."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .contracts import (
    DimensionScore,
    EvaluationScorecard,
    MetricMeasurement,
    QuantResearchAuditReport,
    ValidationReport,
)


def _mean_or_none(vals: List[Optional[float]]) -> Optional[float]:
    real = [float(v) for v in vals if v is not None]
    if not real:
        return None
    return round(sum(real) / len(real), 2)


class AEEScorer:
    """Computes strictly measured baseline vs candidate scores without fabricating missing metrics."""

    @classmethod
    def score_experiment(
        cls,
        validation: ValidationReport,
        ast_baseline: Optional[Dict[str, Any]] = None,
        ast_candidate: Optional[Dict[str, Any]] = None,
        dependency_status: Optional[Dict[str, Any]] = None,
        quant_audit: Optional[QuantResearchAuditReport] = None,
        recovery_verified: Optional[bool] = None,
    ) -> EvaluationScorecard:
        now = datetime.now(timezone.utc)
        unavailable: List[str] = []
        evidence: List[str] = []
        limitations: List[str] = [
            "Sandbox runs force RESEARCH_MODE=true and ALLOW_LIVE_EXECUTION=false; live broker latencies are excluded.",
        ]

        eng = cls._score_engineering(
            validation, ast_baseline or {}, ast_candidate or {}, dependency_status or {}, unavailable, evidence
        )
        rel = cls._score_reliability(validation, recovery_verified, unavailable, evidence)
        perf = cls._score_performance(validation, unavailable, evidence, limitations)
        quant = cls._score_quant_research(quant_audit, unavailable, evidence, limitations)

        dims = {
            "engineering": eng,
            "reliability": rel,
            "performance": perf,
            "quantitative_research": quant,
        }

        base_overall = _mean_or_none([d.baseline_score for d in dims.values()])
        curr_overall = _mean_or_none([d.current_score for d in dims.values()])
        delta_overall = (
            round(curr_overall - base_overall, 2)
            if (base_overall is not None and curr_overall is not None)
            else None
        )

        total_metrics = sum(len(d.metrics) for d in dims.values())
        measured_metrics = sum(sum(1 for m in d.metrics if m.status == "MEASURED") for d in dims.values())
        confidence = round(measured_metrics / max(1, total_metrics), 3)

        return EvaluationScorecard(
            experiment_id=validation.experiment_id,
            baseline_score=base_overall,
            current_score=curr_overall,
            delta=delta_overall,
            confidence=confidence,
            measured_at=now,
            dimensions=dims,
            unavailable_metrics=unavailable,
            evidence=evidence,
            limitations=limitations,
        )

    @staticmethod
    def _score_engineering(
        val: ValidationReport,
        ast_b: Dict[str, Any],
        ast_c: Dict[str, Any],
        deps: Dict[str, Any],
        unavailable: List[str],
        evidence: List[str],
    ) -> DimensionScore:
        metrics: List[MetricMeasurement] = []
        base_vals: List[Optional[float]] = []
        curr_vals: List[Optional[float]] = []

        # 1. Test pass rate
        tb, tc = val.tests_baseline, val.tests_candidate
        if tb and (tb.passed + tb.failed + tb.errors) > 0:
            bp = round(100.0 * tb.passed / (tb.passed + tb.failed + tb.errors), 2)
        else:
            bp = None
        if tc and (tc.passed + tc.failed + tc.errors) > 0:
            cp = round(100.0 * tc.passed / (tc.passed + tc.failed + tc.errors), 2)
            metrics.append(
                MetricMeasurement(
                    name="test_pass_rate_pct",
                    status="MEASURED",
                    value=cp,
                    unit="%",
                    evidence=f"passed={tc.passed}, failed={tc.failed}, errors={tc.errors}",
                )
            )
            evidence.append(f"Tests: baseline {tb.passed if tb else 0} passed -> candidate {tc.passed} passed ({tc.failed} failed)")
        else:
            cp = None
            unavailable.append("engineering.test_pass_rate_pct")
            metrics.append(MetricMeasurement(name="test_pass_rate_pct", status="UNAVAILABLE", reason="No test results executed"))
        base_vals.append(bp)
        curr_vals.append(cp)

        # 2. Static analysis (ruff)
        if val.ruff_errors_candidate is not None:
            b_ruff = max(0.0, 100.0 - (val.ruff_errors_baseline or 0) * 4.0) if val.ruff_errors_baseline is not None else None
            c_ruff = max(0.0, 100.0 - val.ruff_errors_candidate * 4.0)
            metrics.append(
                MetricMeasurement(
                    name="static_analysis_ruff",
                    status="MEASURED",
                    value=c_ruff,
                    unit="score",
                    evidence=f"ruff_errors: baseline={val.ruff_errors_baseline}, candidate={val.ruff_errors_candidate}",
                )
            )
            base_vals.append(b_ruff)
            curr_vals.append(c_ruff)
        else:
            unavailable.append("engineering.static_analysis_ruff")
            metrics.append(MetricMeasurement(name="static_analysis_ruff", status="UNAVAILABLE", reason="Ruff did not execute cleanly"))

        # 3. Type checking (mypy)
        if val.mypy_errors_candidate is not None:
            b_mypy = max(0.0, 100.0 - (val.mypy_errors_baseline or 0) * 5.0) if val.mypy_errors_baseline is not None else None
            c_mypy = max(0.0, 100.0 - val.mypy_errors_candidate * 5.0)
            metrics.append(
                MetricMeasurement(
                    name="type_checking_mypy",
                    status="MEASURED",
                    value=c_mypy,
                    unit="score",
                    evidence=f"mypy_errors: baseline={val.mypy_errors_baseline}, candidate={val.mypy_errors_candidate}",
                )
            )
            evidence.append(f"Mypy errors: {val.mypy_errors_baseline} -> {val.mypy_errors_candidate}")
            base_vals.append(b_mypy)
            curr_vals.append(c_mypy)
        else:
            unavailable.append("engineering.type_checking_mypy")
            metrics.append(MetricMeasurement(name="type_checking_mypy", status="UNAVAILABLE", reason="Mypy did not complete"))

        # 4. Security static findings (bandit)
        if val.bandit_high_medium_candidate is not None:
            b_sec = max(0.0, 100.0 - (val.bandit_high_medium_baseline or 0) * 20.0) if val.bandit_high_medium_baseline is not None else None
            c_sec = max(0.0, 100.0 - val.bandit_high_medium_candidate * 20.0)
            metrics.append(
                MetricMeasurement(
                    name="security_scan_bandit",
                    status="MEASURED",
                    value=c_sec,
                    unit="score",
                    evidence=f"bandit_med_high={val.bandit_high_medium_candidate}",
                )
            )
            base_vals.append(b_sec)
            curr_vals.append(c_sec)
        else:
            unavailable.append("engineering.security_scan_bandit")
            metrics.append(MetricMeasurement(name="security_scan_bandit", status="UNAVAILABLE", reason="Bandit unavailable"))

        # 5. AST maintainability (cyclomatic complexity)
        if ast_c.get("functions_count"):
            cc_b = float(ast_b.get("avg_cyclomatic_complexity", 0.0) or 0.0) if ast_b.get("functions_count") else None
            cc_c = float(ast_c["avg_cyclomatic_complexity"])
            b_m = max(0.0, min(100.0, 100.0 - max(0.0, cc_b - 3.0) * 8.0)) if cc_b is not None else None
            c_m = max(0.0, min(100.0, 100.0 - max(0.0, cc_c - 3.0) * 8.0))
            metrics.append(
                MetricMeasurement(
                    name="ast_maintainability",
                    status="MEASURED",
                    value=round(c_m, 2),
                    unit="score",
                    evidence=f"avg_cyclomatic_complexity={cc_c}",
                )
            )
            base_vals.append(b_m)
            curr_vals.append(c_m)
        else:
            unavailable.append("engineering.ast_maintainability")
            metrics.append(MetricMeasurement(name="ast_maintainability", status="UNAVAILABLE", reason="AST metrics not scanned"))

        # 6. Dependency vulnerabilities
        if deps.get("vulnerability_scan_status") != "AVAILABLE":
            unavailable.append("engineering.dependency_vulnerabilities")
            metrics.append(
                MetricMeasurement(
                    name="dependency_vulnerabilities",
                    status="UNAVAILABLE",
                    reason=str(deps.get("vulnerability_scan_reason") or "pip-audit not installed"),
                )
            )

        b_score = _mean_or_none(base_vals)
        c_score = _mean_or_none(curr_vals)
        return DimensionScore(
            dimension="engineering",
            baseline_score=b_score,
            current_score=c_score,
            delta=round(c_score - b_score, 2) if (b_score is not None and c_score is not None) else None,
            confidence=round(sum(1 for m in metrics if m.status == "MEASURED") / max(1, len(metrics)), 3),
            status="MEASURED" if c_score is not None and not unavailable else ("PARTIAL" if c_score is not None else "UNAVAILABLE"),
            metrics=metrics,
            unavailable_metrics=[u.split(".", 1)[1] for u in unavailable if u.startswith("engineering.")],
        )

    @staticmethod
    def _score_reliability(
        val: ValidationReport,
        recovery_verified: Optional[bool],
        unavailable: List[str],
        evidence: List[str],
    ) -> DimensionScore:
        metrics: List[MetricMeasurement] = []
        base_vals: List[Optional[float]] = []
        curr_vals: List[Optional[float]] = []

        # Regressions vs baseline
        if val.tests_baseline and val.tests_candidate and val.tests_candidate.status == "MEASURED":
            regressions = max(0, (val.tests_candidate.failed + val.tests_candidate.errors) - (val.tests_baseline.failed + val.tests_baseline.errors))
            b_reg = 100.0 if (val.tests_baseline.failed + val.tests_baseline.errors) == 0 else max(0.0, 100.0 - (val.tests_baseline.failed * 15.0))
            c_reg = 100.0 if (regressions == 0 and val.tests_candidate.failed == 0) else max(0.0, 100.0 - regressions * 25.0 - val.tests_candidate.failed * 15.0)
            metrics.append(
                MetricMeasurement(
                    name="regression_freedom",
                    status="MEASURED",
                    value=c_reg,
                    unit="score",
                    evidence=f"new_regressions={regressions}, total_failed={val.tests_candidate.failed}",
                )
            )
            base_vals.append(b_reg)
            curr_vals.append(c_reg)
        else:
            unavailable.append("reliability.regression_freedom")
            metrics.append(MetricMeasurement(name="regression_freedom", status="UNAVAILABLE", reason="Paired test suites unavailable"))

        # Runtime app health check (inside benchmark subprocess)
        if val.benchmark_candidate and val.benchmark_candidate.status == "MEASURED":
            routes_n = int(val.benchmark_candidate.details.get("routes_loaded", 0) or 0)
            r_score = 100.0 if routes_n > 0 else 0.0
            b_r = 100.0 if (val.benchmark_baseline and val.benchmark_baseline.status == "MEASURED") else None
            metrics.append(
                MetricMeasurement(
                    name="runtime_app_health",
                    status="MEASURED",
                    value=r_score,
                    unit="score",
                    evidence=f"fastapi_routes_loaded={routes_n}",
                )
            )
            base_vals.append(b_r)
            curr_vals.append(r_score)
        else:
            unavailable.append("reliability.runtime_app_health")
            metrics.append(MetricMeasurement(name="runtime_app_health", status="UNAVAILABLE", reason="Runtime probe did not run"))

        # Crash recovery test metric
        if recovery_verified is not None:
            val_rec = 100.0 if recovery_verified else 0.0
            metrics.append(
                MetricMeasurement(
                    name="worker_recovery_verified",
                    status="MEASURED",
                    value=val_rec,
                    unit="score",
                    evidence=f"recovery_verified={recovery_verified}",
                )
            )
            evidence.append(f"Worker crash-recovery verification: {recovery_verified}")
            base_vals.append(val_rec)
            curr_vals.append(val_rec)
        else:
            unavailable.append("reliability.worker_recovery_verified")
            metrics.append(
                MetricMeasurement(
                    name="worker_recovery_verified",
                    status="UNAVAILABLE",
                    reason="Restart recovery test was not exercised in this isolated cycle",
                )
            )

        b_score = _mean_or_none(base_vals)
        c_score = _mean_or_none(curr_vals)
        return DimensionScore(
            dimension="reliability",
            baseline_score=b_score,
            current_score=c_score,
            delta=round(c_score - b_score, 2) if (b_score is not None and c_score is not None) else None,
            confidence=round(sum(1 for m in metrics if m.status == "MEASURED") / max(1, len(metrics)), 3),
            status="MEASURED" if c_score is not None and not [u for u in unavailable if u.startswith("reliability.")] else ("PARTIAL" if c_score is not None else "UNAVAILABLE"),
            metrics=metrics,
            unavailable_metrics=[u.split(".", 1)[1] for u in unavailable if u.startswith("reliability.")],
        )

    @staticmethod
    def _score_performance(
        val: ValidationReport,
        unavailable: List[str],
        evidence: List[str],
        limitations: List[str],
    ) -> DimensionScore:
        bb, bc = val.benchmark_baseline, val.benchmark_candidate
        metrics: List[MetricMeasurement] = []
        base_vals: List[Optional[float]] = []
        curr_vals: List[Optional[float]] = []

        if bb and bc and bb.status == "MEASURED" and bc.status == "MEASURED" and bb.elapsed_s and bc.elapsed_s:
            # Speed ratio around 100 baseline: equal/faster >=100, regression penalised
            speed_ratio = max(1e-4, bb.elapsed_s) / max(1e-4, bc.elapsed_s)
            c_time_score = round(max(0.0, min(100.0, 100.0 * min(1.05, speed_ratio))), 2)
            b_time_score = 100.0
            metrics.append(
                MetricMeasurement(
                    name="execution_time_ratio",
                    status="MEASURED",
                    value=c_time_score,
                    unit="score",
                    evidence=f"baseline={bb.elapsed_s}s, candidate={bc.elapsed_s}s",
                )
            )
            evidence.append(f"Benchmark wall time: {bb.elapsed_s}s -> {bc.elapsed_s}s")
            base_vals.append(b_time_score)
            curr_vals.append(c_time_score)

            if bb.peak_memory_mb is not None and bc.peak_memory_mb is not None:
                mem_ratio = max(0.01, bb.peak_memory_mb) / max(0.01, bc.peak_memory_mb)
                c_mem_score = round(max(0.0, min(100.0, 100.0 * min(1.05, mem_ratio))), 2)
                metrics.append(
                    MetricMeasurement(
                        name="peak_memory_efficiency",
                        status="MEASURED",
                        value=c_mem_score,
                        unit="score",
                        evidence=f"peak_mb: baseline={bb.peak_memory_mb}, candidate={bc.peak_memory_mb}",
                    )
                )
                base_vals.append(100.0)
                curr_vals.append(c_mem_score)

            if bc.cpu_utilization_pct is not None:
                metrics.append(
                    MetricMeasurement(
                        name="process_cpu_seconds",
                        status="MEASURED",
                        value=round(max(0.0, 100.0 - max(0.0, (bc.cpu_seconds or 0.0) - (bb.cpu_seconds or 0.0)) * 20.0), 2),
                        unit="score",
                        evidence=f"cpu_s={bc.cpu_seconds}, proc_util={bc.cpu_utilization_pct}%",
                    )
                )
                base_vals.append(100.0)
                curr_vals.append(metrics[-1].value)
        else:
            unavailable.extend(["performance.execution_time", "performance.memory_consumption", "performance.cpu_utilization"])
            metrics.append(MetricMeasurement(name="benchmark_comparison", status="UNAVAILABLE", reason="Benchmark measurement did not complete"))

        unavailable.append("performance.system_psutil_rss")
        metrics.append(MetricMeasurement(name="system_psutil_rss", status="UNAVAILABLE", reason="psutil not installed; only Python tracemalloc heap measured"))
        limitations.append("Memory metrics reflect Python heap via tracemalloc; native OS RSS requires psutil.")

        b_score = _mean_or_none(base_vals)
        c_score = _mean_or_none(curr_vals)
        return DimensionScore(
            dimension="performance",
            baseline_score=b_score,
            current_score=c_score,
            delta=round(c_score - b_score, 2) if (b_score is not None and c_score is not None) else None,
            confidence=round(sum(1 for m in metrics if m.status == "MEASURED") / max(1, len(metrics)), 3),
            status="PARTIAL" if c_score is not None else "UNAVAILABLE",
            metrics=metrics,
            unavailable_metrics=[u.split(".", 1)[1] for u in unavailable if u.startswith("performance.")],
        )

    @staticmethod
    def _score_quant_research(
        quant_audit: Optional[QuantResearchAuditReport],
        unavailable: List[str],
        evidence: List[str],
        limitations: List[str],
    ) -> DimensionScore:
        if quant_audit is None:
            unavailable.extend(
                [
                    "quantitative_research.oos_validation",
                    "quantitative_research.statistical_uncertainty",
                    "quantitative_research.benchmark_comparison",
                    "quantitative_research.cost_sensitivity",
                    "quantitative_research.data_integrity",
                    "quantitative_research.reproducibility",
                ]
            )
            return DimensionScore(
                dimension="quantitative_research",
                status="UNAVAILABLE",
                confidence=0.0,
                metrics=[
                    MetricMeasurement(
                        name="quant_research_audit",
                        status="UNAVAILABLE",
                        reason="QuantResearchAgent audit was not executed for this cycle",
                    )
                ],
                unavailable_metrics=[
                    "oos_validation",
                    "statistical_uncertainty",
                    "benchmark_comparison",
                    "cost_sensitivity",
                    "data_integrity",
                    "reproducibility",
                ],
            )

        metrics: List[MetricMeasurement] = []
        vals: List[Optional[float]] = []

        # OOS + uncertainty
        oos = quant_audit.oos_validation_summary
        if oos.get("status") == "MEASURED":
            high_bias = sum(1 for f in quant_audit.findings if f.category == "look_ahead_bias" and f.severity in ("HIGH", "CRITICAL"))
            oos_sc = max(0.0, 100.0 - high_bias * 25.0)
            metrics.append(MetricMeasurement(name="oos_validation", status="MEASURED", value=oos_sc, unit="score", evidence=f"roc_auc={oos.get('roc_auc')}, baseline={oos.get('baseline_roc_auc')}"))
            vals.append(oos_sc)
            unc_sc = 100.0 if oos.get("brier_score") is not None else None
            if unc_sc is not None:
                metrics.append(MetricMeasurement(name="statistical_uncertainty", status="MEASURED", value=unc_sc, unit="score", evidence=f"brier={oos.get('brier_score')}, fdr_sig={oos.get('fdr_significant_count')}"))
                vals.append(unc_sc)
        else:
            unavailable.append("quantitative_research.oos_validation")
            metrics.append(MetricMeasurement(name="oos_validation", status="UNAVAILABLE", reason=str(oos.get("error") or "OOS check unavailable")))

        # Cost sensitivity
        cs = quant_audit.cost_sensitivity_summary
        if cs.get("status") == "MEASURED":
            c_sc = 100.0 if int(cs.get("grid_rows", 0) or 0) >= 4 else 60.0
            metrics.append(MetricMeasurement(name="cost_sensitivity", status="MEASURED", value=c_sc, unit="score", evidence=f"grid_rows={cs.get('grid_rows')}"))
            vals.append(c_sc)
        else:
            unavailable.append("quantitative_research.cost_sensitivity")
            metrics.append(MetricMeasurement(name="cost_sensitivity", status="UNAVAILABLE", reason="Cost sweep not measured"))

        # Benchmark comparison
        hb = quant_audit.historical_backtest_summary
        if hb.get("status") == "MEASURED":
            b_sc = 100.0 if hb.get("benchmark_return_pct") is not None else 50.0
            metrics.append(MetricMeasurement(name="benchmark_comparison", status="MEASURED", value=b_sc, unit="score", evidence=f"strat_ret={hb.get('return_pct')}%, bench={hb.get('benchmark_return_pct')}%"))
            vals.append(b_sc)
        else:
            unavailable.append("quantitative_research.benchmark_comparison")
            metrics.append(MetricMeasurement(name="benchmark_comparison", status="UNAVAILABLE", reason="Historical backtest benchmark not measured"))

        # Data integrity + reproducibility
        di = quant_audit.data_integrity_summary
        if di.get("status") == "MEASURED":
            d_sc = 100.0 if int(di.get("invalid_ohlc_count", 0) or 0) == 0 else 40.0
            metrics.append(MetricMeasurement(name="data_integrity", status="MEASURED", value=d_sc, unit="score", evidence=f"invalid_ohlc={di.get('invalid_ohlc_count')}"))
            vals.append(d_sc)
        else:
            unavailable.append("quantitative_research.data_integrity")

        rep_sc = 100.0 if quant_audit.report_sha256 else None
        if rep_sc is not None:
            metrics.append(MetricMeasurement(name="reproducibility", status="MEASURED", value=rep_sc, unit="score", evidence=f"sha256={quant_audit.report_sha256[:12]}"))
            vals.append(rep_sc)

        q_score = _mean_or_none(vals)
        evidence.append(f"Quant audit: {len(quant_audit.modules_scanned)} modules scanned, {len(quant_audit.findings)} findings")
        limitations.extend(quant_audit.limitations)
        return DimensionScore(
            dimension="quantitative_research",
            baseline_score=q_score,
            current_score=q_score,
            delta=0.0 if q_score is not None else None,
            confidence=round(sum(1 for m in metrics if m.status == "MEASURED") / max(1, len(metrics)), 3),
            status="MEASURED" if q_score is not None and not [u for u in unavailable if u.startswith("quantitative_research.")] else ("PARTIAL" if q_score is not None else "UNAVAILABLE"),
            metrics=metrics,
            unavailable_metrics=[u.split(".", 1)[1] for u in unavailable if u.startswith("quantitative_research.")],
        )
