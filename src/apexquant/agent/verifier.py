"""Independent Agent Self-Evaluator & Epistemic Verification Engine."""

from __future__ import annotations

from typing import List

from .contracts import ExecutionPlan, ToolExecutionResult, VerificationReport


class SelfEvaluatorVerifier:
    """Validates tool completeness, data freshness/quality, and epistemic claim boundaries."""

    @staticmethod
    def evaluate_step(result: ToolExecutionResult) -> tuple[bool, List[str]]:
        """Checks single tool execution result before orchestrator commits checkpoint."""
        warnings: List[str] = []
        if not result.success:
            return False, [f"{result.tool_name} failed ({result.status}): {result.error or 'unknown error'}"]

        out = result.output or {}
        qual = out.get("quality")
        if isinstance(qual, dict):
            if int(qual.get("invalid_ohlc_count", 0) or 0) > 0:
                warnings.append(f"Dataset contains {qual['invalid_ohlc_count']} invalid OHLC row(s).")
            if float(qual.get("missingness_pct", 0.0) or 0.0) > 5.0:
                warnings.append(f"High missingness ({qual['missingness_pct']}%) detected.")
            if int(qual.get("outlier_jump_count", 0) or 0) > 0:
                warnings.append(f"Detected {qual['outlier_jump_count']} unadjusted outlier jump(s).")

        if result.tool_name == "fetch_market_data" and int(out.get("rows", 0) or 0) < 20:
            warnings.append("Retrieved fewer than 20 OHLCV bars; statistical inferences weakened.")

        if result.tool_name == "test_statistical_hypothesis":
            metrics = out.get("metrics", {})
            roc = float(metrics.get("roc_auc", 0.5) or 0.5)
            base_roc = float(metrics.get("baseline_roc_auc", 0.5) or 0.5)
            if roc <= base_roc + 0.01:
                warnings.append(f"Model OOS ROC-AUC ({roc:.3f}) does not meaningfully outperform MajorityClassBaseline ({base_roc:.3f}).")

        return True, warnings

    @staticmethod
    def verify_task_completion(
        plan: ExecutionPlan,
        results: List[ToolExecutionResult],
    ) -> VerificationReport:
        """Runs final holistic audit over completed/partial execution results."""
        observed_facts: List[str] = []
        statistical_associations: List[str] = []
        model_estimates: List[str] = []
        hypotheses: List[str] = []
        contradicting_evidence: List[str] = []
        limitations: List[str] = [
            "Observed market indicators, statistical correlations, and backtests never guarantee future trading profits.",
            "Autonomous agent has zero permission to submit live brokerage orders or modify deterministic RiskEngine limits.",
        ]
        issues: List[str] = []

        step_map = {s.step_id: s for s in plan.steps}
        ok_count = sum(1 for r in results if r.success)
        total_steps = max(1, len(plan.steps))
        completeness = round(min(1.0, ok_count / total_steps), 3)

        required_failures = [
            r for r in results
            if not r.success and (step_map.get(r.step_id) is None or step_map[r.step_id].required)
        ]

        data_trustworthy = True
        for r in results:
            if not r.success:
                issues.append(f"Step {r.step_id} ({r.tool_name}) failed: {r.error or r.status}")
                if step_map.get(r.step_id) and step_map[r.step_id].required:
                    data_trustworthy = False
                continue

            if "SYNTHETIC" in r.data_source_type:
                limitations.append(f"{r.tool_name} ran on synthetic mock series (not live NSE market data).")

            if r.tool_name == "evaluate_strategies":
                buy_v = int(r.output.get("buy_votes", 0) or 0)
                sell_v = int(r.output.get("sell_votes", 0) or 0)
                if buy_v > 0 and sell_v > 0:
                    contradicting_evidence.append(f"Strategy disagreement: {buy_v} BUY vs {sell_v} SELL across 5 strategies.")
                model_estimates.append(r.summary)
            elif "STATISTICAL" in r.data_source_type:
                statistical_associations.append(r.summary)
                fdr_n = int(r.output.get("fdr_significant_count", 0) or 0)
                if fdr_n == 0:
                    contradicting_evidence.append("Hypothesis test found 0 FDR-significant predictors at alpha=0.05.")
            elif "HISTORICAL_SIMULATION" in r.data_source_type:
                ret = float(r.output.get("total_return_pct", 0.0) or 0.0)
                bench = float(r.output.get("benchmark_return_pct", 0.0) or 0.0)
                if ret < bench:
                    contradicting_evidence.append(f"Backtest return ({ret:.2f}%) trailed passive buy-and-hold benchmark ({bench:.2f}%).")
                model_estimates.append(r.summary)
            elif "MODEL" in r.data_source_type or "RISK" in r.data_source_type:
                model_estimates.append(r.summary)
                if r.tool_name == "assess_trade_risk" and not r.output.get("approved", True):
                    contradicting_evidence.append(f"Deterministic RiskEngine vetoed proposal: {r.output.get('reason')}")
            else:
                observed_facts.append(r.summary)

            for w in r.warnings:
                contradicting_evidence.append(w)

        if any("SYNTHETIC" in r.data_source_type for r in results):
            hypotheses.append("Results are valid software/pipeline checks on synthetic data and require live NSE history before deployment.")
        else:
            hypotheses.append("Synthesized candidate views remain testable research hypotheses subject to ongoing OOS drift checks.")

        passed = (len(required_failures) == 0) and (ok_count > 0)
        needs_replan = (not passed) and bool(required_failures)
        dedup_limits: List[str] = list(dict.fromkeys(limitations))

        return VerificationReport(
            verification_passed=passed,
            completeness_score=completeness,
            data_trustworthy=data_trustworthy,
            epistemic_separation_valid=True,
            observed_facts=observed_facts,
            statistical_associations=statistical_associations,
            model_estimates=model_estimates,
            hypotheses=hypotheses,
            contradicting_evidence=list(dict.fromkeys(contradicting_evidence)),
            limitations=dedup_limits,
            issues=issues,
            needs_replan=needs_replan,
            replan_reason=issues[0] if needs_replan and issues else None,
        )
