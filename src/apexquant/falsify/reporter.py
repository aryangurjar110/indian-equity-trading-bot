"""Markdown Scientific Report Renderer for APEXQUANT FALSIFY."""

from __future__ import annotations

from typing import List

from .contracts import FalsifyBatchReport


def render_batch_markdown_report(batch: FalsifyBatchReport) -> str:
    """Renders a transparent, reproducible scientific falsification dossier in GitHub-flavored Markdown."""
    lines: List[str] = [
        f"# APEXQUANT FALSIFY — Autonomous Research & Falsification Report (`{batch.batch_id}`)",
        "",
        f"**Data Source Epistemic Type:** `{batch.data_source_type.value}`  ",
        f"**Universe:** `{', '.join(batch.universe_symbols)}`  ",
        f"**Sample Window:** `{batch.date_range}`  ",
        f"**Random Seed:** `{batch.seed}`  ",
        f"**Generated (UTC):** `{batch.created_at_utc.isoformat()}`",
        "",
        f"> **Epistemic Standard:** {batch.epistemic_notice}",
        "",
        "---",
        "",
        "## 1. Executive Summary",
        "",
        batch.honest_executive_summary,
        "",
        f"- **Hypotheses Generated:** `{batch.total_generated}`",
        f"- **FALSIFIED:** `{batch.falsified_count}`",
        f"- **INCONCLUSIVE:** `{batch.inconclusive_count}`",
        f"- **SURVIVED PROVISIONAL:** `{batch.survived_provisional_count}`",
        f"- **REJECTED (Invalid/Unavailable Data):** `{batch.rejected_invalid_data_count}`",
        f"- **Critical Leakage Alerts:** `{batch.critical_bias_count}`",
        f"- **Multiple-Testing BH FDR Significant (`alpha = 0.05`):** `{batch.multiple_testing_summary.get('fdr_rejected_count', 0)}/{batch.total_generated}`",
        "",
        "---",
        "",
        "## 2. Hypothesis-by-Hypothesis Verdict Matrix",
        "",
        "| ID | Category | Combined | Rule Verdict | ML Verdict | OOS ROC-AUC | Model LL | Base LL | Placebo $p$ | BH FDR $p$ | Net Return (1x+5bps) |",
        "| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for r in batch.reports:
        bc = r.baseline_comparison
        ss = r.statistical_summary
        pl = r.placebo_test
        cs = r.cost_sensitivity
        net_r = cs.tiers[1].net_mean_trade_return_pct if cs and len(cs.tiers) > 1 else 0.0
        pl_p = min(pl.empirical_auc_p_value, pl.empirical_spread_p_value) if pl else 1.0
        lines.append(
            f"| `{r.hypothesis.hypothesis_id}` | `{r.hypothesis.category}` | **{r.verdict.value}** | "
            f"`{r.rule_signal_verdict or 'N/A'}` | `{r.ml_classifier_verdict or 'N/A'}` | "
            f"{bc.get('candidate_roc_auc', 0.5):.4f} | {bc.get('candidate_log_loss', 0.693):.4f} | "
            f"{bc.get('baseline_log_loss', 0.693):.4f} | {pl_p:.4f} | {ss.get('bh_fdr_adjusted_p', 1.0):.4f} | "
            f"{net_r:+.4f}% |"
        )

    lines.extend(["", "---", "", "## 3. Detailed Hypothesis Audits, Walk-Forward Folds & Cost Sensitivity", ""])

    for r in batch.reports:
        lines.extend([
            f"### {r.hypothesis.hypothesis_id}: {r.hypothesis.title} — `{r.verdict.value}`",
            f"- **Research Question:** {r.hypothesis.spec.research_question}",
            f"- **Null Hypothesis ($H_0$):** {r.hypothesis.spec.null_hypothesis}",
            f"- **Dataset & Checksum:** `{r.dataset_version}` (`{r.dataset_checksum_sha256 or 'n/a'}`, `n = {r.total_aligned_rows}` aligned rows)",
            f"- **Conclusion:** {r.honest_conclusion}",
            "",
        ])
        if r.falsification_reasons:
            lines.append("**Falsification / Disproof Grounds:**")
            for reason in r.falsification_reasons:
                lines.append(f"- {reason}")
            lines.append("")

        detected_biases = [b for b in r.bias_findings if b.detected]
        if detected_biases:
            lines.append("**Bias, Drift & Survivorship Audits Triggered:**")
            for bf in detected_biases:
                lines.append(f"- `[{bf.severity}] {bf.check_name}`: {bf.detail}")
            lines.append("")

        if r.walk_forward_folds:
            lines.extend([
                "**Purged Expanding Walk-Forward OOS Folds:**",
                "",
                "| Fold | Train Period | Test Period | Purge | OOS AUC | Model LL | Base LL | Net Return (1x+5bps) | Trades |",
                "| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ])
            for f in r.walk_forward_folds:
                lines.append(
                    f"| {f.fold_index} | `{f.train_start}..{f.train_end}` | `{f.test_start}..{f.test_end}` | "
                    f"{f.purge_gap_bars}b | {f.candidate_roc_auc:.4f} | {f.candidate_log_loss:.4f} | "
                    f"{f.baseline_log_loss:.4f} | {f.mean_net_return_after_cost_pct:+.4f}% | {f.signal_trades} |"
                )
            lines.append("")

        if r.cost_sensitivity and r.cost_sensitivity.tiers:
            lines.extend([
                "**NSE Transaction Cost & Slippage Erosion:**",
                "",
                "| Cost Tier | Trades | Gross Mean/Trade | Roundtrip Drag | Net Mean/Trade | Net Cum Return | B&H Bench |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ])
            for t in r.cost_sensitivity.tiers:
                lines.append(
                    f"| {t.label} | {t.n_trades} | {t.gross_mean_trade_return_pct:+.4f}% | "
                    f"{t.estimated_roundtrip_cost_pct:.4f}% | {t.net_mean_trade_return_pct:+.4f}% | "
                    f"{t.net_cumulative_return_pct:+.2f}% | {t.benchmark_buy_hold_pct:+.2f}% |"
                )
            lines.append("")

        if r.reproducibility:
            lines.append(
                f"*Reproducibility:* `git={r.reproducibility.git_commit_hash}`, `seed={r.reproducibility.random_seed}`, "
                f"`features={r.reproducibility.feature_version}`, `catalog_hash={r.reproducibility.feature_catalog_hash}`, "
                f"`python={r.reproducibility.python_version}`"
            )
            lines.append("")

    return "\n".join(lines)
