"""Causal Look-Ahead Leakage, Survivorship Bias, Overfitting, and Sample-Power Auditor."""

from __future__ import annotations

from datetime import date
from typing import Callable, List, Sequence

import numpy as np
import pandas as pd

from indian_equity_agent.models.evaluation import ModelEvaluator

from ..core.schemas import DataQualityReport, EpistemicStatus
from ..market.universes import PointInTimeUniverse
from ..research.validation import verify_causal_feature_invariance
from .contracts import BiasAuditFinding


class LeakageAndBiasDetector:
    """Runs adversarial diagnostic probes to uncover leakage, survivorship, drift, overfitting, and underpowering."""

    @staticmethod
    def audit_prefix_causality(
        feature_fn: Callable[[pd.DataFrame], pd.DataFrame],
        raw_df: pd.DataFrame,
        target_columns: Sequence[str],
        atol: float = 1e-9,
    ) -> BiasAuditFinding:
        """Verifies mathematically that adding future OHLCV rows never alters past feature rows."""
        if raw_df.empty or len(raw_df) < 15:
            return BiasAuditFinding(
                check_name="prefix_truncation_causality",
                severity="MEDIUM",
                detected=True,
                detail="Insufficient bars (< 15) to run prefix-truncation causality invariance test.",
            )

        res = verify_causal_feature_invariance(feature_fn=feature_fn, df=raw_df, cutoff_fracs=(0.45, 0.72), atol=atol)
        target_set = set(target_columns)
        relevant_violations = [
            v for v in res.get("violations", [])
            if any(v.startswith(f"{col}@") for col in target_set)
        ] if target_set else list(res.get("violations", []))

        detected = len(relevant_violations) > 0
        return BiasAuditFinding(
            check_name="prefix_truncation_causality",
            severity="CRITICAL" if detected else "INFO",
            detected=detected,
            detail=(
                f"LOOK-AHEAD LEAKAGE DETECTED in target feature(s): {relevant_violations[:5]}"
                if detected
                else f"Prefix-truncation invariance passed across {len(target_set) or res.get('columns_checked', 0)} column(s)."
            ),
            evidence={
                "violations": relevant_violations,
                "cutoffs_checked": res.get("cutoffs_checked", []),
                "all_violations_count": len(res.get("violations", [])),
            },
        )

    @staticmethod
    def audit_future_target_correlation(
        feat_df: pd.DataFrame,
        feature_cols: Sequence[str],
        fwd_1d: pd.Series,
        fwd_horizon: pd.Series,
        corr_threshold: float = 0.65,
    ) -> BiasAuditFinding:
        """Detects implausibly high contemporaneous correlation with future returns (target leakage probe)."""
        suspects: dict[str, float] = {}
        max_abs_corr = 0.0
        for col in feature_cols:
            if col not in feat_df.columns:
                continue
            s = pd.to_numeric(feat_df[col], errors="coerce")
            for name_lbl, tgt in (("fwd_1d", fwd_1d), ("fwd_horizon", fwd_horizon)):
                pair = pd.concat([s, tgt], axis=1).dropna()
                if len(pair) < 20:
                    continue
                if float(pair.iloc[:, 0].std()) <= 1e-12 or float(pair.iloc[:, 1].std()) <= 1e-12:
                    continue
                corr = abs(float(pair.iloc[:, 0].corr(pair.iloc[:, 1])))
                if np.isfinite(corr):
                    max_abs_corr = max(max_abs_corr, corr)
                    if corr >= corr_threshold:
                        suspects[f"{col}~{name_lbl}"] = round(corr, 4)

        detected = len(suspects) > 0
        return BiasAuditFinding(
            check_name="future_target_leakage_probe",
            severity="CRITICAL" if detected else "INFO",
            detected=detected,
            detail=(
                f"DIRECT TARGET LEAKAGE SUSPECTED: implausible feature-future correlation >= {corr_threshold}: {suspects}"
                if detected
                else f"No implausible feature-to-future correlation detected (max |r| = {max_abs_corr:.4f} < {corr_threshold})."
            ),
            evidence={"max_abs_corr": round(max_abs_corr, 4), "suspects": suspects},
        )

    @staticmethod
    def audit_overfitting_gap(
        train_auc: float,
        oos_auc: float,
        gap_threshold: float = 0.08,
    ) -> BiasAuditFinding:
        """Flags sharp performance collapse between in-sample fit and out-of-sample evaluation."""
        gap = round(float(train_auc) - float(oos_auc), 4)
        collapsed = (gap > gap_threshold) or (train_auc >= 0.60 and oos_auc <= 0.51)
        return BiasAuditFinding(
            check_name="in_sample_overfitting_collapse",
            severity="HIGH" if collapsed else "INFO",
            detected=collapsed,
            detail=(
                f"Overfitting gap detected: train ROC-AUC={train_auc:.4f} collapses to OOS={oos_auc:.4f} (gap={gap:+.4f})."
                if collapsed
                else f"Train-to-OOS generalization gap controlled ({train_auc:.4f} -> {oos_auc:.4f}, gap={gap:+.4f})."
            ),
            evidence={"train_roc_auc": round(train_auc, 4), "oos_roc_auc": round(oos_auc, 4), "gap": gap},
        )

    @staticmethod
    def audit_feature_non_stationarity(
        feat_df: pd.DataFrame,
        feature_cols: Sequence[str],
        psi_threshold: float = 0.25,
    ) -> BiasAuditFinding:
        """Measures Population Stability Index across early vs late halves to detect regime distribution shift."""
        shifted: dict[str, float] = {}
        max_psi = 0.0
        half = len(feat_df) // 2
        if half >= 15:
            early = feat_df.iloc[:half]
            late = feat_df.iloc[half:]
            for col in feature_cols:
                if col not in feat_df.columns:
                    continue
                psi = float(ModelEvaluator.population_stability_index(early[col].to_numpy(), late[col].to_numpy()))
                max_psi = max(max_psi, psi)
                if psi > psi_threshold:
                    shifted[col] = round(psi, 4)

        detected = len(shifted) > 0
        return BiasAuditFinding(
            check_name="feature_distribution_shift_psi",
            severity="MEDIUM" if detected else "INFO",
            detected=detected,
            detail=(
                f"Major non-stationarity (PSI > {psi_threshold}) in {len(shifted)}/{len(feature_cols)} feature(s): {shifted}"
                if detected
                else f"Feature distributions stable across split halves (max PSI = {max_psi:.4f} <= {psi_threshold})."
            ),
            evidence={"max_psi": round(max_psi, 4), "shifted_features": shifted},
        )

    @staticmethod
    def audit_survivorship_and_data_quality(
        universe_symbols: Sequence[str],
        start_d: date,
        end_d: date,
        quality_reports: Sequence[DataQualityReport],
        data_source_type: EpistemicStatus,
    ) -> List[BiasAuditFinding]:
        """Checks survivorship bias against PointInTimeUniverse, OHLCV quality anomalies, and synthetic caveat."""
        findings: List[BiasAuditFinding] = []

        uni = PointInTimeUniverse()
        surv = uni.survivorship_audit(start_d, end_d)
        delisted = surv.get("delisted_or_merged_in_window", [])
        late_list = surv.get("late_listings_in_window", [])
        has_surv = bool(delisted or late_list) or len(universe_symbols) <= 15
        findings.append(
            BiasAuditFinding(
                check_name="survivorship_universe_bias",
                severity="MEDIUM" if has_surv else "LOW",
                detected=has_surv,
                detail=(
                    f"Tested universe ({len(universe_symbols)} active ticker(s)) omits delisted/merged NSE constituents "
                    f"({delisted}) in {start_d}..{end_d}; multi-year equity tests retain surviving-constituent selection bias."
                ),
                evidence={
                    "universe_count": len(universe_symbols),
                    "delisted_or_merged_in_window": delisted,
                    "late_listings_in_window": late_list,
                },
            )
        )

        invalid_total = sum(q.invalid_ohlc_count for q in quality_reports)
        jump_total = sum(q.outlier_jump_count for q in quality_reports)
        dup_total = sum(q.duplicate_timestamp_count for q in quality_reports)
        dq_issue = (invalid_total > 0) or (jump_total > 0)
        findings.append(
            BiasAuditFinding(
                check_name="ohlcv_quality_and_corporate_jumps",
                severity="HIGH" if invalid_total > 0 else ("MEDIUM" if jump_total > 0 else "INFO"),
                detected=dq_issue,
                detail=(
                    f"Audited OHLCV artifacts: invalid_bars={invalid_total}, duplicates={dup_total}, "
                    f"unexplained_>20pct_jumps={jump_total}."
                ),
                evidence={
                    "invalid_ohlc_count": invalid_total,
                    "duplicate_timestamp_count": dup_total,
                    "outlier_jump_count": jump_total,
                },
            )
        )

        if data_source_type == EpistemicStatus.SAMPLE_SYNTHETIC_DATA:
            findings.append(
                BiasAuditFinding(
                    check_name="synthetic_data_non_evidence_guard",
                    severity="HIGH",
                    detected=True,
                    detail="Input series is SAMPLE_SYNTHETIC_DATA; results validate pipeline mechanics ONLY and cannot claim real NSE alpha.",
                    evidence={"data_source_type": data_source_type.value},
                )
            )
        return findings

    @staticmethod
    def audit_sample_power(
        n_oos: int,
        horizon_bars: int,
        signal_trades: int,
    ) -> BiasAuditFinding:
        """Checks effective independent sample size after discounting overlapping multi-bar horizons."""
        n_eff = n_oos // max(1, horizon_bars)
        underpowered = n_eff < 30 or signal_trades < 15
        return BiasAuditFinding(
            check_name="effective_sample_power",
            severity="HIGH" if underpowered else "INFO",
            detected=underpowered,
            detail=(
                f"Underpowered OOS evaluation: {signal_trades} triggered signals across ~{n_eff} non-overlapping {horizon_bars}-bar windows (minimum target: 30 windows & 15 signals)."
                if underpowered
                else f"Sample power adequate: {signal_trades} signals across ~{n_eff} effective non-overlapping {horizon_bars}-bar windows."
            ),
            evidence={"n_oos_rows": n_oos, "effective_independent_windows": n_eff, "signal_trades": signal_trades},
        )
