"""Dedicated Quantitative Research Agent (AEEQuantAuditor) for ApexQuant."""

from __future__ import annotations

import ast
import hashlib
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .contracts import QuantAuditFinding, QuantResearchAuditReport


class AEEQuantAuditor:
    """Audits quantitative research, features, strategies, and backtesting modules reproducibly."""

    QUANT_DIRS = (
        "src/apexquant/features",
        "src/apexquant/research",
        "src/apexquant/backtesting",
        "src/apexquant/models",
        "indian_equity_agent/strategies",
        "indian_equity_agent/backtest",
        "indian_equity_agent/execution/cost_calculator.py",
        "indian_equity_agent/indicators",
    )

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root.resolve()

    def scan_research_modules(self) -> tuple[List[str], List[QuantAuditFinding]]:
        """Statically scans quant modules for look-ahead bias patterns and calculation hazards."""
        modules: List[str] = []
        findings: List[QuantAuditFinding] = []
        seen_paths: set[Path] = set()

        for entry in self.QUANT_DIRS:
            p = (self.repo_root / entry).resolve()
            if p.is_file():
                targets = [p]
            elif p.is_dir():
                targets = sorted(f for f in p.rglob("*.py") if "__pycache__" not in str(f))
            else:
                targets = []

            for fp in targets:
                if fp in seen_paths:
                    continue
                seen_paths.add(fp)
                rel = str(fp.relative_to(self.repo_root)).replace("\\", "/")
                modules.append(rel)
                text = fp.read_text(encoding="utf-8")
                findings.extend(_audit_single_quant_file(rel, text))

        return modules, findings

    def run_audit(self, experiment_id: Optional[str] = None, seed: int = 42) -> QuantResearchAuditReport:
        """Executes static + historical + OOS + cost sensitivity audit cleanly (never activates live trading)."""
        modules, findings = self.scan_research_modules()
        limitations: List[str] = [
            "QuantResearchAgent audits use seeded synthetic data when live NSE bars are offline; historical results never guarantee future profits.",
            "auto_activation_allowed is permanently False: autonomous strategy promotion to live brokerage is disabled.",
        ]

        hist_summary: Dict[str, Any] = {"status": "UNAVAILABLE"}
        cost_summary: Dict[str, Any] = {"status": "UNAVAILABLE"}
        oos_summary: Dict[str, Any] = {"status": "UNAVAILABLE"}
        data_summary: Dict[str, Any] = {"status": "UNAVAILABLE"}

        try:
            from datetime import timedelta

            import pandas as pd

            from indian_equity_agent.backtest.engine import BacktestEngine
            from indian_equity_agent.backtest.research_backtest import (
                BacktestResearchSuite,
                ChronologicalSplitter,
            )
            from indian_equity_agent.core.models import Bar
            from indian_equity_agent.market_data.calendar import IndianMarketCalendar
            from indian_equity_agent.market_data.mock_live_source import MockMarketDataSource
            from indian_equity_agent.models import LogisticRegressionModel
            from indian_equity_agent.strategies.trend_following import TrendFollowingStrategy

            from ..core.schemas import HypothesisSpec
            from ..data.validation.auditor import audit_ohlcv_dataframe
            from ..features.feature_registry import FeatureRegistry
            from ..research.hypotheses import QuantitativeHypothesisRunner

            end_dt = IndianMarketCalendar.now_ist()
            start_dt = end_dt - timedelta(days=420)
            bars_obj = MockMarketDataSource(seed=seed).get_historical_bars(
                "RELIANCE", start_date=start_dt, end_date=end_dt, interval="1d", limit=260
            )
            strat = TrendFollowingStrategy()

            # 1. Data integrity audit
            df = pd.DataFrame([b.model_dump() for b in bars_obj]).set_index("timestamp")
            clean_df, audit_res = audit_ohlcv_dataframe(
                symbol="RELIANCE.NS",
                df=df,
                provider="mock",
                dataset_version="RELIANCE_NS_SYNTHETIC",
            )
            data_summary = {
                "status": "MEASURED",
                "rows": int(audit_res.row_count),
                "invalid_ohlc_count": int(audit_res.invalid_ohlc_count),
                "duplicate_count": int(audit_res.duplicate_timestamp_count),
                "missingness_pct": float(audit_res.missingness_pct),
            }

            # 2. Historical simulation vs buy-and-hold benchmark
            eng = BacktestEngine(strategy=strat, initial_capital=500000.0, execution_timing="next_open")
            bt_res = eng.run(symbol="RELIANCE.NS", bars=bars_obj)
            if "error" not in bt_res:
                hist_summary = {
                    "status": "MEASURED",
                    "data_source_type": "SAMPLE_SYNTHETIC_DATA",
                    "return_pct": float(bt_res.get("return_pct", 0.0)),
                    "benchmark_return_pct": bt_res.get("benchmark_return_pct"),
                    "sharpe_ratio": float(bt_res.get("sharpe_ratio", 0.0)),
                    "max_drawdown_pct": float(bt_res.get("max_drawdown_pct", 0.0)),
                    "total_trades": int(bt_res.get("total_trades", 0)),
                    "total_statutory_costs": float(bt_res.get("total_statutory_costs", 0.0)),
                }
                bm_ret = bt_res.get("benchmark_return_pct")
                if bm_ret is not None and float(bt_res.get("return_pct", 0.0)) < float(bm_ret):
                    findings.append(
                        QuantAuditFinding(
                            finding_id=f"QNT_BM_{uuid.uuid4().hex[:6]}",
                            category="benchmark_gap",
                            severity="LOW",
                            module_path="indian_equity_agent/strategies/trend_following.py",
                            description=f"Seeded sample backtest ({bt_res.get('return_pct')}%) trailed buy-and-hold benchmark ({bm_ret}%).",
                            recommendation="Do not deploy strategy without stronger positive OOS excess return over benchmark.",
                        )
                    )

            # 3. Transaction-cost & slippage sensitivity grid
            suite = BacktestResearchSuite(initial_capital=500000.0)
            grid = suite.run_cost_and_slippage_sensitivity(
                strategy=strat,
                symbol="RELIANCE.NS",
                bars=[Bar(**b.model_dump()) for b in bars_obj],
                slippage_grid=[0.0005, 0.0015],
                cost_multipliers=[1.0, 2.0],
            )
            cost_summary = {
                "status": "MEASURED",
                "grid_rows": len(grid),
                "min_return_pct": min((r["return_pct"] for r in grid), default=0.0),
                "max_return_pct": max((r["return_pct"] for r in grid), default=0.0),
                "rows": grid,
            }

            # 4. Chronological OOS validation & overfitting check
            runner = QuantitativeHypothesisRunner()
            feat_df = FeatureRegistry().build_feature_matrix(clean_df)
            fcols = ["ret_1", "ret_5", "realized_vol_20", "volume_z_20", "rsi_14"]
            tr_sl, va_sl, te_sl = ChronologicalSplitter.train_val_test_split(len(clean_df), 0.55, 0.25, purge_gap=5)
            spec = HypothesisSpec(
                research_question="Causal momentum and volatility features predict 5-bar forward return sign",
                null_hypothesis="Features add zero out-of-sample predictive discrimination",
                alternative_hypothesis="Features show non-zero out-of-sample discrimination",
                dataset_definition="RELIANCE_NS_SYNTHETIC",
                measurement_period=f"{clean_df.index[0].date()}..{clean_df.index[-1].date()}",
                feature_definitions=fcols,
                statistical_method="OLS_HAC+LogisticRegression_OOS+BH_FDR",
            )
            h_res = runner.evaluate(
                spec=spec,
                feat_df=feat_df,
                feature_cols=fcols,
                model=LogisticRegressionModel(seed=seed),
                horizon_bars=5,
                dataset_version="RELIANCE_NS_SYNTHETIC",
                seed=seed,
            )
            model_meta = h_res["model_metadata"]
            metrics = model_meta.metrics
            cal = model_meta.calibration_metrics
            mt = h_res.get("multiple_testing", {})
            roc = float(metrics.get("roc_auc", 0.5))
            base_roc = float(metrics.get("baseline_roc_auc", 0.5))
            fdr_sig = sum(1 for r in mt.get("rejected", []) if r)
            oos_summary = {
                "status": "MEASURED",
                "train_rows": int(tr_sl.stop - tr_sl.start),
                "eval_rows": int(te_sl.stop - va_sl.start),
                "roc_auc": round(roc, 4),
                "baseline_roc_auc": round(base_roc, 4),
                "brier_score": float(cal.get("brier_score", 0.25)),
                "fdr_significant_count": fdr_sig,
            }
            if roc <= base_roc + 0.02 or fdr_sig == 0:
                findings.append(
                    QuantAuditFinding(
                        finding_id=f"QNT_OVF_{uuid.uuid4().hex[:6]}",
                        category="overfitting_risk",
                        severity="LOW",
                        module_path="src/apexquant/research/hypotheses.py",
                        description=f"OOS ROC-AUC ({roc:.3f}) vs MajorityClassBaseline ({base_roc:.3f}) shows weak/non-significant edge (FDR sig={fdr_sig}).",
                        recommendation="Retain research hypothesis status only; block strategy promotion under OOS gate.",
                    )
                )
        except Exception as exc:
            limitations.append(f"Dynamic quant simulation check partially unavailable: {exc}")

        sev_counts: Dict[str, int] = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
        for f in findings:
            sev_counts[f.severity] = sev_counts.get(f.severity, 0) + 1

        audit_id = f"QAUD_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        canonical_body = {
            "audit_id": audit_id,
            "experiment_id": experiment_id,
            "modules_scanned": modules,
            "severity_counts": sev_counts,
            "historical_backtest_summary": hist_summary,
            "cost_sensitivity_summary": cost_summary,
            "oos_validation_summary": oos_summary,
            "data_integrity_summary": data_summary,
            "auto_activation_allowed": False,
        }
        import json

        sha = hashlib.sha256(json.dumps(canonical_body, sort_keys=True).encode("utf-8")).hexdigest()
        return QuantResearchAuditReport(
            audit_id=audit_id,
            experiment_id=experiment_id,
            modules_scanned=modules,
            findings=findings,
            severity_counts=sev_counts,
            historical_backtest_summary=hist_summary,
            cost_sensitivity_summary=cost_summary,
            oos_validation_summary=oos_summary,
            data_integrity_summary=data_summary,
            auto_activation_allowed=False,
            limitations=limitations,
            report_sha256=sha,
        )


def _audit_single_quant_file(rel_path: str, source_code: str) -> List[QuantAuditFinding]:
    """Detects potential look-ahead shifts, bfill leakage, or calculation hazards via AST."""
    findings: List[QuantAuditFinding] = []
    try:
        tree = ast.parse(source_code, filename=rel_path)
    except SyntaxError as exc:
        findings.append(
            QuantAuditFinding(
                finding_id=f"QNT_SYN_{uuid.uuid4().hex[:6]}",
                category="calculation_error",
                severity="CRITICAL",
                module_path=rel_path,
                line=exc.lineno,
                description=f"SyntaxError prevents quantitative module verification: {exc.msg}",
                recommendation="Fix Python syntax before any backtest or research execution.",
            )
        )
        return findings

    lines = source_code.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            # Look-ahead `.shift(-N)` inside feature/strategy/indicator code (forward targets are allowed in hypotheses/evaluation)
            if attr == "shift" and node.args:
                arg0 = node.args[0]
                is_negative = (
                    isinstance(arg0, ast.UnaryOp)
                    and isinstance(arg0.op, ast.USub)
                    and not rel_path.endswith(("hypotheses.py", "evaluation.py"))
                )
                if is_negative:
                    ln = node.lineno
                    snippet = lines[ln - 1].strip() if 1 <= ln <= len(lines) else ""
                    findings.append(
                        QuantAuditFinding(
                            finding_id=f"QNT_LA_{uuid.uuid4().hex[:6]}",
                            category="look_ahead_bias",
                            severity="HIGH",
                            module_path=rel_path,
                            line=ln,
                            description=f"Negative `.shift(...)` detected outside label/hypothesis builder: `{snippet[:100]}`",
                            recommendation="Verify this forward shift is strictly a target label and never an input feature.",
                        )
                    )
            elif attr == "bfill":
                ln = node.lineno
                findings.append(
                    QuantAuditFinding(
                        finding_id=f"QNT_BF_{uuid.uuid4().hex[:6]}",
                        category="look_ahead_bias",
                        severity="MEDIUM",
                        module_path=rel_path,
                        line=ln,
                        description="Backward fill `.bfill()` can propagate future values earlier in time-series.",
                        recommendation="Replace `.bfill()` with causal `.ffill()` or explicit warmup filtering.",
                    )
                )

    return findings
