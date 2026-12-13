"""APEXQUANT FALSIFY — Autonomous Scientific Falsification & Out-of-Sample Research Engine."""

from __future__ import annotations

import logging
import platform
import time
import uuid
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from indian_equity_agent.core.models import ProductType
from indian_equity_agent.data_platform import MarketDataPipeline
from indian_equity_agent.execution.cost_calculator import IndianCostCalculator
from indian_equity_agent.market_data.calendar import IndianMarketCalendar
from indian_equity_agent.market_data.mock_live_source import MockMarketDataSource
from indian_equity_agent.market_data.yfinance_source import YFinanceSource
from indian_equity_agent.models import (
    BaseQuantModel,
    GradientBoostedClassifier,
    LogisticRegressionModel,
    MajorityClassBaseline,
    PlattProbabilityCalibrator,
    RandomForestStumpsClassifier,
)
from indian_equity_agent.models.evaluation import ModelEvaluator
from indian_equity_agent.research.experiments import ExperimentTracker, _get_git_commit_hash
from indian_equity_agent.research.statistics import StatisticalResearchEngine

from ..core.schemas import DataQualityReport, EpistemicStatus
from ..core.symbols import format_nse_symbol
from ..features.feature_registry import FEATURE_VERSION, FeatureRegistry
from ..research.validation import ChronologicalSplitter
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
from .generator import HypothesisGenerator

logger = logging.getLogger("apexquant.falsify.engine")


def _evaluate_signal_clauses(feat_df: pd.DataFrame, clauses: Sequence[ConditionClause]) -> pd.Series:
    """Evaluates causal condition clauses without ever looking at future rows."""
    if feat_df.empty or not clauses:
        return pd.Series(False, index=feat_df.index)

    mask = pd.Series(True, index=feat_df.index)
    for clause in clauses:
        if clause.feature not in feat_df.columns:
            return pd.Series(False, index=feat_df.index)
        s = pd.to_numeric(feat_df[clause.feature], errors="coerce")
        op = clause.operator
        if op == ">":
            c_mask = s > clause.threshold
        elif op == ">=":
            c_mask = s >= clause.threshold
        elif op == "<":
            c_mask = s < clause.threshold
        elif op == "<=":
            c_mask = s <= clause.threshold
        elif op == "gt_expanding_median":
            exp_med = s.expanding(min_periods=25).median()
            c_mask = s > exp_med
        elif op == "gt_expanding_p75":
            exp_q75 = s.expanding(min_periods=25).quantile(0.75)
            c_mask = s > exp_q75
        elif op == "lt_expanding_p25":
            exp_q25 = s.expanding(min_periods=25).quantile(0.25)
            c_mask = s < exp_q25
        else:
            c_mask = pd.Series(False, index=feat_df.index)
        mask = mask & c_mask.fillna(False)
    return mask


def _instantiate_model(family: str, seed: int) -> BaseQuantModel:
    if family == "random_forest":
        return RandomForestStumpsClassifier(n_estimators=25, max_features_ratio=0.75, seed=seed)
    if family == "gradient_boosting":
        return GradientBoostedClassifier(n_estimators=30, learning_rate=0.08, seed=seed)
    return LogisticRegressionModel(seed=seed)


class ApexQuantFalsifyEngine:
    """Generates hypotheses, tests anti-causality/leakage/biases, runs purged WF & cost stress, and renders verdicts."""

    DEFAULT_UNIVERSE: List[str] = [
        "RELIANCE.NS",
        "TCS.NS",
        "HDFCBANK.NS",
        "INFY.NS",
        "ICICIBANK.NS",
    ]

    def __init__(
        self,
        data_pipeline: Optional[MarketDataPipeline] = None,
        stats_engine: Optional[StatisticalResearchEngine] = None,
        experiment_tracker: Optional[ExperimentTracker] = None,
        metadata_store: Optional[Any] = None,
    ):
        self.yfinance_source = YFinanceSource()
        self.mock_source = MockMarketDataSource(seed=42)
        self.data_pipeline = data_pipeline or MarketDataPipeline(
            providers={"yfinance": self.yfinance_source, "mock_synthetic": self.mock_source},
            metadata_store=metadata_store,
        )
        self.stats = stats_engine or StatisticalResearchEngine()
        self.tracker = experiment_tracker or ExperimentTracker(metadata_store=self.data_pipeline.metadata_store)
        self.feature_registry = FeatureRegistry(periods_per_year=252)
        self.cost_calc = IndianCostCalculator()
        self.generator = HypothesisGenerator()

    def _acquire_panel(
        self,
        symbols: Sequence[str],
        days: int,
        use_mock: bool,
        seed: int,
        require_benchmark: bool = True,
        custom_feature_builder: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
    ) -> Tuple[pd.DataFrame, EpistemicStatus, List[DataQualityReport], str, str, Optional[pd.DataFrame], str]:
        """Acquires real or explicitly synthetic OHLCV datasets without silent fabrication fallback."""
        end_dt = IndianMarketCalendar.now_ist()
        start_dt = end_dt - timedelta(days=max(120, days))
        clean_syms = [format_nse_symbol(s) for s in symbols if s and s.strip()]
        if not clean_syms:
            clean_syms = list(self.DEFAULT_UNIVERSE)

        if use_mock:
            epistemic = EpistemicStatus.SAMPLE_SYNTHETIC_DATA
            # Deterministic synthetic provider seeded cleanly without touching production yfinance cache
            mock_src = MockMarketDataSource(seed=seed)
            self.data_pipeline.register_provider("mock_synthetic", mock_src)
            priority = ["mock_synthetic"]
        else:
            epistemic = EpistemicStatus.OBSERVED_MARKET_DATA
            priority = ["yfinance"]

        benchmark_close: Optional[pd.Series] = None
        if require_benchmark:
            try:
                bm_df, _, _ = self.data_pipeline.ingest_ohlcv(
                    symbol="^NSEI",
                    category="index_data",
                    interval="1d",
                    start_date=start_dt,
                    end_date=end_dt,
                    provider_priority=priority,
                    persist=False,
                )
                if not bm_df.empty:
                    benchmark_close = bm_df["close"]
            except Exception as exc:
                logger.warning("Benchmark ^NSEI ingest notice (%s): %s", priority[0], exc)

        panel_parts: List[pd.DataFrame] = []
        quality_reports: List[DataQualityReport] = []
        raw_sample_df: Optional[pd.DataFrame] = None
        checksums: List[str] = []
        ds_versions: List[str] = []

        for sym in clean_syms:
            try:
                df, prov, qual = self.data_pipeline.ingest_ohlcv(
                    symbol=sym,
                    category="historical_ohlcv",
                    interval="1d",
                    start_date=start_dt,
                    end_date=end_dt,
                    provider_priority=priority,
                    persist=False,
                )
            except Exception as exc:
                logger.warning("FALSIFY ingest unavailable for %s (%s): %s", sym, priority[0], exc)
                continue

            if df.empty or len(df) < 60:
                continue

            if raw_sample_df is None:
                raw_sample_df = df.copy()
            quality_reports.append(qual)
            checksums.append(prov.checksum_sha256[:12])
            ds_versions.append(prov.dataset_version)

            feat_df = (
                custom_feature_builder(df)
                if custom_feature_builder is not None
                else self.feature_registry.build_feature_matrix(df, benchmark_close=benchmark_close)
            )
            feat_df = feat_df.copy()
            feat_df["_symbol"] = sym
            feat_df["_date"] = pd.to_datetime(feat_df.index)
            panel_parts.append(feat_df)

        if not panel_parts:
            return pd.DataFrame(), epistemic, quality_reports, "UNAVAILABLE", "", raw_sample_df, ""

        panel = pd.concat(panel_parts, axis=0)
        panel.sort_values(["_date", "_symbol"], inplace=True)
        d_min = str(pd.to_datetime(panel["_date"]).min().date())
        d_max = str(pd.to_datetime(panel["_date"]).max().date())
        ds_tag = f"FALSIFY_{len(quality_reports)}SYM_{d_min}_{d_max}"
        combined_sha = "|".join(checksums[:5])
        return panel, epistemic, quality_reports, ds_tag, combined_sha, raw_sample_df, f"{d_min}..{d_max}"

    def _compute_targets_and_signals(
        self,
        panel: pd.DataFrame,
        hypothesis: GeneratedHypothesis,
    ) -> pd.DataFrame:
        """Computes strict next-bar-open trade entry targets & causal clause triggers per symbol."""
        base = panel.copy()
        if "_symbol" not in base.columns:
            base["_symbol"] = base["symbol"].astype(str) if "symbol" in base.columns else "UNKNOWN"
        if "_date" not in base.columns:
            ts_src = (
                base["timestamp"]
                if "timestamp" in base.columns
                else (base["date"] if "date" in base.columns else base.index)
            )
            base["_date"] = pd.to_datetime(ts_src)
        out_parts: List[pd.DataFrame] = []
        h = hypothesis.horizon_bars
        for _sym, grp in base.groupby("_symbol", sort=False):
            g = grp.sort_values("_date").copy()
            # Next-bar open entry -> horizon close exit avoids same-bar close look-ahead
            next_open = g["open"].astype(float).shift(-1)
            exit_close = g["close"].astype(float).shift(-h)
            fwd_1d = (g["close"].astype(float).shift(-1) / g["close"].astype(float)) - 1.0
            raw_ret = (exit_close / next_open.replace(0, np.nan)) - 1.0
            dir_ret = raw_ret if hypothesis.direction == "LONG" else -raw_ret

            g["_entry_open"] = next_open
            g["_exit_close"] = exit_close
            g["_fwd_1d"] = fwd_1d
            g["_fwd_ret"] = dir_ret
            g["_y_bin"] = (dir_ret > 0.0).astype(float)
            g["_clause_signal"] = _evaluate_signal_clauses(g, hypothesis.signal_conditions)
            out_parts.append(g)

        merged = pd.concat(out_parts, axis=0)
        merged.sort_values(["_date", "_symbol"], inplace=True)
        return merged

    def _run_placebo_test(
        self,
        y_bin_oos: np.ndarray,
        y_ret_oos: np.ndarray,
        probs_oos: np.ndarray,
        sig_mask_oos: np.ndarray,
        horizon_bars: int,
        seed: int,
        n_perm: int = 50,
    ) -> PlaceboTestResult:
        """Evaluates observed OOS AUC and signal spread against circular-block-shifted null permutations."""
        obs_auc = float(ModelEvaluator.classification_metrics(y_bin_oos, probs_oos).get("roc_auc", 0.5))
        if bool(np.any(sig_mask_oos)) and bool(np.any(~sig_mask_oos)):
            obs_spread = float(np.mean(y_ret_oos[sig_mask_oos]) - np.mean(y_ret_oos[~sig_mask_oos])) * 100.0
        elif bool(np.any(sig_mask_oos)):
            obs_spread = float(np.mean(y_ret_oos[sig_mask_oos])) * 100.0
        else:
            obs_spread = 0.0

        rng = np.random.default_rng(seed)
        null_aucs: List[float] = []
        null_spreads: List[float] = []
        n = len(y_bin_oos)
        block_sz = max(1, min(horizon_bars, max(1, n // 5)))

        # Block permutation preserves short-run dependence while breaking true feature-future alignment
        block_indices = [np.arange(i, min(n, i + block_sz)) for i in range(0, n, block_sz)]
        for _ in range(n_perm):
            order = rng.permutation(len(block_indices))
            perm_idx = np.concatenate([block_indices[j] for j in order])
            yb_p = y_bin_oos[perm_idx]
            yr_p = y_ret_oos[perm_idx]
            auc_p = float(ModelEvaluator.classification_metrics(yb_p, probs_oos).get("roc_auc", 0.5))
            null_aucs.append(auc_p)
            if bool(np.any(sig_mask_oos)) and bool(np.any(~sig_mask_oos)):
                sp = float(np.mean(yr_p[sig_mask_oos]) - np.mean(yr_p[~sig_mask_oos])) * 100.0
            elif bool(np.any(sig_mask_oos)):
                sp = float(np.mean(yr_p[sig_mask_oos])) * 100.0
            else:
                sp = 0.0
            null_spreads.append(sp)

        auc_arr = np.asarray(null_aucs, dtype=float)
        sp_arr = np.asarray(null_spreads, dtype=float)
        p_auc = float((np.sum(auc_arr >= obs_auc) + 1.0) / (n_perm + 1.0))
        p_spread = float((np.sum(sp_arr >= obs_spread) + 1.0) / (n_perm + 1.0))

        return PlaceboTestResult(
            permutations=n_perm,
            seed=seed,
            observed_roc_auc=round(obs_auc, 4),
            observed_signal_spread_pct=round(obs_spread, 4),
            null_auc_mean=round(float(np.mean(auc_arr)), 4),
            null_auc_p95=round(float(np.quantile(auc_arr, 0.95)), 4),
            null_spread_mean_pct=round(float(np.mean(sp_arr)), 4),
            null_spread_p95_pct=round(float(np.quantile(sp_arr, 0.95)), 4),
            empirical_auc_p_value=round(p_auc, 4),
            empirical_spread_p_value=round(p_spread, 4),
            rejected_null_at_alpha=(p_auc < 0.05) or (p_spread < 0.05),
        )

    def _compute_cost_tiers(
        self,
        df_oos: pd.DataFrame,
        sig_mask: np.ndarray,
        direction: str,
        horizon_bars: int,
    ) -> TransactionCostCheck:
        """Evaluates non-overlapping signal trades net of realistic Indian statutory charges + slippage tiers."""
        work = df_oos.copy()
        work["_sig"] = sig_mask

        # Select non-overlapping trades per symbol separated by horizon_bars cooldown
        selected_trades: List[Dict[str, Any]] = []
        bm_returns: List[float] = []
        for _sym, grp in work.groupby("_symbol", sort=False):
            g = grp.sort_values("_date")
            closes = g["close"].astype(float).to_numpy()
            if len(closes) >= 2 and closes[0] > 0:
                bm_returns.append(((closes[-1] / closes[0]) - 1.0) * 100.0)
            last_trade_i = -horizon_bars - 10
            for pos_i, (_, row) in enumerate(g.iterrows()):
                if pos_i - last_trade_i < horizon_bars:
                    continue
                if bool(row["_sig"]) and pd.notna(row["_entry_open"]) and pd.notna(row["_exit_close"]):
                    ep = float(row["_entry_open"])
                    xp = float(row["_exit_close"])
                    if ep > 0 and xp > 0:
                        qty = max(1, int(50000.0 // ep))
                        selected_trades.append({"entry": ep, "exit": xp, "qty": qty})
                        last_trade_i = pos_i

        bm_pct = round(float(np.mean(bm_returns)), 2) if bm_returns else 0.0
        tiers_spec = [
            ("0x Gross (Frictionless)", 0.0, 0.0),
            ("1.0x Statutory NSE + 5 bps Slippage", 5.0, 1.0),
            ("1.5x Statutory NSE + 10 bps Slippage", 10.0, 1.5),
            ("2.0x Stress Impact + 20 bps Slippage", 20.0, 2.0),
        ]

        outcomes: List[CostTierOutcome] = []
        is_short = direction == "SHORT"
        gross_mean = 0.0
        base_net_mean = 0.0

        for label, slp_bps, cm in tiers_spec:
            slp = slp_bps / 10000.0
            net_rets: List[float] = []
            gross_rets: List[float] = []
            cost_pcts: List[float] = []

            for tr in selected_trades:
                ep = tr["entry"]
                xp = tr["exit"]
                qty = tr["qty"]
                slip_ep = ep * (1.0 - slp if is_short else 1.0 + slp)
                slip_xp = xp * (1.0 + slp if is_short else 1.0 - slp)
                notional = slip_ep * qty
                raw_ret = ((slip_ep - slip_xp) / slip_ep) if is_short else ((slip_xp - slip_ep) / slip_ep)
                gross_unslipped = ((ep - xp) / ep) if is_short else ((xp - ep) / ep)
                gross_rets.append(gross_unslipped)

                if cm > 0.0:
                    c_dict = self.cost_calc.calculate_roundtrip_costs(
                        quantity=qty,
                        entry_price=slip_ep,
                        exit_price=slip_xp,
                        is_short=is_short,
                        product=ProductType.CNC,
                    )
                    charges = float(c_dict["total_charges"]) * cm
                else:
                    charges = 0.0

                cost_frac = charges / max(1.0, notional)
                net_r = raw_ret - cost_frac
                net_rets.append(net_r)
                cost_pcts.append(cost_frac * 100.0 + (gross_unslipped - raw_ret) * 100.0)

            n_tr = len(net_rets)
            if n_tr > 0:
                arr_net = np.asarray(net_rets, dtype=float)
                mean_gross = float(np.mean(gross_rets)) * 100.0
                mean_net = float(np.mean(arr_net)) * 100.0
                mean_cost = float(np.mean(cost_pcts))
                cum_net = (float(np.prod(1.0 + arr_net)) - 1.0) * 100.0
                sd = float(np.std(arr_net, ddof=1)) if n_tr > 1 else 0.0
                sharpe = ((float(np.mean(arr_net)) / sd) * np.sqrt(252.0 / max(1, horizon_bars))) if sd > 1e-8 else 0.0
            else:
                mean_gross = mean_net = mean_cost = cum_net = sharpe = 0.0

            if cm == 0.0:
                gross_mean = mean_gross
            if label.startswith("1.0x"):
                base_net_mean = mean_net

            outcomes.append(
                CostTierOutcome(
                    label=label,
                    slippage_bps_one_way=slp_bps,
                    cost_multiplier=cm,
                    n_trades=n_tr,
                    gross_mean_trade_return_pct=round(mean_gross, 4),
                    estimated_roundtrip_cost_pct=round(mean_cost, 4),
                    net_mean_trade_return_pct=round(mean_net, 4),
                    net_cumulative_return_pct=round(cum_net, 2),
                    benchmark_buy_hold_pct=bm_pct,
                    net_sharpe_approx=round(sharpe, 2),
                    positive_net_expectancy=(n_tr > 0 and mean_net > 0.0 and sharpe > 0.0),
                )
            )

        base_ok = outcomes[1].positive_net_expectancy if len(outcomes) > 1 else False
        stress_ok = outcomes[-1].positive_net_expectancy if outcomes else False
        erosion = round(gross_mean - base_net_mean, 4)
        return TransactionCostCheck(
            passed_baseline_friction=base_ok,
            passed_stress_friction=stress_ok,
            break_even_cost_erosion_pct=erosion,
            tiers=outcomes,
            verdict_note=(
                "Net expectancy stays positive after statutory charges + 5 bps slippage."
                if base_ok
                else "Signal does not overcome realistic NSE statutory charges + 5 bps slippage."
            ),
        )

    def falsify_single(
        self,
        hypothesis: GeneratedHypothesis,
        panel: pd.DataFrame,
        epistemic: EpistemicStatus,
        quality_reports: Sequence[DataQualityReport],
        dataset_version: str,
        dataset_checksum: str,
        date_range: str,
        raw_sample_df: Optional[pd.DataFrame],
        seed: int = 42,
        n_folds: int = 4,
        n_permutations: int = 50,
        feature_builder_for_audit: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
    ) -> FalsificationAttemptReport:
        """Runs full adversarial falsification protocol against one quantitative hypothesis."""
        rep_id = f"FLS_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        symbols = sorted(panel["_symbol"].unique().tolist()) if not panel.empty else []

        if panel.empty or len(panel) < 80:
            return FalsificationAttemptReport(
                report_id=rep_id,
                hypothesis=hypothesis,
                data_source_type=epistemic,
                dataset_version=dataset_version,
                dataset_checksum_sha256=dataset_checksum,
                universe_symbols=symbols,
                date_range=date_range,
                total_aligned_rows=len(panel),
                verdict=FalsificationVerdict.REJECTED_INVALID_DATA,
                falsification_reasons=["Insufficient historical OHLCV bars acquired for chronological falsification (< 80 rows)."],
                honest_conclusion="Rejected before hypothesis testing due to unavailable or insufficient market observations.",
            )

        # 1. Target alignment & causal clause generation
        work = self._compute_targets_and_signals(panel, hypothesis)
        expected_feats = list(dict.fromkeys(hypothesis.feature_names))
        fcols = [c for c in expected_feats if c in work.columns]
        if len(fcols) < len(expected_feats):
            missing = sorted(set(expected_feats) - set(fcols))
            return FalsificationAttemptReport(
                report_id=rep_id,
                hypothesis=hypothesis,
                data_source_type=epistemic,
                dataset_version=dataset_version,
                dataset_checksum_sha256=dataset_checksum,
                universe_symbols=symbols,
                date_range=date_range,
                total_aligned_rows=0,
                verdict=FalsificationVerdict.REJECTED_INVALID_DATA,
                falsification_reasons=[f"Missing feature column(s) {missing} required by hypothesis."],
                honest_conclusion=f"Rejected cleanly because required causal features {missing} were unavailable.",
            )

        valid_mask = work[fcols].notna().all(axis=1) & work["_fwd_ret"].notna()
        valid_df = work.loc[valid_mask].copy()
        n_aligned = len(valid_df)
        if n_aligned < 80:
            return FalsificationAttemptReport(
                report_id=rep_id,
                hypothesis=hypothesis,
                data_source_type=epistemic,
                dataset_version=dataset_version,
                dataset_checksum_sha256=dataset_checksum,
                universe_symbols=symbols,
                date_range=date_range,
                total_aligned_rows=n_aligned,
                verdict=FalsificationVerdict.REJECTED_INVALID_DATA,
                falsification_reasons=[f"Only {n_aligned} aligned observations remain after warmup/horizon bounds (< 80)."],
                honest_conclusion="Insufficient valid observations after causal indicator warmup to test reliably.",
            )

        # 2. Leakage, Causality & Structural Bias Auditing
        bias_findings: List[BiasAuditFinding] = []
        audit_fn = feature_builder_for_audit or self.feature_registry.compute_market_features
        if raw_sample_df is not None:
            bias_findings.append(
                LeakageAndBiasDetector.audit_prefix_causality(audit_fn, raw_sample_df, target_columns=fcols)
            )
        bias_findings.append(
            LeakageAndBiasDetector.audit_future_target_correlation(
                valid_df, fcols, fwd_1d=valid_df["_fwd_1d"], fwd_horizon=valid_df["_fwd_ret"]
            )
        )
        bias_findings.append(LeakageAndBiasDetector.audit_feature_non_stationarity(valid_df, fcols))
        d_parts = date_range.split("..")
        start_d = pd.to_datetime(d_parts[0]).date()
        end_d = pd.to_datetime(d_parts[-1]).date()
        bias_findings.extend(
            LeakageAndBiasDetector.audit_survivorship_and_data_quality(
                symbols, start_d, end_d, quality_reports, epistemic
            )
        )

        # 3. Statistical Inference (Date-Aligned Cross-Sectional HAC OLS + Welch + Circular-Block Bootstrap)
        X_all = valid_df[fcols]
        y_bin_all = valid_df["_y_bin"].to_numpy(dtype=int)
        y_ret_all = valid_df["_fwd_ret"].to_numpy(dtype=float)
        sig_all = valid_df["_clause_signal"].to_numpy(dtype=bool)

        # Aggregate equal-weight by trading date so Newey-West HAC lag L aligns chronologically across time
        # rather than striding across distinct ticker rows sorted by (_date, _symbol).
        daily_cs = valid_df.groupby("_date", as_index=True, sort=True)[list(fcols) + ["_fwd_ret"]].mean()
        if len(daily_cs) >= max(25, len(fcols) + 5):
            ols_res = self.stats.ols_regression(
                y=daily_cs["_fwd_ret"].to_numpy(dtype=float),
                X=daily_cs[list(fcols)],
                hac_lags=max(1, hypothesis.horizon_bars),
            )
            ols_granularity = "equal_weight_daily_cross_section"
        else:
            ols_res = self.stats.ols_regression(
                y=y_ret_all,
                X=X_all,
                hac_lags=max(1, hypothesis.horizon_bars),
            )
            ols_granularity = "raw_panel_insufficient_dates"

        cond_res = self.stats.conditional_return_analysis(
            returns=y_ret_all,
            condition_mask=sig_all,
            condition_name=hypothesis.title,
        )
        boot_sig = self.stats.bootstrap_confidence_interval(
            (y_ret_all[sig_all] if int(np.sum(sig_all)) >= 5 else y_ret_all).tolist(),
            statistic_fn="mean",
            n_resamples=400,
            block_size=hypothesis.horizon_bars,
            seed=seed,
        )

        cond_p = float(cond_res.get("welch_t_test", {}).get("p_value", 1.0)) if cond_res.get("sufficient_samples") else 1.0
        ols_pvals = sorted(float(c["p_value"]) for c in ols_res.get("coefficients", [])[1:])
        best_ols_p = ols_pvals[0] if ols_pvals else 1.0
        # Within-hypothesis Holm-Bonferroni correction across feature slopes (avoid picking min before BH!)
        ols_holm_p = min(1.0, best_ols_p * max(1, len(ols_pvals)))
        # Pre-specified single primary p-value: rule Welch test when triggers >= 10, else Holm-adjusted slope test
        primary_test_name = "conditional_welch_t" if int(np.sum(sig_all)) >= 10 else "daily_hac_ols_holm"
        raw_stat_p = cond_p if int(np.sum(sig_all)) >= 10 else ols_holm_p

        # 4. Rigorous Date-Based Purged Expanding Walk-Forward Splits vs Per-Fold MajorityClassBaseline
        h_purge = hypothesis.horizon_bars + 1
        dates_seq = valid_df["_date"].to_numpy()
        unique_dates = pd.Index(dates_seq).unique().sort_values()
        train_min_dates = max(30, int(len(unique_dates) * 0.42))
        wf_splits = ChronologicalSplitter.purged_date_walk_forward_splits(
            dates=dates_seq,
            n_folds=n_folds,
            train_min_dates=train_min_dates,
            purge_dates=h_purge,
        )
        if not wf_splits:
            if len(unique_dates) >= h_purge + 25:
                d_tr_end = max(15, int(len(unique_dates) * 0.50))
                d_te_start = min(len(unique_dates) - 5, d_tr_end + h_purge)
                date_idx = pd.Index(dates_seq)
                tr_mask = date_idx.isin(unique_dates[:d_tr_end])
                te_mask = date_idx.isin(unique_dates[d_te_start:])
                wf_splits = [(np.flatnonzero(tr_mask), np.flatnonzero(te_mask))]
            else:
                tr_sl, va_sl, te_sl = ChronologicalSplitter.train_val_test_split(n_aligned, 0.50, 0.15, purge_gap=h_purge)
                wf_splits = [(np.arange(tr_sl.start, tr_sl.stop), np.arange(va_sl.start, te_sl.stop))]

        wf_results: List[WalkForwardFoldResult] = []
        oos_probs_all: List[np.ndarray] = []
        oos_base_all: List[np.ndarray] = []
        oos_y_bin_all: List[np.ndarray] = []
        oos_y_ret_all: List[np.ndarray] = []
        oos_sig_all: List[np.ndarray] = []
        oos_indices_all: List[np.ndarray] = []
        train_aucs: List[float] = []
        oos_aucs: List[float] = []

        for f_idx, (tr_idx, te_idx) in enumerate(wf_splits, start=1):
            X_tr = X_all.iloc[tr_idx]
            y_tr = pd.Series(y_bin_all[tr_idx], index=X_tr.index)
            X_te = X_all.iloc[te_idx]
            y_te = y_bin_all[te_idx]
            yr_te = y_ret_all[te_idx]
            sig_te = sig_all[te_idx]

            base_mdl = MajorityClassBaseline(seed=seed)
            cand_mdl = _instantiate_model(hypothesis.model_family, seed=seed)
            base_mdl.fit(X_tr, y_tr)
            cand_mdl.fit(X_tr, y_tr)

            # Evaluate in-sample train AUC strictly for overfitting collapse diagnostics
            tr_pred = cand_mdl.predict_raw(X_tr)
            tr_auc = float(ModelEvaluator.classification_metrics(y_tr.to_numpy(), tr_pred).get("roc_auc", 0.5))
            train_aucs.append(tr_auc)

            raw_te = cand_mdl.predict_raw(X_te)
            base_te = base_mdl.predict_raw(X_te)

            # Date-purged chronological Platt calibration: fit on first calibration slice,
            # purge `horizon_bars` unique dates, and evaluate strictly on post-purge remainder.
            te_date_idx = pd.Index(valid_df["_date"].iloc[te_idx])
            te_fold_dates = te_date_idx.unique().sort_values()
            if len(te_fold_dates) >= 20 + hypothesis.horizon_bars and len(X_te) >= 40:
                cal_d_end = max(8, (len(te_fold_dates) - hypothesis.horizon_bars) // 2)
                eval_d_start = cal_d_end + hypothesis.horizon_bars
                cal_mask = np.asarray(te_date_idx.isin(te_fold_dates[:cal_d_end]), dtype=bool)
                eval_mask = np.asarray(te_date_idx.isin(te_fold_dates[eval_d_start:]), dtype=bool)
                if int(np.sum(cal_mask)) >= 15 and int(np.sum(eval_mask)) >= 15:
                    cal = PlattProbabilityCalibrator().fit(raw_te[cal_mask], y_te[cal_mask])
                    eval_idx_local = te_idx[eval_mask]
                    eval_probs = cal.transform(raw_te[eval_mask])
                    eval_base = base_te[eval_mask]
                    eval_yb = y_te[eval_mask]
                    eval_yr = yr_te[eval_mask]
                    eval_sig = sig_te[eval_mask]
                else:
                    eval_idx_local = te_idx
                    eval_probs = raw_te
                    eval_base = base_te
                    eval_yb = y_te
                    eval_yr = yr_te
                    eval_sig = sig_te
            else:
                eval_idx_local = te_idx
                eval_probs = raw_te
                eval_base = base_te
                eval_yb = y_te
                eval_yr = yr_te
                eval_sig = sig_te

            m_cand = ModelEvaluator.classification_metrics(eval_yb, eval_probs)
            m_base = ModelEvaluator.classification_metrics(eval_yb, eval_base)
            c_auc = float(m_cand.get("roc_auc", 0.5))
            oos_aucs.append(c_auc)

            fold_df = valid_df.iloc[eval_idx_local]
            cost_fold = self._compute_cost_tiers(fold_df, eval_sig, hypothesis.direction, hypothesis.horizon_bars)
            net_fold_mean = cost_fold.tiers[1].net_mean_trade_return_pct if len(cost_fold.tiers) > 1 else 0.0
            gross_fold_mean = cost_fold.tiers[0].gross_mean_trade_return_pct if cost_fold.tiers else 0.0
            n_fold_trades = cost_fold.tiers[1].n_trades if len(cost_fold.tiers) > 1 else 0
            bh_fold = cost_fold.tiers[0].benchmark_buy_hold_pct if cost_fold.tiers else 0.0

            wf_results.append(
                WalkForwardFoldResult(
                    fold_index=f_idx,
                    train_start=str(pd.to_datetime(valid_df["_date"].iloc[tr_idx[0]]).date()),
                    train_end=str(pd.to_datetime(valid_df["_date"].iloc[tr_idx[-1]]).date()),
                    test_start=str(pd.to_datetime(valid_df["_date"].iloc[eval_idx_local[0]]).date()),
                    test_end=str(pd.to_datetime(valid_df["_date"].iloc[eval_idx_local[-1]]).date()),
                    purge_gap_bars=h_purge,
                    n_train=len(X_tr),
                    n_test=len(eval_yb),
                    candidate_roc_auc=round(c_auc, 4),
                    baseline_roc_auc=round(float(m_base.get("roc_auc", 0.5)), 4),
                    candidate_log_loss=round(float(m_cand.get("log_loss", 0.693)), 4),
                    baseline_log_loss=round(float(m_base.get("log_loss", 0.693)), 4),
                    candidate_brier=round(float(m_cand.get("brier_score", 0.25)), 4),
                    baseline_brier=round(float(m_base.get("brier_score", 0.25)), 4),
                    signal_trades=n_fold_trades,
                    mean_gross_return_pct=round(gross_fold_mean, 4),
                    mean_net_return_after_cost_pct=round(net_fold_mean, 4),
                    buy_hold_return_pct=round(bh_fold, 2),
                    beat_baseline_log_loss=float(m_cand.get("log_loss", 1.0)) < float(m_base.get("log_loss", 1.0)),
                    beat_zero_after_costs=(n_fold_trades > 0 and net_fold_mean > 0.0),
                )
            )
            oos_probs_all.append(eval_probs)
            oos_base_all.append(eval_base)
            oos_y_bin_all.append(eval_yb)
            oos_y_ret_all.append(eval_yr)
            oos_sig_all.append(eval_sig)
            oos_indices_all.append(eval_idx_local)

        probs_cat = np.concatenate(oos_probs_all)
        base_probs_cat = np.concatenate(oos_base_all)
        yb_cat = np.concatenate(oos_y_bin_all)
        yr_cat = np.concatenate(oos_y_ret_all)
        sig_cat = np.concatenate(oos_sig_all)
        oos_df = valid_df.iloc[np.concatenate(oos_indices_all)]

        # Combined OOS Model vs Expanding Per-Fold MajorityClass Baseline metrics
        agg_cand = ModelEvaluator.classification_metrics(yb_cat, probs_cat)
        agg_base = ModelEvaluator.classification_metrics(yb_cat, base_probs_cat)

        mean_tr_auc = float(np.mean(train_aucs)) if train_aucs else 0.5
        mean_oos_auc = float(agg_cand.get("roc_auc", 0.5))
        bias_findings.append(LeakageAndBiasDetector.audit_overfitting_gap(mean_tr_auc, mean_oos_auc))

        # 5. Global OOS Transaction Cost Stress & Placebo Null Test
        cost_check = self._compute_cost_tiers(oos_df, sig_cat, hypothesis.direction, hypothesis.horizon_bars)
        n_oos_trades = cost_check.tiers[1].n_trades if len(cost_check.tiers) > 1 else 0
        bias_findings.append(LeakageAndBiasDetector.audit_sample_power(len(yb_cat), hypothesis.horizon_bars, n_oos_trades))

        placebo = self._run_placebo_test(
            y_bin_oos=yb_cat,
            y_ret_oos=yr_cat,
            probs_oos=probs_cat,
            sig_mask_oos=sig_cat,
            horizon_bars=hypothesis.horizon_bars,
            seed=seed,
            n_perm=n_permutations,
        )

        # 6. Verdict Synthesis (Adversarial Disproof First — Separating Rule-Signal vs ML Classifier Evidence)
        critical_leak = any(b.detected and b.severity == "CRITICAL" for b in bias_findings)
        folds_beating_ll = sum(1 for f in wf_results if f.beat_baseline_log_loss)
        folds_beating_net = sum(1 for f in wf_results if f.beat_zero_after_costs)
        agg_ll_better = float(agg_cand.get("log_loss", 1.0)) < float(agg_base.get("log_loss", 1.0))

        reasons: List[str] = []
        supports: List[str] = []

        if critical_leak:
            reasons.append("CRITICAL look-ahead or target leakage detected by causal auditing.")
        if not agg_ll_better or folds_beating_ll < (len(wf_results) / 2.0):
            reasons.append(
                f"ML classifier failed OOS baseline Log Loss ({agg_cand.get('log_loss', 0):.4f} vs expanding baseline {agg_base.get('log_loss', 0):.4f}; "
                f"beat baseline in {folds_beating_ll}/{len(wf_results)} folds)."
            )
        else:
            supports.append(
                f"ML classifier beat expanding baseline Log Loss ({agg_cand.get('log_loss', 0):.4f} < {agg_base.get('log_loss', 0):.4f}) across {folds_beating_ll}/{len(wf_results)} folds."
            )

        if not placebo.rejected_null_at_alpha:
            reasons.append(
                f"Failed block-permutation placebo null test (AUC p={placebo.empirical_auc_p_value:.4f}, spread p={placebo.empirical_spread_p_value:.4f} >= 0.05)."
            )
        else:
            supports.append(
                f"Survived {placebo.permutations} block permutations (AUC p={placebo.empirical_auc_p_value:.4f}, spread p={placebo.empirical_spread_p_value:.4f})."
            )

        if not cost_check.passed_baseline_friction:
            reasons.append(f"Rule signal eroded by realistic NSE costs: {cost_check.verdict_note}")
        else:
            supports.append(
                f"Rule signal net expectancy +{cost_check.tiers[1].net_mean_trade_return_pct:.3f}%/trade after 1.0x statutory charges + 5 bps slippage ({n_oos_trades} trades)."
            )

        power_finding = next((b for b in bias_findings if b.check_name == "effective_sample_power"), None)
        underpowered = bool(power_finding and power_finding.detected)
        if underpowered:
            reasons.append("Effective independent OOS trade count is statistically underpowered.")

        if epistemic == EpistemicStatus.SAMPLE_SYNTHETIC_DATA:
            reasons.append("Executed on SAMPLE_SYNTHETIC_DATA; ineligible as real Indian equity market evidence.")

        # Independent track verdicts so ML model failure never masks positive rule expectancy (or vice versa)
        ml_beats = agg_ll_better and (folds_beating_ll >= (len(wf_results) / 2.0)) and (placebo.empirical_auc_p_value < 0.05)
        ml_classifier_verdict = (
            "REJECTED_LEAKAGE"
            if critical_leak
            else ("BEATS_BASELINE" if ml_beats else "FAILS_BASELINE")
        )
        if critical_leak:
            rule_signal_verdict = "REJECTED_LEAKAGE"
        elif epistemic == EpistemicStatus.SAMPLE_SYNTHETIC_DATA:
            rule_signal_verdict = "SYNTHETIC_NON_EVIDENCE"
        elif underpowered:
            rule_signal_verdict = "UNDERPOWERED"
        elif cost_check.passed_baseline_friction and placebo.empirical_spread_p_value < 0.05:
            rule_signal_verdict = "PASS_NET_EXPECTANCY"
        elif cost_check.passed_baseline_friction:
            rule_signal_verdict = "POSITIVE_UNCONFIRMED_BY_PLACEBO"
        else:
            rule_signal_verdict = "FAIL_COSTS_OR_NO_EDGE"

        if critical_leak or (len(reasons) >= 2) or (not agg_ll_better and not cost_check.passed_baseline_friction):
            verdict = FalsificationVerdict.FALSIFIED
        elif underpowered or epistemic == EpistemicStatus.SAMPLE_SYNTHETIC_DATA or reasons:
            verdict = (
                FalsificationVerdict.INCONCLUSIVE
                if (len(supports) >= 2 and not critical_leak)
                else FalsificationVerdict.FALSIFIED
            )
        else:
            verdict = FalsificationVerdict.SURVIVED_PROVISIONAL

        limitations = [
            "Universe survivorship caveat: active large-cap NSE feeds omit delisted/merged historical constituents.",
            f"Overlapping {hypothesis.horizon_bars}-bar return autocorrelation mitigated via daily-aggregated Newey-West HAC, block bootstrap, and date purge gap={h_purge} trading days.",
        ]
        if len(symbols) < 20:
            limitations.append(
                f"Small-universe breadth limitation: N={len(symbols)} active stocks cannot refute broad cross-sectional market anomalies."
            )
        if epistemic == EpistemicStatus.SAMPLE_SYNTHETIC_DATA:
            limitations.insert(0, "SAMPLE_SYNTHETIC_DATA run: random-walk/simulated bars prove pipeline rigor ONLY, never market edge.")

        conclusion = (
            f"FALSIFIED ({hypothesis.title}) [Rule={rule_signal_verdict} | ML={ml_classifier_verdict}]: "
            f"Disproved under out-of-sample scrutiny — " + " | ".join(reasons)
            if verdict == FalsificationVerdict.FALSIFIED
            else (
                f"INCONCLUSIVE ({hypothesis.title}) [Rule={rule_signal_verdict} | ML={ml_classifier_verdict}]: "
                f"Cannot confirm genuine edge — " + " | ".join(reasons)
                if verdict == FalsificationVerdict.INCONCLUSIVE
                else (
                    f"SURVIVED PROVISIONAL ({hypothesis.title}) [Rule={rule_signal_verdict} | ML={ml_classifier_verdict}]: "
                    f"Passed causality, OOS Log Loss ({folds_beating_ll}/{len(wf_results)} folds), "
                    f"placebo null, and NSE statutory cost checks. Subject to survivorship caveats; not proof of future returns."
                )
            )
        )

        # Log into immutable ExperimentTracker
        try:
            self.tracker.record_experiment(
                experiment_name=f"FALSIFY_{hypothesis.hypothesis_id}",
                research_hypothesis=hypothesis.spec.research_question,
                dataset_version=dataset_version,
                feature_version=FEATURE_VERSION,
                model_version=f"{hypothesis.model_family}_{verdict.value}",
                training_period=wf_results[0].train_start + ".." + wf_results[-1].train_end if wf_results else date_range,
                validation_period=wf_results[0].test_start + ".." + wf_results[-1].test_end if wf_results else date_range,
                test_period=f"{len(wf_results)}_purged_folds",
                random_seed=seed,
                configuration={"hypothesis": hypothesis.model_dump(), "horizon_bars": hypothesis.horizon_bars},
                metrics={
                    "verdict": verdict.value,
                    "oos_roc_auc": round(mean_oos_auc, 4),
                    "oos_log_loss": float(agg_cand.get("log_loss", 0.693)),
                    "baseline_log_loss": float(agg_base.get("log_loss", 0.693)),
                    "raw_stat_p": round(raw_stat_p, 6),
                    "placebo_auc_p": placebo.empirical_auc_p_value,
                    "net_trade_ret_pct": cost_check.tiers[1].net_mean_trade_return_pct if len(cost_check.tiers) > 1 else 0.0,
                },
                results_summary=conclusion,
                limitations=limitations,
                epistemic_status=epistemic,
            )
        except Exception as exc:
            logger.debug("Experiment log notice during FALSIFY: %s", exc)

        return FalsificationAttemptReport(
            report_id=rep_id,
            hypothesis=hypothesis,
            data_source_type=epistemic,
            dataset_version=dataset_version,
            dataset_checksum_sha256=dataset_checksum,
            universe_symbols=symbols,
            date_range=date_range,
            total_aligned_rows=n_aligned,
            verdict=verdict,
            rule_signal_verdict=rule_signal_verdict,
            ml_classifier_verdict=ml_classifier_verdict,
            falsification_reasons=reasons,
            supporting_signals=supports,
            bias_findings=bias_findings,
            critical_leakage_detected=critical_leak,
            statistical_summary={
                "primary_test": primary_test_name,
                "raw_p_value": round(raw_stat_p, 6),
                "conditional_welch_p": round(cond_p, 6),
                "ols_min_raw_p": round(best_ols_p, 6),
                "ols_holm_adjusted_p": round(ols_holm_p, 6),
                "ols_granularity": ols_granularity,
                "hedges_g": cond_res.get("hedges_g", 0.0),
                "bootstrap_95_ci": [boot_sig.get("ci_low", 0.0), boot_sig.get("ci_high", 0.0)],
                "hac_ols_r2": ols_res.get("r2", 0.0),
                "signal_trigger_count": int(np.sum(sig_all)),
                "oos_folds_beating_net": folds_beating_net,
            },
            baseline_comparison={
                "candidate_roc_auc": round(mean_oos_auc, 4),
                "baseline_roc_auc": round(float(agg_base.get("roc_auc", 0.5)), 4),
                "candidate_log_loss": round(float(agg_cand.get("log_loss", 0.693)), 4),
                "baseline_log_loss": round(float(agg_base.get("log_loss", 0.693)), 4),
                "candidate_brier": round(float(agg_cand.get("brier_score", 0.25)), 4),
                "baseline_brier": round(float(agg_base.get("brier_score", 0.25)), 4),
                "oos_eval_rows": len(yb_cat),
            },
            walk_forward_folds=wf_results,
            cost_sensitivity=cost_check,
            placebo_test=placebo,
            reproducibility=ReproducibilityManifest(
                git_commit_hash=_get_git_commit_hash(),
                random_seed=seed,
                feature_version=FEATURE_VERSION,
                feature_catalog_hash=self.feature_registry.version_hash(),
                python_version=platform.python_version(),
                code_modules_audited=sorted(fcols),
            ),
            limitations=limitations,
            honest_conclusion=conclusion,
        )

    def run_autonomous_batch(
        self,
        symbols: Optional[Sequence[str]] = None,
        days: int = 365,
        horizon_bars: int = 5,
        use_mock: bool = False,
        seed: int = 42,
        n_folds: int = 4,
        n_permutations: int = 50,
        custom_hypotheses: Optional[List[GeneratedHypothesis]] = None,
        max_hypotheses: Optional[int] = None,
        persist: bool = True,
        time_budget_seconds: float = 120.0,
    ) -> FalsifyBatchReport:
        """Executes end-to-end autonomous scientific generation, falsification, FDR correction, and reporting."""
        t0 = time.monotonic()
        batch_id = f"FLSBATCH_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        target_syms = list(symbols or self.DEFAULT_UNIVERSE)

        panel, epistemic, quality_reports, ds_ver, ds_sha, raw_sample, d_range = self._acquire_panel(
            symbols=target_syms,
            days=days,
            use_mock=use_mock,
            seed=seed,
            require_benchmark=True,
        )
        hypotheses = self.generator.generate(
            universe_symbols=target_syms,
            measurement_period=d_range or f"{days}d",
            horizon_bars=horizon_bars,
            seed=seed,
            include_custom=custom_hypotheses,
            max_hypotheses=max_hypotheses,
        )

        reports: List[FalsificationAttemptReport] = []
        for hyp in hypotheses:
            if (time.monotonic() - t0) > time_budget_seconds and reports:
                logger.warning("FALSIFY time budget (%.1fs) reached after %d hypotheses.", time_budget_seconds, len(reports))
                break
            rep = self.falsify_single(
                hypothesis=hyp,
                panel=panel,
                epistemic=epistemic,
                quality_reports=quality_reports,
                dataset_version=ds_ver,
                dataset_checksum=ds_sha,
                date_range=d_range,
                raw_sample_df=raw_sample,
                seed=seed,
                n_folds=n_folds,
                n_permutations=n_permutations,
            )
            reports.append(rep)

        # Cross-hypothesis Benjamini-Hochberg FDR correction to defeat p-hacking
        raw_pvals = [float(r.statistical_summary.get("raw_p_value", 1.0)) for r in reports]
        mt_summary: Dict[str, Any] = {"hypotheses_tested": len(reports), "method": "benjamini_hochberg", "alpha": 0.05}
        if raw_pvals:
            fdr = self.stats.multiple_testing_correction(raw_pvals, method="benjamini_hochberg", alpha=0.05)
            adj_list = fdr.get("adjusted_p_values", raw_pvals)
            rej_list = fdr.get("rejected", [False] * len(reports))
            mt_summary["adjusted_p_values"] = adj_list
            mt_summary["fdr_rejected_count"] = int(sum(1 for x in rej_list if x))

            for r, adj_p, is_sig in zip(reports, adj_list, rej_list, strict=True):
                r.statistical_summary["bh_fdr_adjusted_p"] = round(float(adj_p), 6)
                r.statistical_summary["bh_fdr_significant"] = bool(is_sig)
                if r.verdict == FalsificationVerdict.SURVIVED_PROVISIONAL and not bool(is_sig):
                    r.verdict = FalsificationVerdict.FALSIFIED
                    msg = f"Failed cross-hypothesis Benjamini-Hochberg FDR correction (adj_p={adj_p:.4f} >= 0.05 across {len(reports)} tested hypotheses)."
                    r.falsification_reasons.append(msg)
                    r.honest_conclusion = f"FALSIFIED ({r.hypothesis.title}): Eliminated after multiple-hypothesis FDR control ({msg})."

        f_cnt = sum(1 for r in reports if r.verdict == FalsificationVerdict.FALSIFIED)
        i_cnt = sum(1 for r in reports if r.verdict == FalsificationVerdict.INCONCLUSIVE)
        s_cnt = sum(1 for r in reports if r.verdict == FalsificationVerdict.SURVIVED_PROVISIONAL)
        rej_cnt = sum(1 for r in reports if r.verdict == FalsificationVerdict.REJECTED_INVALID_DATA)
        crit_cnt = sum(1 for r in reports for b in r.bias_findings if b.detected and b.severity == "CRITICAL")

        if rej_cnt == len(reports):
            exec_sum = (
                f"Batch {batch_id} could not acquire sufficient valid OHLCV data for [{', '.join(target_syms)}] "
                f"under provider mode '{epistemic.value}'. Zero hypotheses validated."
            )
        else:
            exec_sum = (
                f"Evaluated {len(reports)} quantitative hypotheses over {d_range} ({epistemic.value}): "
                f"{f_cnt} FALSIFIED, {i_cnt} INCONCLUSIVE, {s_cnt} SURVIVED_PROVISIONAL "
                f"(multiple-testing FDR significant: {mt_summary.get('fdr_rejected_count', 0)}/{len(reports)}, "
                f"critical leakage flags: {crit_cnt})."
            )

        from .reporter import render_batch_markdown_report

        batch = FalsifyBatchReport(
            batch_id=batch_id,
            data_source_type=epistemic,
            universe_symbols=target_syms,
            date_range=d_range or f"{days}d",
            seed=seed,
            total_generated=len(reports),
            falsified_count=f_cnt,
            inconclusive_count=i_cnt,
            survived_provisional_count=s_cnt,
            rejected_invalid_data_count=rej_cnt,
            critical_bias_count=crit_cnt,
            multiple_testing_summary=mt_summary,
            reports=reports,
            honest_executive_summary=exec_sum,
        )
        batch.markdown_report = render_batch_markdown_report(batch)

        if persist and self.data_pipeline.metadata_store and hasattr(self.data_pipeline.metadata_store, "save_falsify_report"):
            try:
                self.data_pipeline.metadata_store.save_falsify_report(batch)
            except Exception as exc:
                logger.warning("Could not persist falsify report %s: %s", batch_id, exc)

        return batch

    def probe_synthetic_leakage_detection(self, seed: int = 42) -> Dict[str, Any]:
        """Injects deliberate look-ahead features (.bfill + shifted future close) to prove the detector catches leakage."""
        bars = MockMarketDataSource(seed=seed).get_historical_bars("RELIANCE.NS", limit=180)
        df = pd.DataFrame([b.model_dump() for b in bars]).set_index("timestamp")

        def _leaky_builder(raw_df: pd.DataFrame) -> pd.DataFrame:
            out = self.feature_registry.compute_market_features(raw_df)
            # Inject TWO deliberate bugs: future-close shift and global min-max normalization
            c = raw_df["close"].astype(float)
            out["leaky_future_ret"] = (c.shift(-1) / c) - 1.0
            out["leaky_global_z"] = (c - c.mean()) / max(1e-9, float(c.std()))
            return out

        f1 = LeakageAndBiasDetector.audit_prefix_causality(
            _leaky_builder,
            df,
            target_columns=["leaky_future_ret", "leaky_global_z", "ret_1"],
        )
        f2 = LeakageAndBiasDetector.audit_prefix_causality(
            self.feature_registry.compute_market_features,
            df,
            target_columns=["ret_1", "ret_5", "ret_20", "realized_vol_20", "rsi_14", "amihud_illiq_20"],
        )
        leaky_df = _leaky_builder(df)
        corr_probe = LeakageAndBiasDetector.audit_future_target_correlation(
            leaky_df,
            ["leaky_future_ret", "ret_1"],
            fwd_1d=(df["close"].shift(-1) / df["close"]) - 1.0,
            fwd_horizon=(df["close"].shift(-5) / df["close"]) - 1.0,
        )
        return {
            "canary_passed": bool(f1.detected and corr_probe.detected and not f2.detected),
            "leaky_prefix_probe": f1.model_dump(),
            "leaky_target_corr_probe": corr_probe.model_dump(),
            "production_pipeline_clean": not f2.detected,
            "production_causality_check": f2.model_dump(),
        }
