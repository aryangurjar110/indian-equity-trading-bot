"""Autonomous Quantitative Hypothesis Generator for Indian Equities."""

from __future__ import annotations

from typing import List, Optional, Sequence

from ..core.schemas import HypothesisSpec
from .contracts import ConditionClause, GeneratedHypothesis


class HypothesisGenerator:
    """Generates explicit, falsifiable Indian equity quantitative hypotheses grounded in causal features."""

    def generate(
        self,
        universe_symbols: Sequence[str],
        measurement_period: str = "lookback_window",
        horizon_bars: int = 5,
        seed: int = 42,
        include_custom: Optional[List[GeneratedHypothesis]] = None,
        max_hypotheses: Optional[int] = None,
    ) -> List[GeneratedHypothesis]:
        """Generates a structured battery of orthogonal directional, reversion, volatility, and liquidity hypotheses."""
        uni_desc = ", ".join(universe_symbols) if universe_symbols else "NSE Large-Cap Panel"
        h_label = f"{horizon_bars}-bar"

        candidates: List[GeneratedHypothesis] = [
            GeneratedHypothesis(
                hypothesis_id="HYP_FALSIFY_01_MOMENTUM_20D",
                title="20-Day Cross-Time Momentum Continuation",
                category="momentum",
                spec=HypothesisSpec(
                    research_question=f"Does positive 20-day price momentum predict {h_label} positive returns in [{uni_desc}] beyond MajorityClassBaseline and net of NSE costs?",
                    null_hypothesis="20-day momentum carries zero out-of-sample predictive lift or fails net of statutory NSE charges.",
                    alternative_hypothesis="Top-half causal trailing ret_20 outperforms baseline Log Loss and achieves positive net expectancy after costs.",
                    dataset_definition=uni_desc,
                    measurement_period=measurement_period,
                    feature_definitions=["ret_20", "ret_5", "drawdown_20", "realized_vol_20"],
                    statistical_method="Newey-West HAC OLS + Welch t + Circular-Block Bootstrap + BH FDR + Purged Walk-Forward",
                ),
                feature_names=["ret_20", "ret_5", "drawdown_20", "realized_vol_20"],
                signal_conditions=[
                    ConditionClause(
                        feature="ret_20",
                        operator="gt_expanding_median",
                        description="Trailing 20-day return exceeds strictly causal expanding historical median.",
                    ),
                    ConditionClause(
                        feature="ret_5",
                        operator=">",
                        threshold=0.0,
                        description="Short-term 5-day drift remains positive.",
                    ),
                ],
                horizon_bars=horizon_bars,
                direction="LONG",
                model_family="logistic_regression",
                holding_threshold_prob=0.50,
            ),
            GeneratedHypothesis(
                hypothesis_id="HYP_FALSIFY_02_RSI_MEAN_REVERSION",
                title="Short-Horizon Oversold RSI(14) Mean Reversion",
                category="mean_reversion",
                spec=HypothesisSpec(
                    research_question=f"Do oversold pullbacks (RSI-14 < 38) rebound over the next {h_label} horizon after NSE brokerage, STT, stamp & slippage?",
                    null_hypothesis="Oversold RSI-14 pullbacks show no genuine OOS rebound edge above base rate after transaction friction.",
                    alternative_hypothesis="Oversold entries beat MajorityClassBaseline out of sample and yield net positive return across folds.",
                    dataset_definition=uni_desc,
                    measurement_period=measurement_period,
                    feature_definitions=["rsi_14", "ret_1", "ret_5", "drawdown_20"],
                    statistical_method="Newey-West HAC OLS + Welch t + Target Permutation Placebo + BH FDR",
                ),
                feature_names=["rsi_14", "ret_1", "ret_5", "drawdown_20"],
                signal_conditions=[
                    ConditionClause(
                        feature="rsi_14",
                        operator="<",
                        threshold=38.0,
                        description="Causal Wilder RSI(14) < 38 indicating short-term selling exhaustion.",
                    ),
                ],
                horizon_bars=horizon_bars,
                direction="LONG",
                model_family="logistic_regression",
                holding_threshold_prob=0.50,
            ),
            GeneratedHypothesis(
                hypothesis_id="HYP_FALSIFY_03_LOW_VOL_ANOMALY",
                title="Low-Volatility Defensive Risk-Adjusted Outperformance",
                category="volatility_clustering",
                spec=HypothesisSpec(
                    research_question=f"Does lower causal realized & Garman-Klass volatility predict superior {h_label} directional stability vs high-volatility regimes?",
                    null_hypothesis="Volatility conditioning adds zero OOS classification skill or positive net-of-cost return vs baseline.",
                    alternative_hypothesis="Lower-volatility episodes achieve statistically superior OOS Log Loss and positive net expectancy.",
                    dataset_definition=uni_desc,
                    measurement_period=measurement_period,
                    feature_definitions=["realized_vol_20", "parkinson_vol_20", "garman_klass_vol_20", "ret_5"],
                    statistical_method="Newey-West HAC OLS + Block Bootstrap CI + Purged Walk-Forward",
                ),
                feature_names=["realized_vol_20", "parkinson_vol_20", "garman_klass_vol_20", "ret_5"],
                signal_conditions=[
                    ConditionClause(
                        feature="realized_vol_20",
                        operator="lt_expanding_p25",
                        description="Trailing 20-day realized volatility below causal expanding 25th percentile.",
                    ),
                ],
                horizon_bars=horizon_bars,
                direction="LONG",
                model_family="random_forest",
                holding_threshold_prob=0.50,
            ),
            GeneratedHypothesis(
                hypothesis_id="HYP_FALSIFY_04_AMIHUD_ILLIQUIDITY",
                title="Amihud Rupee Illiquidity Rebound Hypothesis",
                category="liquidity_illiquidity",
                spec=HypothesisSpec(
                    research_question=f"Does elevated causal Amihud illiquidity forecast positive {h_label} compensation in Indian large-cap equities after impact costs?",
                    null_hypothesis="Amihud illiquidity offers no genuine compensation net of realistic slippage and statutory fees.",
                    alternative_hypothesis="High trailing Amihud illiquidity predicts positive OOS excess returns surviving 10-20 bps slippage.",
                    dataset_definition=uni_desc,
                    measurement_period=measurement_period,
                    feature_definitions=["amihud_illiq_20", "volume_z_20", "ret_1", "realized_vol_20"],
                    statistical_method="Newey-West HAC OLS + Slippage/Fee Stress + Cross-Hypothesis BH FDR",
                ),
                feature_names=["amihud_illiq_20", "volume_z_20", "ret_1", "realized_vol_20"],
                signal_conditions=[
                    ConditionClause(
                        feature="amihud_illiq_20",
                        operator="gt_expanding_p75",
                        description="Trailing 20d Amihud illiquidity above causal expanding 75th percentile.",
                    ),
                ],
                horizon_bars=horizon_bars,
                direction="LONG",
                model_family="logistic_regression",
                holding_threshold_prob=0.50,
            ),
            GeneratedHypothesis(
                hypothesis_id="HYP_FALSIFY_05_NIFTY_REL_STRENGTH",
                title="Nifty-50 (^NSEI) Relative Strength Persistence",
                category="relative_strength_beta",
                spec=HypothesisSpec(
                    research_question=f"Do equities exhibiting positive 20-day relative strength vs ^NSEI persist over {h_label} horizons after transaction charges?",
                    null_hypothesis="Outperformance vs ^NSEI reverses or disappears out of sample once adjusted for base rate and fees.",
                    alternative_hypothesis="Positive causal relative_strength_20 yields OOS Log Loss reduction and positive net return.",
                    dataset_definition=f"{uni_desc} (vs ^NSEI)",
                    measurement_period=measurement_period,
                    feature_definitions=["relative_strength_20", "rolling_beta_60", "index_ret_20", "ret_20"],
                    statistical_method="Market-Relative HAC OLS + Purged Walk-Forward + Permutation Null",
                ),
                feature_names=["relative_strength_20", "rolling_beta_60", "index_ret_20", "ret_20"],
                signal_conditions=[
                    ConditionClause(
                        feature="relative_strength_20",
                        operator=">",
                        threshold=0.01,
                        description="Stock outperforms Nifty 50 by > 1.0% over trailing 20 trading days.",
                    ),
                ],
                horizon_bars=horizon_bars,
                direction="LONG",
                model_family="gradient_boosting",
                holding_threshold_prob=0.50,
                requires_benchmark=True,
            ),
            GeneratedHypothesis(
                hypothesis_id="HYP_FALSIFY_06_VOLUME_SURGE_BREAKOUT",
                title="Institutional Volume Surge (+1.5 SD) Continuation",
                category="volume_breakout",
                spec=HypothesisSpec(
                    research_question=f"Do abnormal positive volume surges (volume_z_20 > 1.5 with ret_1 > 0) sustain positive {h_label} returns after costs?",
                    null_hypothesis="Volume breakout signals fail out of sample or suffer instant mean reversion net of brokerage/STT.",
                    alternative_hypothesis="Volume-confirmed breakouts outperform random permutations and baseline across purged folds.",
                    dataset_definition=uni_desc,
                    measurement_period=measurement_period,
                    feature_definitions=["volume_z_20", "ret_1", "ret_5", "atr_14"],
                    statistical_method="Bootstrap CI + Permutation Placebo + Fee Sensitivity",
                ),
                feature_names=["volume_z_20", "ret_1", "ret_5", "atr_14"],
                signal_conditions=[
                    ConditionClause(
                        feature="volume_z_20",
                        operator=">",
                        threshold=1.5,
                        description="Daily volume exceeds 20d mean by > 1.5 std dev.",
                    ),
                    ConditionClause(
                        feature="ret_1",
                        operator=">",
                        threshold=0.0,
                        description="Positive closing candle confirmation.",
                    ),
                ],
                horizon_bars=horizon_bars,
                direction="LONG",
                model_family="logistic_regression",
                holding_threshold_prob=0.50,
            ),
        ]

        if include_custom:
            candidates = list(include_custom) + candidates

        if max_hypotheses is not None and max_hypotheses > 0:
            return candidates[:max_hypotheses]
        return candidates
