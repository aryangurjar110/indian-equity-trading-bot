"""Flagship Study: Market Regime Detection and Statistical Feature Stability in Indian Equities.

Investigates five empirical questions strictly without look-ahead leakage:
1. Are market regimes statistically distinguishable (volatility & conditional returns)?
2. Do quantitative features remain stable across distinct market periods and regimes (PSI, KS, Spearman IC)?
3. Does model predictive performance deteriorate under market regime shifts?
4. Are results robust across different chronological walk-forward validation windows (3 vs 5 folds)?
5. Do simple baselines (MajorityClass, L2 Logistic) perform similarly to tree ensembles (RF, GBDT)?

Uses live historical NSE data via yfinance when reachable (--offline-synthetic forces seeded synthetic panels).
Never fabricates data: source provenance is explicitly marked OBSERVED_MARKET_DATA or SAMPLE_SYNTHETIC_DATA.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT / "src"), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from apexquant.core.schemas import EpistemicStatus
from apexquant.data.validation.auditor import audit_ohlcv_dataframe
from apexquant.features import FeatureRegistry
from apexquant.research.validation import ChronologicalSplitter
from indian_equity_agent.backtest import BacktestEngine, BacktestResearchSuite
from indian_equity_agent.core.models import Bar
from indian_equity_agent.market_data.calendar import IST
from indian_equity_agent.market_data.yfinance_source import YFinanceSource
from indian_equity_agent.models import (
    GradientBoostedClassifier,
    LogisticRegressionModel,
    MajorityClassBaseline,
    PlattProbabilityCalibrator,
    RandomForestStumpsClassifier,
)
from indian_equity_agent.models.evaluation import ModelEvaluator
from indian_equity_agent.regimes import MarketRegimeEngine
from indian_equity_agent.research.statistics import StatisticalResearchEngine
from indian_equity_agent.strategies.trend_following import TrendFollowingStrategy


def _try_fetch_observed_universe(
    symbols: List[str],
    benchmark: str,
    start_date: str,
    end_date: str,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, str, List[str]]:
    """Attempts real historical download via YFinanceSource without fabricating data on error."""
    src = YFinanceSource(cache_ttl_seconds=0)
    s_dt = IST.localize(datetime.strptime(start_date, "%Y-%m-%d"))
    e_dt = IST.localize(datetime.strptime(end_date, "%Y-%m-%d"))
    warnings: List[str] = []

    bm_bars = src.get_historical_bars(benchmark, start_date=s_dt, end_date=e_dt, interval="1d")
    if len(bm_bars) < 250:
        return {}, pd.DataFrame(), "UNAVAILABLE", [f"Benchmark {benchmark} returned < 250 bars ({len(bm_bars)})."]

    bm_raw = pd.DataFrame([b.model_dump() for b in bm_bars]).set_index("timestamp").sort_index()
    bm_df, _ = audit_ohlcv_dataframe(symbol=benchmark, df=bm_raw, provider="yfinance", dataset_version="study_bm")
    panel: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        bars = src.get_historical_bars(sym, start_date=s_dt, end_date=e_dt, interval="1d")
        if len(bars) < 250:
            warnings.append(f"{sym}: insufficient history ({len(bars)} bars) — excluded.")
            continue
        raw_df = pd.DataFrame([b.model_dump() for b in bars]).set_index("timestamp").sort_index()
        clean_df, q_rep = audit_ohlcv_dataframe(symbol=sym, df=raw_df, provider="yfinance", dataset_version=f"study_{sym}")
        if q_rep.invalid_ohlc_count > 0 or q_rep.duplicate_timestamp_count > 0:
            warnings.append(
                f"{sym}: filtered {q_rep.invalid_ohlc_count} invalid / {q_rep.duplicate_timestamp_count} duplicate bars."
            )
        if q_rep.outlier_jump_count > 0:
            warnings.append(
                f"{sym}: detected {q_rep.outlier_jump_count} unexplained >20% single-bar jumps (possible unadjusted corporate actions)."
            )
        if len(clean_df) >= 250:
            panel[sym] = clean_df
        else:
            warnings.append(f"{sym}: insufficient clean history ({len(clean_df)} bars) — excluded.")

    if len(panel) < 2:
        return {}, pd.DataFrame(), "UNAVAILABLE", warnings + ["Insufficient universe coverage (<2 symbols) from live yfinance."]

    return panel, bm_df, EpistemicStatus.OBSERVED_MARKET_DATA.value, warnings


def _generate_synthetic_regime_panel(
    symbols: List[str],
    benchmark: str,
    start_date: str,
    end_date: str,
    seed: int = 42,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, str, List[str]]:
    """Deterministic multi-regime geometric random walk fallback explicitly tagged SAMPLE_SYNTHETIC_DATA."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start_date, end_date, tz=IST)
    n = len(idx)

    # 3 chronological macro regimes: calm uptrend -> high-vol stress crash -> recovery/sideways
    regime_mu = np.empty(n)
    regime_sigma = np.empty(n)
    c1, c2 = n // 3, (2 * n) // 3
    regime_mu[:c1], regime_sigma[:c1] = 0.0005, 0.008
    regime_mu[c1:c2], regime_sigma[c1:c2] = -0.0008, 0.024
    regime_mu[c2:], regime_sigma[c2:] = 0.0003, 0.012

    bm_rets = regime_mu + rng.normal(0.0, 1.0, n) * regime_sigma
    bm_close = 12000.0 * np.exp(np.cumsum(bm_rets))
    bm_df = pd.DataFrame(
        {
            "open": bm_close * (1.0 - np.abs(rng.normal(0.0, 0.002, n))),
            "high": bm_close * (1.0 + np.abs(rng.normal(0.003, 0.003, n))),
            "low": bm_close * (1.0 - np.abs(rng.normal(0.003, 0.003, n))),
            "close": bm_close,
            "volume": rng.integers(1_000_000, 5_000_000, n),
        },
        index=idx,
    )
    bm_df["high"] = np.maximum(bm_df["high"], np.maximum(bm_df["open"], bm_df["close"]))
    bm_df["low"] = np.minimum(bm_df["low"], np.minimum(bm_df["open"], bm_df["close"]))

    panel: Dict[str, pd.DataFrame] = {}
    for s_idx, sym in enumerate(symbols):
        beta = 0.8 + 0.1 * s_idx
        idio_sigma = 0.011 + 0.002 * s_idx
        # Weak short-horizon reversal that degrades under high volatility (testing Q3)
        idio = np.zeros(n)
        for t in range(1, n):
            rev_coef = -0.06 if t < c1 else (-0.01 if t < c2 else -0.04)
            idio[t] = rev_coef * idio[t - 1] + rng.normal(0.0, idio_sigma)
        rets = beta * bm_rets + idio
        base_px = 1200.0 + 400.0 * s_idx
        close = base_px * np.exp(np.cumsum(rets))
        open_p = np.r_[base_px, close[:-1]] * np.exp(rng.normal(0.0, 0.0015, n))
        high_p = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.004, 0.003, n)))
        low_p = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.004, 0.003, n)))
        df = pd.DataFrame(
            {
                "symbol": sym,
                "open": np.round(open_p, 2),
                "high": np.round(high_p, 2),
                "low": np.round(low_p, 2),
                "close": np.round(close, 2),
                "volume": rng.integers(250_000, 2_500_000, n),
            },
            index=idx,
        )
        panel[sym] = df

    warnings = [
        "FALLBACK_USED: Network/yfinance data unreachable in current execution environment.",
        f"Dataset is explicitly SAMPLE_SYNTHETIC_DATA (seed={seed}, {benchmark} synthetic benchmark + {len(symbols)} equity series).",
    ]
    return panel, bm_df, EpistemicStatus.SAMPLE_SYNTHETIC_DATA.value, warnings


def _render_regime_svg(bm_close: np.ndarray, p_high_vol: np.ndarray, out_path: Path, title: str) -> None:
    W, H, P = 760, 240, 24
    idx = np.linspace(0, len(bm_close) - 1, min(len(bm_close), 220), dtype=int)
    px = bm_close[idx]
    pr = p_high_vol[idx]

    mn, mx = float(np.min(px)), float(np.max(px))
    span = max(1e-6, mx - mn)
    pts_px = " ".join(
        f"{P + (i / max(1, len(px) - 1)) * (W - 2 * P):.1f},{H - P - ((v - mn) / span) * (H - 2 * P):.1f}"
        for i, v in enumerate(px)
    )
    pts_pr = " ".join(
        f"{P + (i / max(1, len(pr) - 1)) * (W - 2 * P):.1f},{H - P - v * (H - 2 * P):.1f}"
        for i, v in enumerate(pr)
    )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <rect width="{W}" height="{H}" fill="#0b0e14" rx="8"/>
  <text x="{P}" y="16" fill="#e6ebf4" font-family="monospace" font-size="11">{title} — Index Close (Blue) vs Causal HMM P(High-Vol) (Amber)</text>
  <polyline fill="none" stroke="#38bdf8" stroke-width="1.8" points="{pts_px}"/>
  <polyline fill="none" stroke="#f59e0b" stroke-width="1.4" stroke-opacity="0.85" points="{pts_pr}"/>
</svg>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")


def _render_psi_svg(feature_stats: List[Dict[str, Any]], out_path: Path) -> None:
    W, P = 760, 24
    bar_h = 18
    gap = 8
    H = P * 2 + len(feature_stats) * (bar_h + gap) + 20
    max_psi = max([float(f["psi_early_vs_late"]) for f in feature_stats] + [0.30])
    rows_svg = []
    for i, item in enumerate(feature_stats):
        y = P + 22 + i * (bar_h + gap)
        psi = float(item["psi_early_vs_late"])
        bar_w = max(2.0, (psi / max_psi) * 420.0)
        color = "#ef4444" if psi > 0.25 else ("#f59e0b" if psi > 0.10 else "#10b981")
        rows_svg.append(
            f'<text x="{P}" y="{y + 13}" fill="#cbd5e1" font-family="monospace" font-size="11">{item["feature"]}</text>'
            f'<rect x="210" y="{y}" width="{bar_w:.1f}" height="{bar_h - 3}" fill="{color}" rx="3"/>'
            f'<text x="{216 + bar_w:.1f}" y="{y + 13}" fill="#94a3b8" font-family="monospace" font-size="10">PSI={psi:.3f} (KS p={item["ks_p_value"]:.4f})</text>'
        )
    # 0.25 shift threshold line
    thresh_x = 210 + (0.25 / max_psi) * 420.0
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <rect width="{W}" height="{H}" fill="#0b0e14" rx="8"/>
  <text x="{P}" y="20" fill="#e6ebf4" font-family="monospace" font-size="11">Feature Population Stability Index (Early vs Late Sample) | Dashed: PSI = 0.25 Major Shift</text>
  <line x1="{thresh_x:.1f}" y1="{P + 16}" x2="{thresh_x:.1f}" y2="{H - 12}" stroke="#ef4444" stroke-dasharray="4 3" stroke-width="1"/>
  {''.join(rows_svg)}
</svg>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")


def _render_model_regime_svg(model_rows: List[Dict[str, Any]], out_path: Path) -> None:
    W, H, P = 760, 230, 26
    svg_bars = []
    slot = (W - 2 * P) / max(1, len(model_rows))
    for i, row in enumerate(model_rows):
        x0 = P + i * slot + 12
        auc_low = float(row.get("low_vol_roc_auc", 0.5))
        auc_high = float(row.get("high_vol_roc_auc", 0.5))
        h_low = max(4.0, (auc_low - 0.35) / 0.45 * (H - 75))
        h_high = max(4.0, (auc_high - 0.35) / 0.45 * (H - 75))
        y_base = H - 34
        svg_bars.append(
            f'<rect x="{x0:.1f}" y="{y_base - h_low:.1f}" width="26" height="{h_low:.1f}" fill="#38bdf8" rx="3"/>'
            f'<rect x="{x0 + 30:.1f}" y="{y_base - h_high:.1f}" width="26" height="{h_high:.1f}" fill="#f59e0b" rx="3"/>'
            f'<text x="{x0:.1f}" y="{H - 16}" fill="#cbd5e1" font-family="monospace" font-size="10">{row["model"]}</text>'
            f'<text x="{x0:.1f}" y="{y_base - h_low - 5:.1f}" fill="#38bdf8" font-family="monospace" font-size="9">{auc_low:.3f}</text>'
            f'<text x="{x0 + 30:.1f}" y="{y_base - h_high - 5:.1f}" fill="#f59e0b" font-family="monospace" font-size="9">{auc_high:.3f}</text>'
        )
    y_50 = (H - 34) - ((0.50 - 0.35) / 0.45 * (H - 75))
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <rect width="{W}" height="{H}" fill="#0b0e14" rx="8"/>
  <text x="{P}" y="18" fill="#e6ebf4" font-family="monospace" font-size="11">Out-of-Sample ROC-AUC by Market Volatility Regime: Low-Vol (Blue) vs High-Vol (Amber)</text>
  <line x1="{P}" y1="{y_50:.1f}" x2="{W - P}" y2="{y_50:.1f}" stroke="#64748b" stroke-dasharray="4 3" stroke-width="1"/>
  {''.join(svg_bars)}
</svg>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")


def run_study(cfg_path: Path, force_synthetic: bool = False) -> Dict[str, Any]:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    horizon = int(cfg["horizon_bars"])
    purge_gap = int(cfg["purge_gap"])
    features: List[str] = list(cfg["features"])

    if force_synthetic:
        panel, bm_df, source_mode, source_warnings = _generate_synthetic_regime_panel(
            cfg["universe"], cfg["benchmark"], cfg["start_date"], cfg["end_date"], seed=seed
        )
    else:
        panel, bm_df, source_mode, source_warnings = _try_fetch_observed_universe(
            cfg["universe"], cfg["benchmark"], cfg["start_date"], cfg["end_date"]
        )
        if source_mode == "UNAVAILABLE" and cfg.get("allow_synthetic_fallback", True):
            panel, bm_df, source_mode, fb_warnings = _generate_synthetic_regime_panel(
                cfg["universe"], cfg["benchmark"], cfg["start_date"], cfg["end_date"], seed=seed
            )
            source_warnings.extend(fb_warnings)

    stats_eng = StatisticalResearchEngine()
    regime_eng = MarketRegimeEngine(random_seed=seed)
    feat_reg = FeatureRegistry()

    # ------------------------------------------------------------------
    # Q1: Causal Regime Detection & Statistical Separability on Benchmark
    # ------------------------------------------------------------------
    bm_close = bm_df["close"].astype(float)
    bm_log_ret = np.log(bm_close / bm_close.shift(1)).dropna()
    split_bm = int(len(bm_log_ret) * 0.5)
    hmm_model = regime_eng.fit_gaussian_hmm_forward(bm_log_ret.iloc[:split_bm].to_numpy(), n_states=2)
    hmm_probs = regime_eng.filter_hmm_causal(hmm_model, bm_log_ret.to_numpy())
    # Align forward 5d realized vol & 5d forward return on benchmark
    bm_fwd_ret_5d = (bm_close.shift(-horizon) / bm_close) - 1.0
    bm_fwd_vol_5d = bm_log_ret.rolling(horizon).std().shift(-horizon) * math.sqrt(252)

    eval_idx = bm_log_ret.index[split_bm:]
    p_hv_eval = pd.Series(hmm_probs[split_bm:, 1], index=eval_idx)
    hv_mask = (p_hv_eval >= 0.5).to_numpy()

    ret_eval = bm_fwd_ret_5d.reindex(eval_idx).to_numpy()
    vol_eval = bm_fwd_vol_5d.reindex(eval_idx).to_numpy()
    finite_vol = np.isfinite(vol_eval)
    vol_welch = stats_eng.welch_two_sample_test(vol_eval[hv_mask & finite_vol], vol_eval[(~hv_mask) & finite_vol])
    vol_mw = stats_eng.mann_whitney_u_test(vol_eval[hv_mask & finite_vol], vol_eval[(~hv_mask) & finite_vol])

    finite_ret = np.isfinite(ret_eval)
    ret_welch = stats_eng.welch_two_sample_test(ret_eval[hv_mask & finite_ret], ret_eval[(~hv_mask) & finite_ret])
    boot_hv_ret = stats_eng.bootstrap_confidence_interval(ret_eval[hv_mask & finite_ret], statistic_fn="mean", block_size=5, seed=seed)
    boot_lv_ret = stats_eng.bootstrap_confidence_interval(ret_eval[(~hv_mask) & finite_ret], statistic_fn="mean", block_size=5, seed=seed)

    q1_regime_stats = {
        "n_train_bars": int(split_bm),
        "n_oos_eval_bars": int(len(eval_idx)),
        "high_vol_fraction_oos": round(float(np.mean(hv_mask)), 4),
        "hmm_means": [round(float(x), 6) for x in hmm_model["means"]],
        "hmm_stds": [round(float(x), 6) for x in hmm_model["stds"]],
        "transition_matrix": [[round(float(v), 4) for v in row] for row in hmm_model["transition_matrix"]],
        "forward_5d_vol_high_mean": round(float(np.nanmean(vol_eval[hv_mask & finite_vol])), 4),
        "forward_5d_vol_low_mean": round(float(np.nanmean(vol_eval[(~hv_mask) & finite_vol])), 4),
        "forward_5d_vol_welch": vol_welch.model_dump(),
        "forward_5d_vol_mann_whitney": vol_mw,
        "forward_5d_ret_welch": ret_welch.model_dump(),
        "forward_5d_ret_high_vol_boot_ci": boot_hv_ret,
        "forward_5d_ret_low_vol_boot_ci": boot_lv_ret,
    }

    # Build feature matrix across panel aligned strictly causally
    panel_frames: List[pd.DataFrame] = []
    full_hv_series = pd.Series(hmm_probs[:, 1] >= 0.5, index=bm_log_ret.index, dtype="boolean")
    for sym, sym_df in panel.items():
        fmat = feat_reg.build_feature_matrix(sym_df, benchmark_close=bm_close)
        fmat["symbol"] = sym
        fmat["fwd_ret_5d"] = (sym_df["close"].shift(-horizon) / sym_df["close"]) - 1.0
        fmat["target_up"] = (fmat["fwd_ret_5d"] > 0.0).astype(int)
        aligned_hv = full_hv_series.reindex(fmat.index).ffill()
        fmat["is_high_vol_regime"] = aligned_hv.where(aligned_hv.notna(), False).astype(bool)
        clean = fmat.dropna(subset=features + ["fwd_ret_5d"]).copy()
        panel_frames.append(clean)

    # Sort combined panel strictly chronologically to evaluate cross-sectional & temporal stability
    all_df = pd.concat(panel_frames).sort_index()
    unique_dates = pd.Index(all_df.index.unique()).sort_values()

    # ------------------------------------------------------------------
    # Q2: Statistical Feature Stability (PSI, KS, Spearman IC Early vs Late & Low vs High Vol)
    # ------------------------------------------------------------------
    t_mid = unique_dates[len(unique_dates) // 2]
    early_mask = all_df.index < t_mid
    late_mask = all_df.index >= t_mid
    hv_all = all_df["is_high_vol_regime"].to_numpy()

    ks_pvals: List[float] = []
    feat_rows: List[Dict[str, Any]] = []
    for fcol in features:
        v_early = all_df.loc[early_mask, fcol].to_numpy(dtype=float)
        v_late = all_df.loc[late_mask, fcol].to_numpy(dtype=float)
        psi_period = ModelEvaluator.population_stability_index(v_early, v_late)
        ks_res = ModelEvaluator.ks_distribution_shift(v_early, v_late)
        psi_regime = ModelEvaluator.population_stability_index(
            all_df.loc[~hv_all, fcol].to_numpy(dtype=float),
            all_df.loc[hv_all, fcol].to_numpy(dtype=float),
        )
        # Rank IC (Spearman) with forward 5d return across early vs late & low vs high vol
        ic_early = float(pd.Series(v_early).corr(all_df.loc[early_mask, "fwd_ret_5d"].reset_index(drop=True), method="spearman"))
        ic_late = float(pd.Series(v_late).corr(all_df.loc[late_mask, "fwd_ret_5d"].reset_index(drop=True), method="spearman"))
        ic_lv = float(
            all_df.loc[~hv_all, fcol].corr(all_df.loc[~hv_all, "fwd_ret_5d"], method="spearman")
        )
        ic_hv = float(
            all_df.loc[hv_all, fcol].corr(all_df.loc[hv_all, "fwd_ret_5d"], method="spearman")
        )
        p_ks = float(ks_res.get("p_value_approx", 1.0))
        ks_pvals.append(p_ks)
        feat_rows.append({
            "feature": fcol,
            "psi_early_vs_late": round(float(psi_period), 4),
            "psi_low_vs_high_vol": round(float(psi_regime), 4),
            "ks_stat": round(float(ks_res["ks_statistic"]), 4),
            "ks_p_value": round(p_ks, 6),
            "ic_early": round(0.0 if np.isnan(ic_early) else ic_early, 4),
            "ic_late": round(0.0 if np.isnan(ic_late) else ic_late, 4),
            "ic_low_vol": round(0.0 if np.isnan(ic_lv) else ic_lv, 4),
            "ic_high_vol": round(0.0 if np.isnan(ic_hv) else ic_hv, 4),
        })

    fdr_ks = stats_eng.multiple_testing_correction(ks_pvals, method="benjamini_hochberg", alpha=0.05)
    for idx_f, row in enumerate(feat_rows):
        row["ks_fdr_p_value"] = fdr_ks["adjusted_p_values"][idx_f]
        row["significant_shift_bh_05"] = bool(fdr_ks["rejected"][idx_f])

    # ------------------------------------------------------------------
    # Q3 & Q5: Regime-Conditioned Model Performance & Baseline Comparison
    # ------------------------------------------------------------------
    n_dates = len(unique_dates)
    d_tr_end = unique_dates[int(n_dates * 0.50)]
    d_cal_start = unique_dates[min(n_dates - 1, int(n_dates * 0.50) + purge_gap)]
    d_cal_end = unique_dates[int(n_dates * 0.65)]
    d_te_start = unique_dates[min(n_dates - 1, int(n_dates * 0.65) + purge_gap)]

    tr_df = all_df[all_df.index <= d_tr_end]
    cal_df = all_df[(all_df.index >= d_cal_start) & (all_df.index <= d_cal_end)]
    te_df = all_df[all_df.index >= d_te_start]

    X_tr, y_tr = tr_df[features], tr_df["target_up"]
    X_cal, y_cal = cal_df[features], cal_df["target_up"]
    X_te, y_te = te_df[features], te_df["target_up"]
    te_hv = te_df["is_high_vol_regime"].to_numpy()

    model_specs = [
        ("MajorityClass", lambda: MajorityClassBaseline(seed=seed)),
        ("LogisticL2", lambda: LogisticRegressionModel(l2_alpha=1.0, lr=0.05, n_iter=350, seed=seed)),
        ("RandomForest", lambda: RandomForestStumpsClassifier(n_estimators=30, seed=seed)),
        ("GradientBoost", lambda: GradientBoostedClassifier(n_estimators=30, learning_rate=0.08, seed=seed)),
    ]

    model_comparison_rows: List[Dict[str, Any]] = []
    for label, builder in model_specs:
        mdl = builder().fit(X_tr, y_tr)
        cal_raw = mdl.predict_raw(X_cal)
        te_raw = mdl.predict_raw(X_te)
        if label != "MajorityClass" and len(X_cal) >= 20:
            platt = PlattProbabilityCalibrator().fit(cal_raw, y_cal.to_numpy())
            te_pred = platt.transform(te_raw)
        else:
            te_pred = te_raw

        overall = ModelEvaluator.classification_metrics(y_te, te_pred)
        low_m = (
            ModelEvaluator.classification_metrics(y_te.iloc[~te_hv], te_pred[~te_hv])
            if np.sum(~te_hv) >= 15
            else {"roc_auc": 0.5, "brier_score": 0.25, "log_loss": 0.693, "ece": 0.0}
        )
        high_m = (
            ModelEvaluator.classification_metrics(y_te.iloc[te_hv], te_pred[te_hv])
            if np.sum(te_hv) >= 15
            else {"roc_auc": 0.5, "brier_score": 0.25, "log_loss": 0.693, "ece": 0.0}
        )
        model_comparison_rows.append({
            "model": label,
            "oos_n": int(len(y_te)),
            "oos_roc_auc": overall["roc_auc"],
            "oos_brier": overall["brier_score"],
            "oos_log_loss": overall["log_loss"],
            "oos_ece": overall["ece"],
            "low_vol_n": int(np.sum(~te_hv)),
            "low_vol_roc_auc": low_m["roc_auc"],
            "low_vol_log_loss": low_m["log_loss"],
            "high_vol_n": int(np.sum(te_hv)),
            "high_vol_roc_auc": high_m["roc_auc"],
            "high_vol_log_loss": high_m["log_loss"],
            "regime_auc_delta": round(float(high_m["roc_auc"]) - float(low_m["roc_auc"]), 4),
        })

    # ------------------------------------------------------------------
    # Q4: Robustness Across Walk-Forward Validation Windows (3 vs 5 folds)
    # ------------------------------------------------------------------
    wf_summary: Dict[str, List[Dict[str, Any]]] = {}
    for k_folds in cfg.get("walk_forward_windows", [3, 5]):
        splits = ChronologicalSplitter.purged_walk_forward_splits(
            n_rows=n_dates, n_folds=int(k_folds), train_min=max(80, int(n_dates * 0.30)), purge_gap=purge_gap
        )
        fold_rows: List[Dict[str, Any]] = []
        for f_idx, (tr_date_idx, te_date_idx) in enumerate(splits):
            tr_d = unique_dates[tr_date_idx]
            te_d = unique_dates[te_date_idx]
            f_tr = all_df[all_df.index.isin(tr_d)]
            f_te = all_df[all_df.index.isin(te_d)]
            if len(f_tr) < 40 or len(f_te) < 20:
                continue
            maj = MajorityClassBaseline(seed=seed).fit(f_tr[features], f_tr["target_up"])
            log = LogisticRegressionModel(seed=seed).fit(f_tr[features], f_tr["target_up"])
            gbm = GradientBoostedClassifier(n_estimators=25, seed=seed).fit(f_tr[features], f_tr["target_up"])
            m_maj = ModelEvaluator.classification_metrics(f_te["target_up"], maj.predict_raw(f_te[features]))
            m_log = ModelEvaluator.classification_metrics(f_te["target_up"], log.predict_raw(f_te[features]))
            m_gbm = ModelEvaluator.classification_metrics(f_te["target_up"], gbm.predict_raw(f_te[features]))
            fold_rows.append({
                "fold": f_idx + 1,
                "train_dates": f"{tr_d[0].date()}..{tr_d[-1].date()}",
                "test_dates": f"{te_d[0].date()}..{te_d[-1].date()}",
                "majority_log_loss": m_maj["log_loss"],
                "logistic_roc_auc": m_log["roc_auc"],
                "logistic_log_loss": m_log["log_loss"],
                "gbm_roc_auc": m_gbm["roc_auc"],
                "gbm_log_loss": m_gbm["log_loss"],
            })
        wf_summary[f"{k_folds}_folds"] = fold_rows

    # Also test strategy net-of-cost backtest stability on representative primary equity
    rep_sym = list(panel.keys())[0]
    rep_df = panel[rep_sym]
    rep_bars = [
        Bar(
            symbol=rep_sym,
            timestamp=ts.to_pydatetime(),
            open=float(r["open"]),
            high=float(r["high"]),
            low=float(r["low"]),
            close=float(r["close"]),
            volume=int(r["volume"]),
        )
        for ts, r in rep_df.iterrows()
    ]
    import logging
    risk_logger = logging.getLogger("indian_equity_agent.risk")
    prev_level = risk_logger.level
    risk_logger.setLevel(logging.ERROR)
    try:
        bt_suite = BacktestResearchSuite(initial_capital=500000.0)
        bt_cost_grid = bt_suite.run_cost_and_slippage_sensitivity(
            TrendFollowingStrategy(),
            rep_sym,
            rep_bars,
            slippage_grid=[0.0005, 0.002],
            cost_multipliers=[1.0, 2.0],
        )
        bt_base = BacktestEngine(TrendFollowingStrategy(), initial_capital=500000.0, execution_timing="next_open").run(
            rep_sym, rep_bars
        )
    finally:
        risk_logger.setLevel(prev_level)

    # Generate clean deterministic SVG charts
    fig_dir = _ROOT / "docs" / "figures"
    _render_regime_svg(bm_close.reindex(bm_log_ret.index).to_numpy(), hmm_probs[:, 1], fig_dir / "regime_timeline.svg", f"{cfg['benchmark']} ({source_mode})")
    _render_psi_svg(feat_rows, fig_dir / "feature_stability_psi.svg")
    _render_model_regime_svg(model_comparison_rows, fig_dir / "model_comparison_regimes.svg")

    out = {
        "study_id": cfg["study_id"],
        "title": cfg["title"],
        "epistemic_data_source": source_mode,
        "source_warnings": source_warnings,
        "universe_loaded": sorted(panel.keys()),
        "benchmark": cfg["benchmark"],
        "date_span": f"{unique_dates[0].date()}..{unique_dates[-1].date()}",
        "total_aligned_panel_rows": int(len(all_df)),
        "q1_regime_separability": q1_regime_stats,
        "q2_feature_stability": {
            "fdr_method": fdr_ks["method"],
            "n_hypotheses_tested": fdr_ks["num_hypotheses"],
            "n_significant_shift_fdr05": sum(1 for r in feat_rows if r["significant_shift_bh_05"]),
            "features": feat_rows,
        },
        "q3_q5_model_vs_baseline_by_regime": model_comparison_rows,
        "q4_walk_forward_sensitivity": wf_summary,
        "backtest_sensitivity": {
            "symbol": rep_sym,
            "strategy": "TrendFollowingStrategy",
            "baseline_next_open": {
                "return_pct": bt_base.get("return_pct"),
                "benchmark_return_pct": bt_base.get("benchmark_return_pct"),
                "average_exposure_pct": bt_base.get("average_exposure_pct"),
                "exposure_matched_benchmark_return_pct": bt_base.get("exposure_matched_benchmark_return_pct"),
                "excess_over_exposure_matched_benchmark_pct": bt_base.get("excess_over_exposure_matched_benchmark_pct"),
                "max_drawdown_pct": bt_base.get("max_drawdown_pct"),
                "sharpe_ratio": bt_base.get("sharpe_ratio"),
                "deployed_capital_sharpe_ratio": bt_base.get("deployed_capital_sharpe_ratio"),
                "idle_cash_adjusted_return_pct": bt_base.get("idle_cash_adjusted_return_pct"),
                "sortino_ratio": bt_base.get("sortino_ratio"),
                "total_trades": bt_base.get("total_trades"),
                "total_statutory_costs": bt_base.get("total_statutory_costs"),
                "daily_loss_blocks": bt_base.get("daily_loss_blocks"),
                "drawdown_blocks": bt_base.get("drawdown_blocks"),
            },
            "cost_grid": bt_cost_grid,
        },
        "reproduction_command": f"python scripts/run_regime_feature_stability_study.py{' --offline-synthetic' if source_mode == EpistemicStatus.SAMPLE_SYNTHETIC_DATA.value else ''}",
    }

    rep_path = _ROOT / "reports" / "regime_feature_stability_results.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ApexQuant Flagship Regime & Feature Stability Study.")
    parser.add_argument("--config", default=str(_ROOT / "configs" / "regime_stability_study.json"))
    parser.add_argument("--offline-synthetic", action="store_true", help="Force deterministic synthetic fallback instead of attempting live yfinance.")
    args = parser.parse_args()
    result = run_study(Path(args.config), force_synthetic=args.offline_synthetic)
    print(json.dumps({
        "epistemic_data_source": result["epistemic_data_source"],
        "date_span": result["date_span"],
        "total_rows": result["total_aligned_panel_rows"],
        "q2_shifted_features_fdr05": result["q2_feature_stability"]["n_significant_shift_fdr05"],
        "q3_q5_models": result["q3_q5_model_vs_baseline_by_regime"],
    }, indent=2))
