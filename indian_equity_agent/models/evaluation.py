"""Comprehensive Quantitative Model Evaluation, Probability Calibration Error, and Drift Monitoring."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np
import pandas as pd

ArrayLike = Union[Sequence[int], Sequence[float], np.ndarray, pd.Series]


class ModelEvaluator:
    """Computes classification, probability calibration, attribution, and distribution-drift metrics."""

    @staticmethod
    def classification_metrics(
        y_true: ArrayLike,
        y_prob: Union[Sequence[float], np.ndarray, pd.Series],
        threshold: float = 0.5,
    ) -> Dict[str, float]:
        yt = np.asarray(y_true, dtype=int)
        yp = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
        n = len(yt)
        if n == 0:
            return {"n": 0.0}

        pred = (yp >= threshold).astype(int)
        tp = int(np.sum((pred == 1) & (yt == 1)))
        tn = int(np.sum((pred == 0) & (yt == 0)))
        fp = int(np.sum((pred == 1) & (yt == 0)))
        fn = int(np.sum((pred == 0) & (yt == 1)))

        acc = (tp + tn) / n
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        # Exact Mann-Whitney rank ROC-AUC
        pos_cnt = int(np.sum(yt == 1))
        neg_cnt = int(np.sum(yt == 0))
        if pos_cnt > 0 and neg_cnt > 0:
            ranks = pd.Series(yp).rank(method="average").to_numpy()
            pos_rank_sum = float(np.sum(ranks[yt == 1]))
            roc_auc = (pos_rank_sum - pos_cnt * (pos_cnt + 1) / 2.0) / (pos_cnt * neg_cnt)
        else:
            roc_auc = 0.5

        # Trapezoidal Precision-Recall AUC over score-sorted thresholds
        order = np.argsort(-yp)
        y_sorted = yt[order]
        tp_cum = np.cumsum(y_sorted)
        fp_cum = np.cumsum(1 - y_sorted)
        recalls = tp_cum / max(1, pos_cnt)
        precisions = tp_cum / np.clip(tp_cum + fp_cum, 1, None)
        recalls_ext = np.concatenate([[0.0], recalls])
        precisions_ext = np.concatenate([[1.0], precisions])
        pr_auc = float(np.sum((recalls_ext[1:] - recalls_ext[:-1]) * precisions_ext[1:])) if pos_cnt > 0 else 0.0

        brier = float(np.mean((yp - yt) ** 2))
        log_loss = float(-np.mean(yt * np.log(yp) + (1 - yt) * np.log(1.0 - yp)))
        ece, reliability = ModelEvaluator.reliability_curve(yt, yp, n_bins=10)

        return {
            "n": float(n),
            "positive_rate": round(pos_cnt / n, 4),
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "brier_score": round(brier, 4),
            "log_loss": round(log_loss, 4),
            "ece": round(ece, 4),
            "reliability_bins": reliability,  # type: ignore[dict-item]
        }

    @staticmethod
    def reliability_curve(
        y_true: np.ndarray,
        y_prob: np.ndarray,
        n_bins: int = 10,
    ) -> Tuple[float, List[Dict[str, Any]]]:
        """Computes Expected Calibration Error (ECE) and binned reliability coordinates."""
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        bins: List[Dict[str, Any]] = []
        ece = 0.0
        n = max(1, len(y_true))
        for b in range(n_bins):
            lo, hi = edges[b], edges[b + 1]
            if b == n_bins - 1:
                mask = (y_prob >= lo) & (y_prob <= hi)
            else:
                mask = (y_prob >= lo) & (y_prob < hi)
            cnt = int(np.sum(mask))
            if cnt == 0:
                continue
            conf_mean = float(np.mean(y_prob[mask]))
            emp_freq = float(np.mean(y_true[mask]))
            ece += (cnt / n) * abs(emp_freq - conf_mean)
            bins.append({
                "bin": f"[{lo:.1f},{hi:.1f}]",
                "count": cnt,
                "mean_predicted_prob": round(conf_mean, 4),
                "empirical_positive_rate": round(emp_freq, 4),
            })
        return float(ece), bins

    @staticmethod
    def regression_metrics(
        y_true: Union[Sequence[float], np.ndarray, pd.Series],
        y_pred: Union[Sequence[float], np.ndarray, pd.Series],
    ) -> Dict[str, float]:
        yt = np.asarray(y_true, dtype=float)
        yp = np.asarray(y_pred, dtype=float)
        mask = np.isfinite(yt) & np.isfinite(yp)
        yt, yp = yt[mask], yp[mask]
        if len(yt) == 0:
            return {"n": 0.0}
        err = yt - yp
        mse = float(np.mean(err ** 2))
        rmse = math.sqrt(mse)
        mae = float(np.mean(np.abs(err)))
        tss = float(np.sum((yt - np.mean(yt)) ** 2))
        r2 = 1.0 - (float(np.sum(err ** 2)) / tss) if tss > 1e-12 else 0.0
        corr = float(np.corrcoef(yt, yp)[0, 1]) if len(yt) > 1 and np.std(yp) > 1e-12 and np.std(yt) > 1e-12 else 0.0
        return {
            "n": float(len(yt)),
            "rmse": round(rmse, 6),
            "mae": round(mae, 6),
            "r2": round(r2, 4),
            "ic_pearson": round(corr, 4),
        }

    @staticmethod
    def population_stability_index(
        reference: Sequence[float],
        current: Sequence[float],
        n_bins: int = 10,
    ) -> float:
        """Population Stability Index (PSI): <0.1 negligible, 0.1-0.25 moderate shift, >0.25 major drift."""
        ref = np.asarray(reference, dtype=float)
        cur = np.asarray(current, dtype=float)
        ref = ref[np.isfinite(ref)]
        cur = cur[np.isfinite(cur)]
        if len(ref) < 10 or len(cur) < 10:
            return 0.0
        edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(edges) < 3:
            return 0.0
        edges[0] = -np.inf
        edges[-1] = np.inf
        ref_counts, _ = np.histogram(ref, bins=edges)
        cur_counts, _ = np.histogram(cur, bins=edges)
        ref_pct = np.clip(ref_counts / max(1, len(ref)), 1e-4, None)
        cur_pct = np.clip(cur_counts / max(1, len(cur)), 1e-4, None)
        psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
        return round(psi, 4)

    @staticmethod
    def ks_distribution_shift(reference: Sequence[float], current: Sequence[float]) -> Dict[str, Any]:
        """Two-sample Kolmogorov-Smirnov test comparing reference vs current distributions."""
        a = np.sort(np.asarray(reference, dtype=float))
        b = np.sort(np.asarray(current, dtype=float))
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        na, nb = len(a), len(b)
        if na < 5 or nb < 5:
            return {"ks_statistic": 0.0, "p_value_approx": 1.0, "drift_detected_at_05": False}
        combined = np.sort(np.concatenate([a, b]))
        cdf_a = np.searchsorted(a, combined, side="right") / na
        cdf_b = np.searchsorted(b, combined, side="right") / nb
        d_stat = float(np.max(np.abs(cdf_a - cdf_b)))
        en = math.sqrt((na * nb) / (na + nb))
        lam = (en + 0.12 + 0.11 / en) * d_stat
        # Asymptotic Kolmogorov distribution series
        p_val = 2.0 * sum(((-1) ** (k - 1)) * math.exp(-2.0 * (k ** 2) * (lam ** 2)) for k in range(1, 20))
        p_val = float(min(1.0, max(0.0, p_val)))
        return {
            "ks_statistic": round(d_stat, 4),
            "p_value_approx": round(p_val, 6),
            "drift_detected_at_05": bool(p_val < 0.05),
        }
