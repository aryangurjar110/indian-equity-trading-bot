"""Quantitative Statistical Research Engine for Indian Equities.

Implements formal hypothesis testing, effect sizes, confidence intervals, bootstrap
resampling, OLS regression with HC3 robust errors, volatility diagnostics,
autocorrelation/Ljung-Box, ADF stationarity, Engle-Granger cointegration,
multiple-testing corrections (Bonferroni, Holm, Benjamini-Hochberg), and
conjugate Bayesian posterior inference.

Every test explicitly records assumptions, sample size constraints, and
statistical limitations, and never treats association as proof of causation.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

FloatArrayLike = Union[Sequence[float], np.ndarray, pd.Series]

from ..core.research_models import (
    HypothesisSpec,
    StatisticalTestResult,
)

# ---------------------------------------------------------------------------
# Special mathematical distribution functions (exact numerical implementations)
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction expansion for incomplete beta (Lentz's method)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_tailed_p(t_stat: float, df: float) -> float:
    """Exact two-tailed p-value for Student's t distribution."""
    if df <= 0 or math.isnan(t_stat) or math.isinf(t_stat):
        return 1.0
    x = df / (df + t_stat * t_stat)
    p = betainc(df / 2.0, 0.5, x)
    return float(min(1.0, max(0.0, p)))


def student_t_critical_approx(df: float, alpha: float = 0.05) -> float:
    """Two-tailed t critical value via binary search on exact Student-t CDF."""
    target = alpha
    lo, hi = 0.0, 50.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if student_t_two_tailed_p(mid, df) > target:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 4)


def normal_two_tailed_p(z_stat: float) -> float:
    """Exact two-tailed p-value from standard normal distribution."""
    if math.isnan(z_stat) or math.isinf(z_stat):
        return 1.0
    return float(min(1.0, max(0.0, math.erfc(abs(z_stat) / math.sqrt(2.0)))))


def chi2_upper_tail_p(stat: float, df: int) -> float:
    """Upper-tail p-value for chi-square distribution using series/Wilson-Hilferty approximation."""
    if stat <= 0 or df <= 0:
        return 1.0
    if df == 2:
        # Exact closed form for chi2(2) = Exp(1/2)
        return float(min(1.0, max(0.0, math.exp(-stat / 2.0))))
    # Series incomplete gamma upper tail Q(df/2, stat/2)
    a = df / 2.0
    x = stat / 2.0
    if x < a + 1.0:
        # Lower regularized gamma P(a, x) via series
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(200):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-12:
                break
        p_low = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return float(min(1.0, max(0.0, 1.0 - p_low)))
    # Continued fraction for upper regularized gamma Q(a, x)
    b = x + 1.0 - a
    c = 1.0 / 1e-30
    d = 1.0 / b if abs(b) > 1e-30 else 1e30
    h = d
    for i in range(1, 201):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    q_up = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
    return float(min(1.0, max(0.0, q_up)))


# ---------------------------------------------------------------------------
# Statistical Research Engine
# ---------------------------------------------------------------------------

class StatisticalResearchEngine:
    """Formal statistical analysis toolkit for financial research hypotheses."""

    def descriptive_statistics(self, values: FloatArrayLike, name: str = "series") -> Dict[str, Any]:
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        n = int(arr.size)
        if n == 0:
            return {"name": name, "n": 0, "error": "No finite observations."}

        mean = float(np.mean(arr))
        median = float(np.median(arr))
        std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
        q05, q25, q75, q95 = [float(x) for x in np.quantile(arr, [0.05, 0.25, 0.75, 0.95])]

        skew = 0.0
        kurt_excess = 0.0
        jb_stat = 0.0
        jb_p = 1.0
        if n > 2 and std > 1e-12:
            centered = arr - mean
            m2 = float(np.mean(centered ** 2))
            m3 = float(np.mean(centered ** 3))
            m4 = float(np.mean(centered ** 4))
            skew = m3 / (m2 ** 1.5)
            kurt_excess = (m4 / (m2 ** 2)) - 3.0
            jb_stat = (n / 6.0) * (skew ** 2 + 0.25 * (kurt_excess ** 2))
            jb_p = chi2_upper_tail_p(jb_stat, df=2)

        return {
            "name": name,
            "n": n,
            "mean": round(mean, 6),
            "median": round(median, 6),
            "std": round(std, 6),
            "min": round(float(np.min(arr)), 6),
            "max": round(float(np.max(arr)), 6),
            "q05": round(q05, 6),
            "q25": round(q25, 6),
            "q75": round(q75, 6),
            "q95": round(q95, 6),
            "iqr": round(q75 - q25, 6),
            "skewness": round(skew, 4),
            "excess_kurtosis": round(kurt_excess, 4),
            "jarque_bera_stat": round(jb_stat, 4),
            "jarque_bera_p_value": round(jb_p, 6),
            "is_normal_at_05": bool(jb_p >= 0.05) if n >= 20 else None,
        }

    def correlation_analysis(
        self,
        x: Sequence[float],
        y: Sequence[float],
        hypothesis: Optional[HypothesisSpec] = None,
    ) -> StatisticalTestResult:
        """Computes Pearson r and Spearman rho with exact t-test p-value and Fisher-z CI."""
        xa = np.asarray(x, dtype=float)
        ya = np.asarray(y, dtype=float)
        mask = np.isfinite(xa) & np.isfinite(ya)
        xa, ya = xa[mask], ya[mask]
        n = int(len(xa))

        spec = hypothesis or HypothesisSpec(
            research_question="Linear/monotonic statistical association between X and Y",
            null_hypothesis="Correlation coefficient rho = 0",
            alternative_hypothesis="Correlation coefficient rho != 0",
            dataset_definition="Aligned pairwise finite observations",
            measurement_period="Sample window",
            feature_definitions=["X", "Y"],
            statistical_method="Pearson r & Spearman rho with Fisher-z 95% CI",
        )

        if n < 4 or np.std(xa) < 1e-12 or np.std(ya) < 1e-12:
            return StatisticalTestResult(
                hypothesis=spec,
                sample_size=n,
                test_statistic=0.0,
                p_value=1.0,
                effect_size=0.0,
                effect_size_metric="pearson_r",
                confidence_interval_low=-1.0,
                confidence_interval_high=1.0,
                assumptions=["Continuous paired observations"],
                statistical_limitations=["Insufficient sample size or zero variance for correlation testing."],
                conclusion="Inconclusive: sample size < 4 or zero variance.",
                reject_null=False,
            )

        r = float(np.corrcoef(xa, ya)[0, 1])
        r = max(-0.999999, min(0.999999, r))
        rx = pd.Series(xa).rank().to_numpy()
        ry = pd.Series(ya).rank().to_numpy()
        spearman = float(np.corrcoef(rx, ry)[0, 1])

        df = n - 2
        t_stat = r * math.sqrt(df / max(1e-12, 1.0 - r * r))
        p_val = student_t_two_tailed_p(t_stat, df)

        z = 0.5 * math.log((1.0 + r) / (1.0 - r))
        se_z = 1.0 / math.sqrt(n - 3)
        ci_low = math.tanh(z - 1.96 * se_z)
        ci_high = math.tanh(z + 1.96 * se_z)

        return StatisticalTestResult(
            hypothesis=spec,
            sample_size=n,
            test_statistic=round(t_stat, 4),
            p_value=round(p_val, 6),
            effect_size=round(r, 4),
            effect_size_metric="pearson_r",
            confidence_interval_low=round(ci_low, 4),
            confidence_interval_high=round(ci_high, 4),
            assumptions=[
                "Independent pairwise draws or weak serial dependence",
                "Finite fourth moments; linear relationship for Pearson r",
            ],
            statistical_limitations=[
                "Correlation does not imply causation.",
                f"Spearman rank correlation = {spearman:.4f}; divergence suggests non-linearity or outlier sensitivity.",
            ],
            conclusion=f"Pearson r={r:.4f}, Spearman rho={spearman:.4f}, p={p_val:.4f} (n={n}).",
            reject_null=bool(p_val < spec.alpha and n >= 10),
            reproducibility_metadata={"spearman_rho": round(spearman, 4)},
        )

    def one_sample_t_test(
        self,
        sample: FloatArrayLike,
        pop_mean: float = 0.0,
        hypothesis: Optional[HypothesisSpec] = None,
    ) -> StatisticalTestResult:
        """One-sample Student's t-test with Cohen's d and 95% confidence interval."""
        arr = np.asarray(sample, dtype=float)
        arr = arr[np.isfinite(arr)]
        n = int(len(arr))

        spec = hypothesis or HypothesisSpec(
            research_question=f"Does the population mean differ from {pop_mean}?",
            null_hypothesis=f"mu = {pop_mean}",
            alternative_hypothesis=f"mu != {pop_mean}",
            dataset_definition="Provided finite observation vector",
            measurement_period="Sample window",
            feature_definitions=["target_metric"],
            statistical_method="One-sample Student t-test",
        )

        if n < 2:
            return StatisticalTestResult(
                hypothesis=spec,
                sample_size=n,
                test_statistic=0.0,
                p_value=1.0,
                effect_size=0.0,
                effect_size_metric="cohens_d",
                confidence_interval_low=0.0,
                confidence_interval_high=0.0,
                statistical_limitations=["Sample size < 2 cannot estimate variance."],
                conclusion="Inconclusive due to n < 2.",
                reject_null=False,
            )

        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1))
        se = std / math.sqrt(n)
        t_stat = (mean - pop_mean) / se if se > 1e-12 else 0.0
        df = n - 1
        p_val = student_t_two_tailed_p(t_stat, df)
        t_crit = student_t_critical_approx(df, spec.alpha)
        ci_low = mean - t_crit * se
        ci_high = mean + t_crit * se
        cohens_d = (mean - pop_mean) / std if std > 1e-12 else 0.0

        limitations = ["Assumes approximate normality of sample mean (CLT requires n >= 30 for skewed returns)."]
        if n < 30:
            limitations.append(f"Small sample warning: n={n} < 30 reduces statistical power and robustness to fat tails.")

        return StatisticalTestResult(
            hypothesis=spec,
            sample_size=n,
            test_statistic=round(t_stat, 4),
            p_value=round(p_val, 6),
            effect_size=round(cohens_d, 4),
            effect_size_metric="cohens_d",
            confidence_interval_low=round(ci_low, 6),
            confidence_interval_high=round(ci_high, 6),
            confidence_level=1.0 - spec.alpha,
            assumptions=["I.I.D. observations or negligible serial autocorrelation", "Finite variance"],
            statistical_limitations=limitations,
            conclusion=f"Mean={mean:.6f}, t={t_stat:.3f}, p={p_val:.4f}, Cohen's d={cohens_d:.3f} (n={n}).",
            reject_null=bool(p_val < spec.alpha),
            reproducibility_metadata={"mean": round(mean, 6), "std": round(std, 6), "df": df},
        )

    def welch_two_sample_test(
        self,
        group_a: FloatArrayLike,
        group_b: FloatArrayLike,
        hypothesis: Optional[HypothesisSpec] = None,
    ) -> StatisticalTestResult:
        """Welch's unequal-variance t-test comparing two conditional distributions."""
        a = np.asarray(group_a, dtype=float)
        b = np.asarray(group_b, dtype=float)
        a = a[np.isfinite(a)]
        b = b[np.isfinite(b)]
        na, nb = int(len(a)), int(len(b))

        spec = hypothesis or HypothesisSpec(
            research_question="Do two conditional regimes/groups exhibit distinct mean outcomes?",
            null_hypothesis="mu_A - mu_B = 0",
            alternative_hypothesis="mu_A - mu_B != 0",
            dataset_definition="Two independent or separated conditional sample groups",
            measurement_period="Sample window",
            feature_definitions=["group_a", "group_b"],
            statistical_method="Welch unequal-variance two-sample t-test",
        )

        if na < 2 or nb < 2:
            return StatisticalTestResult(
                hypothesis=spec,
                sample_size=na + nb,
                test_statistic=0.0,
                p_value=1.0,
                effect_size=0.0,
                effect_size_metric="hedges_g",
                confidence_interval_low=0.0,
                confidence_interval_high=0.0,
                statistical_limitations=["Insufficient observations in one or both groups."],
                conclusion="Inconclusive.",
                reject_null=False,
            )

        ma, mb = float(np.mean(a)), float(np.mean(b))
        va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
        se2 = (va / na) + (vb / nb)
        se = math.sqrt(max(1e-24, se2))
        diff = ma - mb
        t_stat = diff / se if se > 1e-12 else 0.0

        num = se2 ** 2
        den = ((va / na) ** 2) / (na - 1) + ((vb / nb) ** 2) / (nb - 1)
        df = num / max(1e-24, den)
        p_val = student_t_two_tailed_p(t_stat, df)
        t_crit = student_t_critical_approx(df, spec.alpha)

        pooled_sd = math.sqrt(((na - 1) * va + (nb - 1) * vb) / max(1, na + nb - 2))
        d = diff / pooled_sd if pooled_sd > 1e-12 else 0.0
        correction = 1.0 - (3.0 / max(1.0, 4.0 * (na + nb) - 9.0))
        hedges_g = d * correction

        return StatisticalTestResult(
            hypothesis=spec,
            sample_size=na + nb,
            test_statistic=round(t_stat, 4),
            p_value=round(p_val, 6),
            effect_size=round(hedges_g, 4),
            effect_size_metric="hedges_g",
            confidence_interval_low=round(diff - t_crit * se, 6),
            confidence_interval_high=round(diff + t_crit * se, 6),
            confidence_level=1.0 - spec.alpha,
            assumptions=["Between-group independence", "Does not require equal variances"],
            statistical_limitations=[
                f"Group sizes: n_A={na}, n_B={nb}; extreme class imbalance lowers power.",
                "Financial time-series groups may have residual serial correlation.",
            ],
            conclusion=f"Diff={diff:.6f}, t={t_stat:.3f}, df={df:.1f}, p={p_val:.4f}, Hedges g={hedges_g:.3f}.",
            reject_null=bool(p_val < spec.alpha),
            reproducibility_metadata={"mean_a": round(ma, 6), "mean_b": round(mb, 6), "n_a": na, "n_b": nb},
        )

    def mann_whitney_u_test(
        self,
        group_a: FloatArrayLike,
        group_b: FloatArrayLike,
    ) -> Dict[str, Any]:
        """Non-parametric Mann-Whitney U rank test with tie correction."""
        a = np.asarray(group_a, dtype=float)
        b = np.asarray(group_b, dtype=float)
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        na, nb = len(a), len(b)
        if na < 2 or nb < 2:
            return {"u_statistic": 0.0, "z_statistic": 0.0, "p_value": 1.0, "rank_biserial_r": 0.0}

        combined = np.concatenate([a, b])
        ranks = pd.Series(combined).rank(method="average").to_numpy()
        r_a = float(np.sum(ranks[:na]))
        u_a = r_a - na * (na + 1) / 2.0
        u_b = na * nb - u_a
        u = min(u_a, u_b)

        n = na + nb
        _, counts = np.unique(combined, return_counts=True)
        tie_term = float(np.sum(counts ** 3 - counts)) / (n * (n - 1)) if n > 1 else 0.0
        mean_u = na * nb / 2.0
        sd_u = math.sqrt((na * nb / 12.0) * max(1e-12, (n + 1) - tie_term))
        z = (u_a - mean_u) / sd_u if sd_u > 1e-12 else 0.0
        p_val = normal_two_tailed_p(z)
        rank_biserial = 1.0 - (2.0 * u / (na * nb))

        return {
            "u_statistic": round(u, 4),
            "u_group_a": round(u_a, 4),
            "u_group_b": round(u_b, 4),
            "z_statistic": round(z, 4),
            "p_value": round(p_val, 6),
            "rank_biserial_r": round(rank_biserial, 4),
            "n_a": int(na),
            "n_b": int(nb),
        }

    def conditional_return_analysis(
        self,
        returns: FloatArrayLike,
        condition_mask: Union[Sequence[bool], np.ndarray, pd.Series],
        condition_name: str = "Condition",
    ) -> Dict[str, Any]:
        """Compares forward return distributions when condition holds vs when it does not."""
        r = np.asarray(returns, dtype=float)
        m = np.asarray(condition_mask, dtype=bool)
        finite = np.isfinite(r)
        r_on = r[m & finite]
        r_off = r[(~m) & finite]

        welch = self.welch_two_sample_test(r_on, r_off)
        mw = self.mann_whitney_u_test(r_on, r_off)

        return {
            "condition_name": condition_name,
            "active_stats": self.descriptive_statistics(r_on, name=f"{condition_name}_TRUE"),
            "inactive_stats": self.descriptive_statistics(r_off, name=f"{condition_name}_FALSE"),
            "active_positive_rate": round(float(np.mean(r_on > 0)), 4) if len(r_on) > 0 else None,
            "inactive_positive_rate": round(float(np.mean(r_off > 0)), 4) if len(r_off) > 0 else None,
            "welch_t_test": welch.model_dump(),
            "mann_whitney_u": mw,
        }

    def bootstrap_confidence_interval(
        self,
        values: Sequence[float],
        statistic_fn: str = "mean",
        n_resamples: int = 1000,
        block_size: int = 1,
        confidence_level: float = 0.95,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Seeded IID or circular-block bootstrap CI for financial time-series metrics."""
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        n = len(arr)
        if n < 5:
            return {"error": "Need at least 5 observations for bootstrap.", "n": n}

        rng = np.random.default_rng(seed)

        def _stat(x: np.ndarray) -> float:
            if statistic_fn == "median":
                return float(np.median(x))
            if statistic_fn == "sharpe":
                sd = float(np.std(x, ddof=1))
                return float(np.mean(x) / sd * math.sqrt(252)) if sd > 1e-12 else 0.0
            return float(np.mean(x))

        point_est = _stat(arr)
        boot_vals = np.empty(n_resamples, dtype=float)

        b_len = max(1, min(block_size, n))
        for i in range(n_resamples):
            if b_len == 1:
                sample = rng.choice(arr, size=n, replace=True)
            else:
                num_blocks = math.ceil(n / b_len)
                starts = rng.integers(0, n, size=num_blocks)
                indices = np.concatenate([np.arange(s, s + b_len) % n for s in starts])[:n]
                sample = arr[indices]
            boot_vals[i] = _stat(sample)

        alpha = 1.0 - confidence_level
        ci_low = float(np.quantile(boot_vals, alpha / 2.0))
        ci_high = float(np.quantile(boot_vals, 1.0 - alpha / 2.0))

        return {
            "statistic": statistic_fn,
            "n": n,
            "n_resamples": n_resamples,
            "block_size": b_len,
            "seed": seed,
            "point_estimate": round(point_est, 6),
            "bootstrap_mean": round(float(np.mean(boot_vals)), 6),
            "bootstrap_se": round(float(np.std(boot_vals, ddof=1)), 6),
            "ci_low": round(ci_low, 6),
            "ci_high": round(ci_high, 6),
            "confidence_level": confidence_level,
        }

    def ols_regression(
        self,
        y: FloatArrayLike,
        X: pd.DataFrame | np.ndarray,
        feature_names: Optional[List[str]] = None,
        hac_lags: Optional[int] = None,
    ) -> Dict[str, Any]:
        """OLS regression with White/MacKinnon HC3 or Newey-West HAC covariance matrix."""
        y_arr = np.asarray(y, dtype=float)
        if isinstance(X, pd.DataFrame):
            names = list(X.columns)
            X_mat = X.to_numpy(dtype=float)
        else:
            X_mat = np.asarray(X, dtype=float)
            if X_mat.ndim == 1:
                X_mat = X_mat.reshape(-1, 1)
            names = feature_names or [f"x_{i}" for i in range(X_mat.shape[1])]

        valid = np.isfinite(y_arr) & np.all(np.isfinite(X_mat), axis=1)
        y_arr = y_arr[valid]
        X_mat = X_mat[valid]
        n, k = X_mat.shape
        if n <= k + 2:
            return {"error": f"Insufficient observations ({n}) for {k} regressors."}

        X_design = np.column_stack([np.ones(n), X_mat])
        all_names = ["intercept"] + names
        beta, _, _, _ = np.linalg.lstsq(X_design, y_arr, rcond=None)
        y_hat = X_design @ beta
        resid = y_arr - y_hat

        tss = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        rss = float(np.sum(resid ** 2))
        r2 = 1.0 - (rss / tss) if tss > 1e-12 else 0.0
        adj_r2 = 1.0 - ((1.0 - r2) * (n - 1) / (n - k - 1)) if (n - k - 1) > 0 else 0.0

        xtx_inv = np.linalg.pinv(X_design.T @ X_design)
        if hac_lags is not None and hac_lags > 0:
            # Newey-West Bartlett-kernel HAC covariance for overlapping multi-bar horizons
            eff_lags = min(int(hac_lags), max(1, n // 3))
            xe = X_design * resid[:, None]
            meat = xe.T @ xe
            for lag in range(1, eff_lags + 1):
                w_l = 1.0 - (lag / (eff_lags + 1.0))
                gamma_l = xe[lag:].T @ xe[:-lag]
                meat += w_l * (gamma_l + gamma_l.T)
            cov_mat = (n / max(1, n - k - 1)) * (xtx_inv @ meat @ xtx_inv)
            cov_method = f"Newey-West HAC (lags={eff_lags})"
        else:
            # HC3 sandwich covariance: (X'X)^-1 (X' diag(e_i^2 / (1-h_ii)^2) X) (X'X)^-1
            hat_diag = np.sum((X_design @ xtx_inv) * X_design, axis=1)
            hat_denom = np.clip(1.0 - hat_diag, 1e-4, None)
            weights = (resid ** 2) / (hat_denom ** 2)
            meat = X_design.T @ (weights[:, None] * X_design)
            cov_mat = xtx_inv @ meat @ xtx_inv
            cov_method = "MacKinnon-White HC3"
        se_robust = np.sqrt(np.clip(np.diag(cov_mat), 1e-24, None))

        df = n - k - 1
        coeffs = []
        for idx, nm in enumerate(all_names):
            t_val = float(beta[idx] / se_robust[idx]) if se_robust[idx] > 1e-12 else 0.0
            p_val = student_t_two_tailed_p(t_val, df)
            coeffs.append({
                "feature": nm,
                "estimate": round(float(beta[idx]), 6),
                "hc3_se": round(float(se_robust[idx]), 6),
                "robust_se": round(float(se_robust[idx]), 6),
                "t_stat": round(t_val, 4),
                "p_value": round(p_val, 6),
            })

        return {
            "n": int(n),
            "r_squared": round(r2, 4),
            "adj_r_squared": round(adj_r2, 4),
            "residual_std": round(math.sqrt(rss / max(1, df)), 6),
            "covariance_method": cov_method,
            "coefficients": coeffs,
            "assumptions": [
                "Linearity in parameters",
                "No perfect multicollinearity",
                f"Standard errors estimated via {cov_method}",
            ],
        }

    def volatility_analysis(self, returns: Sequence[float], ewma_lambda: float = 0.94, periods_per_year: int = 252) -> Dict[str, Any]:
        """Analyzes realized volatility, EWMA volatility, and Lo-MacKinlay variance ratio."""
        r = np.asarray(returns, dtype=float)
        r = r[np.isfinite(r)]
        n = len(r)
        if n < 10:
            return {"error": "Need >= 10 return observations for volatility diagnostics."}

        realized_std = float(np.std(r, ddof=1))
        ann_vol = realized_std * math.sqrt(periods_per_year)

        ewma_var = float(np.var(r[: min(20, n)], ddof=1)) if n > 1 else 0.0
        for val in r:
            ewma_var = ewma_lambda * ewma_var + (1.0 - ewma_lambda) * (float(val) ** 2)
        ewma_ann_vol = math.sqrt(max(0.0, ewma_var) * periods_per_year)

        # Volatility clustering (lag-1 autocorrelation of squared returns)
        r2 = r ** 2
        r2_centered = r2 - np.mean(r2)
        denom = float(np.sum(r2_centered ** 2))
        sq_acf1 = float(np.sum(r2_centered[1:] * r2_centered[:-1]) / denom) if denom > 1e-18 else 0.0

        # Variance ratio VR(q=5)
        q = 5
        vr_q5 = 1.0
        if n > q + 5:
            var1 = float(np.var(r, ddof=1))
            agg = pd.Series(r).rolling(q).sum().dropna().to_numpy()
            var_q = float(np.var(agg, ddof=1))
            vr_q5 = (var_q / (q * var1)) if var1 > 1e-18 else 1.0

        return {
            "n": n,
            "periods_per_year": periods_per_year,
            "realized_std": round(realized_std, 6),
            "annualized_volatility_pct": round(ann_vol * 100.0, 2),
            "ewma_annualized_volatility_pct": round(ewma_ann_vol * 100.0, 2),
            "squared_return_acf1": round(sq_acf1, 4),
            "variance_ratio_q5": round(vr_q5, 4),
        }

    def autocorrelation_analysis(self, values: Sequence[float], max_lag: int = 10) -> Dict[str, Any]:
        """Computes sample ACF up to max_lag and Ljung-Box Q statistic."""
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        n = len(arr)
        max_lag = min(max_lag, max(1, n // 4))
        if n < 8:
            return {"error": "Need >= 8 observations for autocorrelation analysis."}

        centered = arr - np.mean(arr)
        denom = float(np.sum(centered ** 2))
        acf: Dict[int, float] = {}
        q_stat = 0.0
        for k in range(1, max_lag + 1):
            num = float(np.sum(centered[k:] * centered[:-k]))
            rk = num / denom if denom > 1e-18 else 0.0
            acf[k] = round(rk, 4)
            q_stat += (rk ** 2) / (n - k)
        q_stat *= n * (n + 2)
        lb_p = chi2_upper_tail_p(q_stat, df=max_lag)

        return {
            "n": n,
            "max_lag": max_lag,
            "acf": acf,
            "ljung_box_q": round(q_stat, 4),
            "ljung_box_p_value": round(lb_p, 6),
            "serial_dependence_detected_at_05": bool(lb_p < 0.05),
        }

    def adf_stationarity_test(self, series: FloatArrayLike, lags: int = 1) -> Dict[str, Any]:
        """Augmented Dickey-Fuller unit-root test with exact statsmodels MacKinnon p-values when available."""
        y = np.asarray(series, dtype=float)
        y = y[np.isfinite(y)]
        n = len(y)
        lags = max(0, min(lags, max(0, (n // 5) - 1)))
        if n < lags + 10:
            return {"error": "Insufficient observations for ADF test.", "n": n}

        dy = np.diff(y)
        y_lag1 = y[:-1]

        rows_y = dy[lags:]
        cols = [np.ones(len(rows_y)), y_lag1[lags:]]
        for j in range(1, lags + 1):
            cols.append(dy[lags - j : len(dy) - j])
        X = np.column_stack(cols)

        beta, _, _, _ = np.linalg.lstsq(X, rows_y, rcond=None)
        resid = rows_y - X @ beta
        df = max(1, len(rows_y) - X.shape[1])
        sigma2 = float(np.sum(resid ** 2)) / df
        cov = sigma2 * np.linalg.pinv(X.T @ X)
        se_gamma = math.sqrt(max(1e-24, cov[1, 1]))
        gamma = float(beta[1])
        adf_stat = gamma / se_gamma

        try:
            from statsmodels.tsa.stattools import adfuller  # type: ignore

            try:
                sm_res = adfuller(
                    y, maxlag=lags, autolag=None, regression="c", result_object=False
                )
            except TypeError:
                sm_res = adfuller(y, maxlag=lags, autolag=None, regression="c")
            sm_stat, sm_p, _, nobs, sm_crit = sm_res[:5]
            adf_stat = float(sm_stat)
            approx_p = float(sm_p)
            crit = {str(k): round(float(v), 4) for k, v in sm_crit.items()}
            stationary_05 = adf_stat < float(sm_crit.get("5%", -2.86))
            method_note = "MacKinnon (1994/2010) response surface via statsmodels"
            n_used = int(nobs)
        except Exception:
            crit = {"1%": -3.43, "5%": -2.86, "10%": -2.57}
            stationary_05 = adf_stat < crit["5%"]
            if adf_stat <= -3.43:
                approx_p = 0.005
            elif adf_stat <= -2.86:
                approx_p = 0.01 + 0.04 * ((adf_stat + 3.43) / 0.57)
            elif adf_stat <= -2.57:
                approx_p = 0.05 + 0.05 * ((adf_stat + 2.86) / 0.29)
            else:
                approx_p = min(0.99, 0.10 + 0.40 * max(0.0, (adf_stat + 2.57) / 2.57))
            method_note = "Asymptotic MacKinnon piecewise approximation (statsmodels unavailable)"
            n_used = int(len(rows_y))

        return {
            "n_used": n_used,
            "lags": lags,
            "gamma_coeff": round(gamma, 6),
            "adf_statistic": round(adf_stat, 4),
            "critical_values_mackinnon": crit,
            "approx_p_value": round(approx_p, 6),
            "is_stationary_at_05": bool(stationary_05),
            "limitations": [method_note, "Finite-sample size distortions apply when n < 50."],
        }

    def engle_granger_cointegration(
        self,
        series_a: FloatArrayLike,
        series_b: FloatArrayLike,
        lags: int = 1,
    ) -> Dict[str, Any]:
        """Two-step Engle-Granger cointegration study with finite-sample MacKinnon response critical value."""
        a = np.asarray(series_a, dtype=float)
        b = np.asarray(series_b, dtype=float)
        mask = np.isfinite(a) & np.isfinite(b)
        a, b = a[mask], b[mask]
        n_obs = len(a)
        if n_obs < 25:
            return {"error": "Need at least 25 aligned observations for Engle-Granger cointegration."}

        X = np.column_stack([np.ones(n_obs), b])
        beta, _, _, _ = np.linalg.lstsq(X, a, rcond=None)
        alpha, hedge_ratio = float(beta[0]), float(beta[1])
        spread = a - (alpha + hedge_ratio * b)

        adf = self.adf_stationarity_test(spread, lags=lags)
        # MacKinnon (2010) 2-variable 5% finite-sample response surface (constant, no trend)
        eg_crit_05 = -3.3377 - (5.967 / n_obs) - (8.98 / (n_obs ** 2))
        stat = float(adf.get("adf_statistic", 0.0))
        gamma = float(adf.get("gamma_coeff", 0.0))
        half_life = (-math.log(2.0) / math.log(1.0 + gamma)) if -1.0 < gamma < 0.0 else None

        return {
            "n": int(n_obs),
            "intercept": round(alpha, 6),
            "hedge_ratio": round(hedge_ratio, 6),
            "residual_adf_statistic": stat,
            "engle_granger_5pct_critical": round(eg_crit_05, 4),
            "is_cointegrated_at_05": bool(stat < eg_crit_05),
            "spread_mean": round(float(np.mean(spread)), 6),
            "spread_std": round(float(np.std(spread, ddof=1)), 6),
            "half_life_bars": round(half_life, 2) if half_life is not None else None,
            "limitations": [
                "Cointegration estimated in-sample; out-of-sample stability must be re-tested before spread modeling.",
                "Sensitive to direction of regression normalization.",
            ],
        }

    @staticmethod
    def multiple_testing_correction(
        p_values: Sequence[float],
        method: str = "benjamini_hochberg",
        alpha: float = 0.05,
    ) -> Dict[str, Any]:
        """Adjusts raw p-values for family-wise error rate or false discovery rate."""
        raw = [min(1.0, max(0.0, float(p))) for p in p_values]
        m = len(raw)
        if m == 0:
            return {"method": method, "adjusted_p_values": [], "rejected": []}

        method_clean = method.lower()
        if method_clean == "bonferroni":
            adj = [min(1.0, p * m) for p in raw]
        elif method_clean == "holm":
            order = sorted(range(m), key=lambda i: raw[i])
            adj = [1.0] * m
            running_max = 0.0
            for rank, orig_idx in enumerate(order):
                val = min(1.0, raw[orig_idx] * (m - rank))
                running_max = max(running_max, val)
                adj[orig_idx] = running_max
        else:
            # Benjamini-Hochberg FDR
            order = sorted(range(m), key=lambda i: raw[i], reverse=True)
            adj = [1.0] * m
            running_min = 1.0
            for idx_rev, orig_idx in enumerate(order):
                rank = m - idx_rev
                val = min(1.0, raw[orig_idx] * m / rank)
                running_min = min(running_min, val)
                adj[orig_idx] = running_min
            method_clean = "benjamini_hochberg"

        return {
            "method": method_clean,
            "alpha": alpha,
            "num_hypotheses": m,
            "raw_p_values": [round(p, 6) for p in raw],
            "adjusted_p_values": [round(p, 6) for p in adj],
            "rejected": [bool(p < alpha) for p in adj],
        }

    def bayesian_beta_binomial(
        self,
        successes: int,
        trials: int,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Conjugate Beta-Binomial Bayesian posterior analysis for hit/win rates."""
        post_alpha = prior_alpha + successes
        post_beta = prior_beta + max(0, trials - successes)
        post_mean = post_alpha / (post_alpha + post_beta)
        post_var = (post_alpha * post_beta) / (((post_alpha + post_beta) ** 2) * (post_alpha + post_beta + 1.0))

        rng = np.random.default_rng(seed)
        draws = rng.beta(post_alpha, post_beta, size=5000)
        ci_low, ci_high = [float(x) for x in np.quantile(draws, [0.025, 0.975])]
        prob_gt_half = float(np.mean(draws > 0.5))

        return {
            "model": "Beta-Binomial Conjugate",
            "prior": {"alpha": prior_alpha, "beta": prior_beta},
            "observed": {"successes": successes, "trials": trials},
            "posterior": {"alpha": post_alpha, "beta": post_beta},
            "posterior_mean": round(post_mean, 4),
            "posterior_std": round(math.sqrt(post_var), 4),
            "credible_interval_95": [round(ci_low, 4), round(ci_high, 4)],
            "prob_rate_above_50pct": round(prob_gt_half, 4),
        }

    def bayesian_normal_mean(
        self,
        observations: Sequence[float],
        prior_mean: float = 0.0,
        prior_std: float = 0.01,
    ) -> Dict[str, Any]:
        """Conjugate Normal-Normal posterior for expected return magnitude."""
        arr = np.asarray(observations, dtype=float)
        arr = arr[np.isfinite(arr)]
        n = len(arr)
        if n < 2:
            return {"error": "Need >= 2 observations for Bayesian Normal update."}

        sample_mean = float(np.mean(arr))
        sample_var = max(1e-12, float(np.var(arr, ddof=1)))
        prior_prec = 1.0 / max(1e-12, prior_std ** 2)
        like_prec = n / sample_var

        post_prec = prior_prec + like_prec
        post_var = 1.0 / post_prec
        post_std = math.sqrt(post_var)
        post_mean = (prior_prec * prior_mean + like_prec * sample_mean) / post_prec

        ci_low = post_mean - 1.96 * post_std
        ci_high = post_mean + 1.96 * post_std
        prob_gt_zero = 1.0 - 0.5 * math.erfc(post_mean / (post_std * math.sqrt(2.0)))

        return {
            "model": "Normal-Normal Conjugate",
            "n": n,
            "prior_mean": prior_mean,
            "prior_std": prior_std,
            "sample_mean": round(sample_mean, 6),
            "posterior_mean": round(post_mean, 6),
            "posterior_std": round(post_std, 6),
            "credible_interval_95": [round(ci_low, 6), round(ci_high, 6)],
            "prob_mean_positive": round(prob_gt_zero, 4),
        }
