"""Chronological Market Regime Research Engine for Indian Equities.

Evaluates market states (High/Low Volatility, Trending, Sideways, High Volume,
Market Stress) strictly chronologically using only past observations up to time t.
Supports Rule/Quantile classification, Diagonal Gaussian Mixture EM, Causal
Forward-Filtered Gaussian HMM, K-Means clustering, and Bayesian regime updates.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from ..core.research_models import RegimeObservation


class MarketRegimeEngine:
    """Chronological statistical regime detector without future-observation smoothing."""

    def __init__(self, random_seed: int = 42, vol_lookback: int = 60, periods_per_year: int = 252):
        self.random_seed = random_seed
        self.vol_lookback = vol_lookback
        self.periods_per_year = periods_per_year

    def classify_series_chronological(
        self,
        df: pd.DataFrame,
        symbol: str = "^NSEI",
    ) -> List[RegimeObservation]:
        """Classifies each bar strictly from history available up to and including that bar."""
        if df.empty or "close" not in df.columns:
            return []

        close = df["close"].astype(float)
        vol_col = df["volume"].astype(float) if "volume" in df.columns else pd.Series(0.0, index=df.index)
        log_ret = np.log(close / close.shift(1)).fillna(0.0)
        ann = math.sqrt(self.periods_per_year)
        realized_vol = log_ret.rolling(20, min_periods=5).std().fillna(0.0) * ann
        trend_ret = close.pct_change(20).fillna(0.0)

        vol_mean = vol_col.rolling(20, min_periods=5).mean()
        vol_std = vol_col.rolling(20, min_periods=5).std().replace(0, np.nan)
        vol_z = ((vol_col - vol_mean) / vol_std).fillna(0.0)

        observations: List[RegimeObservation] = []
        prior_probs = {"LOW_VOL": 0.34, "SIDEWAYS": 0.33, "HIGH_VOL": 0.33}

        for i in range(len(df)):
            ts = df.index[i]
            rv = float(realized_vol.iloc[i])
            tr = float(trend_ret.iloc[i])
            vz = float(vol_z.iloc[i])

            # Causal percentile thresholds up to bar i only
            hist_rv = realized_vol.iloc[max(0, i - self.vol_lookback) : i + 1]
            q33 = float(hist_rv.quantile(0.33)) if len(hist_rv) >= 10 else rv
            q75 = float(hist_rv.quantile(0.75)) if len(hist_rv) >= 10 else rv
            q95 = float(hist_rv.quantile(0.95)) if len(hist_rv) >= 20 else q75 * 1.3

            # Bayesian simple smoothing over likelihood ratios
            if rv > max(q95, 0.30) and tr < -0.04:
                label = "MARKET_STRESS"
                lik = {"LOW_VOL": 0.05, "SIDEWAYS": 0.15, "HIGH_VOL": 0.80}
            elif rv > q75 and rv > 0.18:
                label = "HIGH_VOLATILITY"
                lik = {"LOW_VOL": 0.10, "SIDEWAYS": 0.25, "HIGH_VOL": 0.65}
            elif vz > 2.0:
                label = "HIGH_VOLUME"
                lik = {"LOW_VOL": 0.20, "SIDEWAYS": 0.35, "HIGH_VOL": 0.45}
            elif tr >= 0.035:
                label = "TRENDING_UP"
                lik = {"LOW_VOL": 0.45, "SIDEWAYS": 0.35, "HIGH_VOL": 0.20}
            elif tr <= -0.035:
                label = "TRENDING_DOWN"
                lik = {"LOW_VOL": 0.20, "SIDEWAYS": 0.30, "HIGH_VOL": 0.50}
            elif rv <= q33:
                label = "LOW_VOLATILITY"
                lik = {"LOW_VOL": 0.70, "SIDEWAYS": 0.25, "HIGH_VOL": 0.05}
            else:
                label = "SIDEWAYS"
                lik = {"LOW_VOL": 0.25, "SIDEWAYS": 0.60, "HIGH_VOL": 0.15}

            raw_post = {k: prior_probs[k] * 0.6 + lik[k] * 0.4 for k in prior_probs}
            norm = sum(raw_post.values())
            prior_probs = {k: round(v / norm, 4) for k, v in raw_post.items()}

            observations.append(
                RegimeObservation(
                    timestamp=pd.Timestamp(ts).to_pydatetime(),
                    symbol_or_index=symbol,
                    regime_label=label,  # type: ignore[arg-type]
                    method="chronological_bayesian_quantile",
                    probabilities=prior_probs,
                    realized_volatility_ann=round(rv, 4),
                    trend_slope=round(tr, 4),
                    volume_zscore=round(vz, 3),
                )
            )
        return observations

    def fit_gmm_diagonal(
        self,
        X_train: np.ndarray,
        n_components: int = 3,
        max_iter: int = 40,
    ) -> Dict[str, Any]:
        """Fits a diagonal Gaussian Mixture Model on historical training data via EM."""
        X = np.asarray(X_train, dtype=float)
        X = X[np.all(np.isfinite(X), axis=1)]
        if len(X) < n_components * 5:
            return {"error": "Insufficient training samples for GMM."}

        rng = np.random.default_rng(self.random_seed)
        n, d = X.shape
        init_idx = rng.choice(n, size=n_components, replace=False)
        means = X[init_idx].copy()
        variances = np.tile(np.var(X, axis=0) + 1e-4, (n_components, 1))
        weights = np.full(n_components, 1.0 / n_components)

        for _ in range(max_iter):
            log_prob = np.zeros((n, n_components))
            for k in range(n_components):
                var_k = np.clip(variances[k], 1e-6, None)
                diff = X - means[k]
                log_det = float(np.sum(np.log(2.0 * math.pi * var_k)))
                quad = np.sum((diff ** 2) / var_k, axis=1)
                log_prob[:, k] = np.log(max(weights[k], 1e-8)) - 0.5 * (log_det + quad)

            max_lp = np.max(log_prob, axis=1, keepdims=True)
            resp = np.exp(log_prob - max_lp)
            resp /= np.sum(resp, axis=1, keepdims=True)

            nk = np.sum(resp, axis=0)
            weights = nk / n
            for k in range(n_components):
                if nk[k] < 1e-4:
                    continue
                means[k] = np.sum(resp[:, k : k + 1] * X, axis=0) / nk[k]
                diff = X - means[k]
                variances[k] = np.sum(resp[:, k : k + 1] * (diff ** 2), axis=0) / nk[k] + 1e-5

        return {
            "n_components": n_components,
            "weights": weights,
            "means": means,
            "variances": variances,
        }

    @staticmethod
    def predict_gmm_causal(gmm_model: Dict[str, Any], X_obs: np.ndarray) -> np.ndarray:
        """Predicts state probabilities row-by-row independently without temporal smoothing leakage."""
        X = np.asarray(X_obs, dtype=float)
        k_cnt = int(gmm_model["n_components"])
        means = gmm_model["means"]
        variances = gmm_model["variances"]
        weights = gmm_model["weights"]

        log_prob = np.zeros((len(X), k_cnt))
        for k in range(k_cnt):
            var_k = np.clip(variances[k], 1e-6, None)
            diff = X - means[k]
            log_det = float(np.sum(np.log(2.0 * math.pi * var_k)))
            quad = np.sum((diff ** 2) / var_k, axis=1)
            log_prob[:, k] = np.log(max(weights[k], 1e-8)) - 0.5 * (log_det + quad)
        max_lp = np.max(log_prob, axis=1, keepdims=True)
        probs = np.exp(log_prob - max_lp)
        probs /= np.sum(probs, axis=1, keepdims=True)
        return probs

    def fit_gaussian_hmm_forward(
        self,
        obs_1d: np.ndarray,
        n_states: int = 2,
        n_iter: int = 25,
    ) -> Dict[str, Any]:
        """Fits a 1D Gaussian HMM via Baum-Welch and provides causal Forward-filter inference."""
        x = np.asarray(obs_1d, dtype=float)
        x = x[np.isfinite(x)]
        T = len(x)
        if T < n_states * 10:
            return {"error": "Need at least 20 observations for HMM fitting."}

        quantiles = np.quantile(x, np.linspace(0.2, 0.8, n_states))
        means = quantiles.copy()
        stds = np.full(n_states, max(1e-4, float(np.std(x))))
        pi = np.full(n_states, 1.0 / n_states)
        A = np.full((n_states, n_states), 0.1 / max(1, n_states - 1))
        np.fill_diagonal(A, 0.90)

        def _gauss_pdf(val: np.ndarray) -> np.ndarray:
            B = np.zeros((len(val), n_states))
            for k in range(n_states):
                sd = max(1e-5, stds[k])
                B[:, k] = np.exp(-0.5 * ((val - means[k]) / sd) ** 2) / (sd * math.sqrt(2.0 * math.pi))
            return np.clip(B, 1e-18, None)

        for _ in range(n_iter):
            B = _gauss_pdf(x)
            alpha = np.zeros((T, n_states))
            c = np.zeros(T)
            alpha[0] = pi * B[0]
            c[0] = max(1e-18, float(np.sum(alpha[0])))
            alpha[0] /= c[0]
            for t in range(1, T):
                alpha[t] = (alpha[t - 1] @ A) * B[t]
                c[t] = max(1e-18, float(np.sum(alpha[t])))
                alpha[t] /= c[t]

            beta = np.ones((T, n_states))
            for t in range(T - 2, -1, -1):
                beta[t] = A @ (B[t + 1] * beta[t + 1])
                s = max(1e-18, float(np.sum(beta[t])))
                beta[t] /= s

            gamma = alpha * beta
            gamma /= np.clip(np.sum(gamma, axis=1, keepdims=True), 1e-18, None)

            xi_sum = np.zeros((n_states, n_states))
            for t in range(T - 1):
                mat = (alpha[t][:, None] * A) * (B[t + 1][None, :] * beta[t + 1][None, :])
                denom = max(1e-18, float(np.sum(mat)))
                xi_sum += mat / denom

            pi = np.clip(gamma[0], 1e-4, None)
            pi /= np.sum(pi)
            A = np.clip(xi_sum / np.clip(np.sum(gamma[:-1], axis=0)[:, None], 1e-18, None), 1e-4, None)
            A /= np.sum(A, axis=1, keepdims=True)
            for k in range(n_states):
                w = gamma[:, k]
                w_sum = max(1e-8, float(np.sum(w)))
                means[k] = float(np.sum(w * x) / w_sum)
                stds[k] = math.sqrt(max(1e-6, float(np.sum(w * ((x - means[k]) ** 2)) / w_sum)))

        # Sort states ascending by std dev (Low Volatility -> High Volatility)
        order = np.argsort(stds)
        return {
            "n_states": n_states,
            "pi": pi[order],
            "transition_matrix": A[np.ix_(order, order)],
            "means": means[order],
            "stds": stds[order],
        }

    @staticmethod
    def filter_hmm_causal(hmm_model: Dict[str, Any], obs_1d: np.ndarray) -> np.ndarray:
        """Runs causal Forward filtering P(S_t | x_{1:t}) without backward smoothing leakage."""
        x = np.asarray(obs_1d, dtype=float)
        n_states = int(hmm_model["n_states"])
        pi = hmm_model["pi"]
        A = hmm_model["transition_matrix"]
        means = hmm_model["means"]
        stds = hmm_model["stds"]

        probs = np.zeros((len(x), n_states))
        belief = pi.copy()
        for t, val in enumerate(x):
            if not np.isfinite(val):
                probs[t] = belief
                continue
            em = np.array([
                math.exp(-0.5 * ((val - means[k]) / max(1e-5, stds[k])) ** 2) / (max(1e-5, stds[k]) * math.sqrt(2.0 * math.pi))
                for k in range(n_states)
            ])
            pred = belief if t == 0 else (belief @ A)
            unnorm = pred * np.clip(em, 1e-18, None)
            s = float(np.sum(unnorm))
            belief = unnorm / s if s > 1e-18 else belief
            probs[t] = belief
        return probs

    def fit_kmeans_regimes(self, X_train: np.ndarray, k: int = 3, max_iter: int = 30) -> Dict[str, Any]:
        """Fits deterministic K-Means standardization scaler and centroids strictly on X_train."""
        arr = np.asarray(X_train, dtype=float)
        arr = arr[np.all(np.isfinite(arr), axis=1)]
        if len(arr) < k * 3:
            return {"error": "Insufficient rows for K-Means."}
        mu = np.mean(arr, axis=0)
        sd_raw = np.std(arr, axis=0)
        sd = np.where(sd_raw > 1e-9, sd_raw, 1.0)
        Z = (arr - mu) / sd

        rng = np.random.default_rng(self.random_seed)
        centroids = Z[rng.choice(len(Z), size=k, replace=False)].copy()
        labels = np.zeros(len(Z), dtype=int)
        for _ in range(max_iter):
            dists = np.linalg.norm(Z[:, None, :] - centroids[None, :, :], axis=2)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for c in range(k):
                mask = labels == c
                if np.any(mask):
                    centroids[c] = np.mean(Z[mask], axis=0)

        order = np.argsort(np.linalg.norm(centroids, axis=1))
        remap = {int(old_idx): new_idx for new_idx, old_idx in enumerate(order)}
        ordered_labels = np.array([remap[int(lbl)] for lbl in labels], dtype=int)
        return {"k": k, "mean": mu, "std": sd, "centroids": centroids[order], "labels": ordered_labels}

    @staticmethod
    def predict_kmeans_causal(km_model: Dict[str, Any], X_obs: np.ndarray) -> np.ndarray:
        """Assigns K-Means regime IDs using pre-fitted train scaler/centroids (zero future leakage)."""
        if "error" in km_model:
            return np.zeros(len(X_obs), dtype=int)
        arr = np.asarray(X_obs, dtype=float)
        Z = (arr - km_model["mean"]) / km_model["std"]
        centroids = km_model["centroids"]
        dists = np.linalg.norm(Z[:, None, :] - centroids[None, :, :], axis=2)
        return np.argmin(dists, axis=1)

    def kmeans_regimes(self, X: np.ndarray, k: int = 3, max_iter: int = 30) -> Dict[str, Any]:
        """Single-window K-Means clustering wrapper (use fit_kmeans_regimes + predict_kmeans_causal for OOS)."""
        return self.fit_kmeans_regimes(X_train=X, k=k, max_iter=max_iter)
