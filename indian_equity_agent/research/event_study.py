"""Event Study Methodology Engine for Indian Equities.

Implements classic Campbell-Lo-MacKinlay / MacKinlay (1997) Market-Model Event Studies:
- Fits OLS market model alpha & beta strictly over a pre-event estimation window.
- Computes Abnormal Returns (AR) and Cumulative Abnormal Returns (CAR) over [t1, t2].
- Computes cross-sectional CAAR, t-statistic, BMP standardized test, and limitations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..core.research_models import HypothesisSpec, StatisticalTestResult
from .statistics import student_t_two_tailed_p


@dataclass
class EventWindowConfig:
    estimation_start: int = -90  # Relative trading bars before event
    estimation_end: int = -11
    event_start: int = -1
    event_end: int = 5
    min_estimation_obs: int = 30


class EventStudyEngine:
    """Chronological market-adjusted event study analyzer preventing look-ahead leakage."""

    def __init__(self, config: Optional[EventWindowConfig] = None):
        self.cfg = config or EventWindowConfig()

    def run_event_study(
        self,
        stock_returns_by_symbol: Dict[str, pd.Series],
        market_returns: pd.Series,
        events: List[Tuple[str, pd.Timestamp]],
        event_label: str = "corporate_event",
        alpha: float = 0.05,
    ) -> Dict[str, Any]:
        """Evaluates abnormal returns around (symbol, event_timestamp) occurrences.

        Args:
            stock_returns_by_symbol: Map symbol -> return Series indexed by Timestamp.
            market_returns: Benchmark index return Series indexed by Timestamp.
            events: List of (symbol, event_timestamp).
        """
        mkt = market_returns.dropna().sort_index()
        per_event_records: List[Dict[str, Any]] = []
        ar_matrix: List[np.ndarray] = []
        sar_list: List[float] = []

        w_len = self.cfg.event_end - self.cfg.event_start + 1

        for sym, ev_ts in events:
            if sym not in stock_returns_by_symbol:
                continue
            s_ret = stock_returns_by_symbol[sym].dropna().sort_index()
            aligned = pd.concat([s_ret.rename("stock"), mkt.rename("market")], axis=1).dropna()
            if aligned.empty:
                continue

            # Find closest bar at or after event timestamp
            pos = int(aligned.index.searchsorted(ev_ts))
            if pos >= len(aligned):
                continue

            est_lo = pos + self.cfg.estimation_start
            est_hi = pos + self.cfg.estimation_end
            ev_lo = pos + self.cfg.event_start
            ev_hi = pos + self.cfg.event_end

            if est_lo < 0 or ev_hi >= len(aligned) or est_hi <= est_lo:
                continue

            est_slice = aligned.iloc[est_lo : est_hi + 1]
            if len(est_slice) < self.cfg.min_estimation_obs:
                continue

            # OLS market model fit strictly on pre-event estimation window
            x = est_slice["market"].to_numpy(dtype=float)
            y = est_slice["stock"].to_numpy(dtype=float)
            X = np.column_stack([np.ones(len(x)), x])
            coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            alpha_hat, beta_hat = float(coeffs[0]), float(coeffs[1])

            est_resid = y - (alpha_hat + beta_hat * x)
            est_sigma = math.sqrt(float(np.sum(est_resid ** 2)) / max(1, len(est_resid) - 2))

            ev_slice = aligned.iloc[ev_lo : ev_hi + 1]
            if len(ev_slice) != w_len:
                continue

            expected_r = alpha_hat + beta_hat * ev_slice["market"].to_numpy(dtype=float)
            ar = ev_slice["stock"].to_numpy(dtype=float) - expected_r
            car = float(np.sum(ar))
            car_sigma = max(1e-8, est_sigma * math.sqrt(w_len))
            scar = car / car_sigma

            ar_matrix.append(ar)
            sar_list.append(scar)
            per_event_records.append({
                "symbol": sym,
                "event_timestamp": str(aligned.index[pos]),
                "alpha_hat": round(alpha_hat, 6),
                "beta_hat": round(beta_hat, 4),
                "est_sigma": round(est_sigma, 6),
                "car": round(car, 6),
                "standardized_car": round(scar, 4),
            })

        n_events = len(per_event_records)
        spec = HypothesisSpec(
            research_question=f"Does '{event_label}' generate abnormal returns over [{self.cfg.event_start}, +{self.cfg.event_end}]?",
            null_hypothesis="CAAR = 0 (no abnormal return relative to pre-event market model)",
            alternative_hypothesis="CAAR != 0",
            dataset_definition=f"Matched stock & benchmark returns for {len(events)} candidate events",
            measurement_period=f"Estimation [{self.cfg.estimation_start}, {self.cfg.estimation_end}] / Event [{self.cfg.event_start}, +{self.cfg.event_end}]",
            feature_definitions=["market_model_AR", "CAR", "SCAR"],
            statistical_method="Market Model Event Study (Cross-sectional t & BMP standardized test)",
            alpha=alpha,
        )

        if n_events < 2:
            test_res = StatisticalTestResult(
                hypothesis=spec,
                sample_size=n_events,
                test_statistic=0.0,
                p_value=1.0,
                effect_size=0.0,
                effect_size_metric="caar",
                confidence_interval_low=0.0,
                confidence_interval_high=0.0,
                statistical_limitations=["Fewer than 2 valid events with sufficient estimation history."],
                conclusion="Insufficient valid events for cross-sectional event study.",
                reject_null=False,
            )
            return {"test_result": test_res.model_dump(), "aar_curve": [], "caar_curve": [], "events": per_event_records}

        mat = np.vstack(ar_matrix)
        aar = np.mean(mat, axis=0)
        caar_curve = np.cumsum(aar)
        cars = np.array([r["car"] for r in per_event_records], dtype=float)
        caar = float(np.mean(cars))
        car_sd = float(np.std(cars, ddof=1))
        se_caar = car_sd / math.sqrt(n_events)
        t_cross = caar / se_caar if se_caar > 1e-12 else 0.0
        p_cross = student_t_two_tailed_p(t_cross, n_events - 1)

        # BMP standardized t-test across SCAR
        scars = np.asarray(sar_list, dtype=float)
        scar_sd = float(np.std(scars, ddof=1))
        t_bmp = (float(np.mean(scars)) / (scar_sd / math.sqrt(n_events))) if scar_sd > 1e-12 else 0.0
        p_bmp = student_t_two_tailed_p(t_bmp, n_events - 1)

        test_res = StatisticalTestResult(
            hypothesis=spec,
            sample_size=n_events,
            test_statistic=round(t_bmp, 4),
            p_value=round(p_bmp, 6),
            effect_size=round(caar, 6),
            effect_size_metric="CAAR",
            confidence_interval_low=round(caar - 1.96 * se_caar, 6),
            confidence_interval_high=round(caar + 1.96 * se_caar, 6),
            assumptions=[
                "Market model parameter stability between estimation and event windows",
                "Zero cross-event clustering distortion (same-day clustering deflates naive SEs)",
            ],
            statistical_limitations=[
                f"Cross-sectional t={t_cross:.3f} (p={p_cross:.4f}) vs BMP t={t_bmp:.3f} (p={p_bmp:.4f}).",
                "Returns are gross of Indian statutory costs (STT, brokerage, stamp duty) and market impact.",
                f"Small sample warning: n={n_events} < 30." if n_events < 30 else f"Evaluated on n={n_events} valid events.",
            ],
            conclusion=f"CAAR={caar*100:.3f}% over [{self.cfg.event_start}, +{self.cfg.event_end}] (BMP p={p_bmp:.4f}, n={n_events}).",
            reject_null=bool(p_bmp < alpha),
            reproducibility_metadata={"cross_sectional_t": round(t_cross, 4), "cross_sectional_p": round(p_cross, 6)},
        )

        return {
            "test_result": test_res.model_dump(),
            "aar_curve": [round(float(v), 6) for v in aar],
            "caar_curve": [round(float(v), 6) for v in caar_curve],
            "events": per_event_records,
        }
