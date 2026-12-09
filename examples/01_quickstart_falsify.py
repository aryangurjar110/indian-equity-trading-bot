"""Example 01: APEXQUANT FALSIFY Quickstart — Leakage Canary & Autonomous Disproof.

Demonstrates how APEXQUANT FALSIFY actively disproves weak hypotheses and catches deliberate
look-ahead leakage even when naive predictions appear artificially strong.
Runs 100% offline using seeded synthetic data (SAMPLE_SYNTHETIC_DATA).
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from apexquant.data.storage import AnalyticalDatasetStore, MetadataStore
from apexquant.falsify import ApexQuantFalsifyEngine
from indian_equity_agent.data_platform import MarketDataPipeline
from indian_equity_agent.market_data.mock_live_source import MockMarketDataSource
from indian_equity_agent.research import ExperimentTracker, StatisticalResearchEngine


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        meta = MetadataStore(db_path=tmp / "example_meta.db")
        ana = AnalyticalDatasetStore(base_dir=tmp / "example_ana")
        pipeline = MarketDataPipeline(
            providers={"mock_synthetic": MockMarketDataSource(seed=42)},
            metadata_store=meta,
            analytical_store=ana,
        )
        engine = ApexQuantFalsifyEngine(
            data_pipeline=pipeline,
            stats_engine=StatisticalResearchEngine(),
            experiment_tracker=ExperimentTracker(metadata_store=meta),
            metadata_store=meta,
        )

        # 1. Prove look-ahead leakage detector catches .shift(-1) and global standardization bugs
        probe = engine.probe_synthetic_leakage_detection(seed=42)
        print("=== 1. LEAKAGE CANARY PROBE ===")
        print(
            json.dumps(
                {
                    "canary_passed": probe["canary_passed"],
                    "production_pipeline_clean": probe["production_pipeline_clean"],
                    "leaky_prefix_caught": probe["leaky_prefix_probe"]["detected"],
                    "leaky_target_corr_caught": probe["leaky_target_corr_probe"]["detected"],
                },
                indent=2,
            )
        )

        # 2. Run autonomous falsification over 4 causal hypotheses on synthetic noise
        batch = engine.run_autonomous_batch(
            symbols=["RELIANCE.NS", "TCS.NS"],
            days=280,
            horizon_bars=5,
            use_mock=True,
            seed=42,
            n_folds=3,
            n_permutations=25,
            max_hypotheses=4,
            persist=True,
        )
        print("\n=== 2. FALSIFICATION SUMMARY (SYNTHETIC NOISE) ===")
        print(batch.honest_executive_summary)
        for rep in batch.reports:
            bc = rep.baseline_comparison
            print(
                f"- {rep.hypothesis.hypothesis_id}: {rep.verdict.value} | "
                f"OOS AUC={bc.get('candidate_roc_auc', 0.5):.4f} vs Base={bc.get('baseline_roc_auc', 0.5):.4f} | "
                f"Net Trade (1x+5bps)="
                f"{rep.cost_sensitivity.tiers[1].net_mean_trade_return_pct:+.4f}%"
                if rep.cost_sensitivity and len(rep.cost_sensitivity.tiers) > 1
                else f"- {rep.hypothesis.hypothesis_id}: {rep.verdict.value}"
            )


if __name__ == "__main__":
    main()
