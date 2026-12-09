#!/usr/bin/env python
"""Reproducible CLI Runner for APEXQUANT FALSIFY Empirical Studies."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from apexquant.data.storage import AnalyticalDatasetStore, MetadataStore  # noqa: E402
from apexquant.falsify import ApexQuantFalsifyEngine  # noqa: E402
from indian_equity_agent.data_platform import MarketDataPipeline  # noqa: E402
from indian_equity_agent.market_data.mock_live_source import MockMarketDataSource  # noqa: E402
from indian_equity_agent.market_data.yfinance_source import YFinanceSource  # noqa: E402
from indian_equity_agent.research import ExperimentTracker, StatisticalResearchEngine  # noqa: E402


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run APEXQUANT FALSIFY empirical falsification study.")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS"],
        help="NSE equity ticker symbols to include in chronological panel.",
    )
    parser.add_argument("--days", type=int, default=1825, help="Lookback window in calendar days.")
    parser.add_argument("--horizon", type=int, default=5, help="Forward next-open holding horizon in bars.")
    parser.add_argument("--folds", type=int, default=5, help="Purged walk-forward cross-validation folds.")
    parser.add_argument("--permutations", type=int, default=80, help="Block permutation placebo iterations per hypothesis.")
    parser.add_argument("--max-hypotheses", type=int, default=6, help="Maximum hypotheses to evaluate.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--offline-synthetic",
        action="store_true",
        help="Use seeded synthetic bars (pipeline verification only, non-evidence).",
    )
    parser.add_argument("--output-json", default="reports/falsify_latest_results.json", help="Output JSON dossier path.")
    parser.add_argument("--output-md", default="FALSIFY_REPORT.md", help="Output Markdown dossier path.")
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="apexquant_falsify_study_") as tmpdir:
        tmp_path = Path(tmpdir)
        metadata_store = MetadataStore(db_path=tmp_path / "study_meta.db")
        analytical_store = AnalyticalDatasetStore(base_dir=tmp_path / "study_analytical")
        pipeline = MarketDataPipeline(
            providers={
                "yfinance": YFinanceSource(),
                "mock_synthetic": MockMarketDataSource(seed=args.seed),
            },
            metadata_store=metadata_store,
            analytical_store=analytical_store,
        )
        engine = ApexQuantFalsifyEngine(
            data_pipeline=pipeline,
            stats_engine=StatisticalResearchEngine(),
            experiment_tracker=ExperimentTracker(metadata_store=metadata_store),
            metadata_store=metadata_store,
        )

        probe = engine.probe_synthetic_leakage_detection(seed=args.seed)
        batch = engine.run_autonomous_batch(
            symbols=args.symbols,
            days=args.days,
            horizon_bars=args.horizon,
            use_mock=bool(args.offline_synthetic),
            seed=args.seed,
            n_folds=args.folds,
            n_permutations=args.permutations,
            max_hypotheses=args.max_hypotheses,
            persist=True,
        )

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = batch.model_dump(mode="json")
    payload["leakage_canary_probe"] = probe
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    canary_section = (
        "\n\n---\n\n## Leakage Canary Probe Verification\n\n"
        f"- **Canary Suite Passed**: `{probe['canary_passed']}`\n"
        f"- **Production Causal Features Clean**: `{probe['production_pipeline_clean']}`\n"
        f"- **Injected Future Shift Caught (Prefix Causality)**: `{probe['leaky_prefix_probe']['detected']}`\n"
        f"- **Injected Future Return Caught (Target Correlation)**: `{probe['leaky_target_corr_probe']['detected']}`\n"
    )
    out_md.write_text(batch.markdown_report + canary_section, encoding="utf-8")

    print(batch.honest_executive_summary)
    print(f"Canary passed: {probe['canary_passed']} | Wrote {out_md} and {out_json}")
    return 0 if probe["canary_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
