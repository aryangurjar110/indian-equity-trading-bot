#!/usr/bin/env python
"""Generates deterministic seeded synthetic NSE-style OHLCV sample dataset for offline CI and tutorials.

Epistemic Classification: SAMPLE_SYNTHETIC_DATA (non-evidence; legal zero-redistribution sample).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import List

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from indian_equity_agent.market_data.mock_live_source import MockMarketDataSource  # noqa: E402

SAMPLE_SYMBOLS: List[str] = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    "ICICIBANK.NS",
]


def generate_sample_dataset(
    out_csv: Path = _ROOT / "datasets" / "sample_nse_synthetic_ohlcv.csv",
    out_manifest: Path = _ROOT / "datasets" / "manifest.json",
    bars_per_symbol: int = 365,
    seed: int = 42,
) -> dict:
    """Writes reproducible multi-symbol synthetic OHLCV sample CSV and SHA-256 manifest."""
    source = MockMarketDataSource(seed=seed)
    frames: List[pd.DataFrame] = []
    for sym in SAMPLE_SYMBOLS:
        bars = source.get_historical_bars(sym, interval="1d", limit=bars_per_symbol)
        df = pd.DataFrame([b.model_dump() for b in bars])
        df["source"] = "mock_synthetic"
        df["epistemic_status"] = "SAMPLE_SYNTHETIC_DATA"
        frames.append(df)

    panel = pd.concat(frames, ignore_index=True)
    panel["timestamp"] = pd.to_datetime(panel["timestamp"]).dt.strftime("%Y-%m-%dT%H:%M:%S%z")
    panel = panel[
        ["symbol", "timestamp", "open", "high", "low", "close", "volume", "source", "epistemic_status"]
    ].sort_values(["symbol", "timestamp"])

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out_csv, index=False, lineterminator="\n")

    sha256 = hashlib.sha256(out_csv.read_bytes()).hexdigest()
    manifest = {
        "dataset_file": out_csv.name,
        "epistemic_status": "SAMPLE_SYNTHETIC_DATA",
        "disclaimer": (
            "Synthetic random-walk bars generated deterministically via MockMarketDataSource(seed=42) "
            "for offline reproducibility, software testing, and pipeline tutorials only. Never market evidence."
        ),
        "seed": seed,
        "symbols": SAMPLE_SYMBOLS,
        "bars_per_symbol": bars_per_symbol,
        "total_rows": int(len(panel)),
        "date_min": str(panel["timestamp"].min()),
        "date_max": str(panel["timestamp"].max()),
        "sha256": sha256,
    }
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = generate_sample_dataset()
    print(json.dumps(result, indent=2))
