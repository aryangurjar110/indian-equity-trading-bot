# Sample Datasets (`datasets/`)

This directory provides a deterministic, legally unrestricted synthetic dataset (`SAMPLE_SYNTHETIC_DATA`) so anyone cloning ApexQuant can verify pipelines, walk-forward splits, causal feature checks, and tests completely offline without API keys or proprietary data redistribution.

> **Why no real NSE CSVs are redistributed:**  
> Real historical NSE/BSE market feeds belong to exchanges and downstream data vendors under redistribution restrictions. To fetch real historical prices directly on your machine for empirical research (`OBSERVED_MARKET_DATA`), use [`scripts/run_falsify_study.py`](../scripts/run_falsify_study.py) or [`scripts/run_regime_feature_stability_study.py`](../scripts/run_regime_feature_stability_study.py), which download via `YFinanceSource` with local provenance tracking.

## Included Files

| File | Description | Epistemic Label |
| :--- | :--- | :--- |
| [`sample_nse_synthetic_ohlcv.csv`](sample_nse_synthetic_ohlcv.csv) | 1,825 daily OHLCV rows (5 NSE heavyweights x 365 bars, `seed=42`) | `SAMPLE_SYNTHETIC_DATA` |
| [`manifest.json`](manifest.json) | Exact SHA-256 hash, date bounds, symbol roster & seed metadata | Provenance Metadata |

## Schema

- `symbol`: Canonical Yahoo/NSE ticker (e.g., `RELIANCE.NS`)
- `timestamp`: ISO-8601 IST exchange bar timestamp (`+0530`)
- `open`, `high`, `low`, `close`: Simulated INR bar prices adhering to OHLC invariants (`high >= max(open, close)`, `low <= min(open, close)`)
- `volume`: Simulated integer share volume (`>= 0`)
- `source`: Generator identifier (`mock_synthetic`)
- `epistemic_status`: Always `SAMPLE_SYNTHETIC_DATA` (explicitly blocks provisional market certification in **APEXQUANT FALSIFY**)

## Deterministic Regeneration

```bash
python scripts/generate_sample_dataset.py
```
