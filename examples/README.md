# Reproducible Examples (`examples/`)

Every script in this folder runs **out of the box, 100% offline** with deterministic seeds and zero external API keys, modifying zero persistent repository state.

| Example | Focus | Command |
| :--- | :--- | :--- |
| [`01_quickstart_falsify.py`](01_quickstart_falsify.py) | Runs **APEXQUANT FALSIFY** synthetic disproof batch + deliberate look-ahead leakage canary probe | `python examples/01_quickstart_falsify.py` |
| [`02_causal_features_and_walkforward.py`](02_causal_features_and_walkforward.py) | Reads [`datasets/sample_nse_synthetic_ohlcv.csv`](../datasets/sample_nse_synthetic_ohlcv.csv), audits OHLC invariants, checks causal prefix invariance & compares L2 Logistic vs `MajorityClassBaseline` | `python examples/02_causal_features_and_walkforward.py` |
| [`03_nse_cost_impact_stress.py`](03_nse_cost_impact_stress.py) | Breaks down exact Indian equity delivery (`CNC`) vs intraday (`MIS`) brokerage, STT, stamp duty, exchange, SEBI & GST drag | `python examples/03_nse_cost_impact_stress.py` |

## Empirical Real-Market Studies (`scripts/`)

Once you are ready to inspect real historical NSE daily bars (`OBSERVED_MARKET_DATA`) over 5+ years:

```bash
# Run APEXQUANT FALSIFY over 5-year NSE blue-chips (outputs FALSIFY_REPORT.md)
python scripts/run_falsify_study.py --days 1825 --folds 5 --permutations 80

# Run Market Regime Separability & Feature PSI Shift Study (outputs RESEARCH_STUDY.md)
python scripts/run_regime_feature_stability_study.py
```
