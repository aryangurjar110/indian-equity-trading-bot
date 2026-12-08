# CONTRIBUTING — ApexQuant Guidelines

Thank you for contributing to ApexQuant. All contributions must preserve scientific objectivity, causal data integrity, and deterministic risk separation.

---

## Development Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e ".[research,dev]"
pre-commit install
```

## Non-Negotiable Engineering Rules

1. **Zero Look-Ahead Leakage**: Features and regime classifiers must depend strictly on timestamps `<= t`. Never use `.bfill()`, future-centered rolling windows, or random train/test splits for financial forecasting.
2. **Respect Epistemic Honesty**: Label simulations as `HISTORICAL_SIMULATION` and correlations as `STATISTICAL_ASSOCIATION`. Never claim guaranteed returns or fabricate unavailable OHLCV/spread/fundamental records.
3. **Never Bypass Risk Controls**: All order-generating or position-sizing changes must leave deterministic `RiskEngine` veto rules authoritative and preserve `RESEARCH_MODE` execution locks.
4. **Tests Isolate Persistence**: Any test instantiating services, stores, or kill switches must isolate filesystem state under `tmp_path`—never mutate `data/*.json` or `data/*.db`.

## Pull Request Checklist

- [ ] `ruff check indian_equity_agent` passes cleanly
- [ ] `mypy indian_equity_agent` passes without type regressions
- [ ] `bandit -c pyproject.toml -r indian_equity_agent` reports zero issues
- [ ] `pytest indian_equity_agent/tests` passes with new tests covering edge cases and failure modes
- [ ] Documentation (`README.md`, `DATA_DICTIONARY.md`, `CHANGELOG.md`) updated accurately
