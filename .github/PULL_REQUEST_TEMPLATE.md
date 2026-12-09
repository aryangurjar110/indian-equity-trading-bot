## Summary of Changes
- Describe exact modules added/modified and why.

## Related Issue / Roadmap Item
- Closes # (if applicable)

## Scientific & Engineering Checklist
- [ ] Zero `.bfill()`, future-centered rolling windows, or full-dataset leakage introduced
- [ ] Real-money brokerage execution remains disabled by default (`RESEARCH_MODE=true`, `ALLOW_LIVE_EXECUTION=false`, `BROKER_TYPE=paper`)
- [ ] Epistemic boundaries (`OBSERVED_MARKET_DATA` vs `SAMPLE_SYNTHETIC_DATA` vs `HISTORICAL_SIMULATION`) preserved
- [ ] Statistical assumptions, sample sizes, and limitations recorded honestly (including negative or inconclusive outcomes)
- [ ] `ruff check src indian_equity_agent tests benchmarks scripts examples` passes with 0 errors
- [ ] `mypy --check-untyped-defs src indian_equity_agent` passes with 0 errors
- [ ] `bandit -c pyproject.toml -ll -r src indian_equity_agent` reports 0 high/medium issues
- [ ] `pytest` and runnable `examples/` scripts pass cleanly with `tmp_path` isolation
