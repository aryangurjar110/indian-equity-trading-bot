## Summary of Changes
- Describe exact modules added/modified and why.

## Scientific & Engineering Checklist
- [ ] Zero `.bfill()` or future-bar look-ahead leakage introduced
- [ ] Real-money brokerage execution remains disabled by default (`RESEARCH_MODE=true`, `ALLOW_LIVE_EXECUTION=false`)
- [ ] Statistical assumptions, sample sizes, and limitations explicitly preserved
- [ ] `ruff check src indian_equity_agent` passes cleanly
- [ ] `mypy src indian_equity_agent` passes cleanly
- [ ] `bandit -c pyproject.toml -r src indian_equity_agent` passes with zero high/medium issues
- [ ] `pytest` passes cleanly (including isolation under `tmp_path`)
