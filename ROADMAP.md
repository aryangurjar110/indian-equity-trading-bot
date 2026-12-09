# ApexQuant Roadmap & Open-Source Contribution Opportunities

ApexQuant follows an engineering-first progression: **mathematical validity -> reproducible research -> modular execution safety**. Nothing enters the execution layer unless it first survives **APEXQUANT FALSIFY** scrutiny out of sample.

---

## Current Baseline (`v3.1.0`) — Implemented & Verified

- **Core Architecture & Persistence**: Strict Pydantic v2 data/epistemic contracts ([`src/apexquant/core/`](src/apexquant/core/schemas.py)), SQLite WAL + PostgreSQL dual-dialect store with explicit fallback reporting ([`metadata_store.py`](src/apexquant/data/storage/metadata_store.py)), DuckDB + Parquet columnar scans ([`analytical_store.py`](src/apexquant/data/storage/analytical_store.py)).
- **Data Integrity & Indian Market Rules**: OHLC/volume/jump anomaly auditor ([`auditor.py`](src/apexquant/data/validation/auditor.py)), split/bonus/dividend accounting ([`corporate_actions.py`](src/apexquant/market/corporate_actions.py)), NSE holiday & session calendar ([`calendar.py`](indian_equity_agent/market_data/calendar.py)), statutory Indian equity cost calculator (`STT`, stamp duty, NSE turnover, SEBI, IPFT, GST — [`cost_calculator.py`](indian_equity_agent/execution/cost_calculator.py)).
- **APEXQUANT FALSIFY Engine**: Autonomous hypothesis generator, prefix-truncation causality invariance checks, target correlation leakage probes, circular-block permutation placebo tests, Benjamini-Hochberg FDR adjustment, purged walk-forward OOS comparisons against `MajorityClassBaseline`, and 4-tier NSE fee erosion (`src/apexquant/falsify/`).
- **Econometrics, Regimes & Simulation**: HAC/HC3 OLS regression, ADF stationarity, Engle-Granger cointegration, forward HMM & causal K-Means regimes, disjoint holdout Platt calibration, LEAN-inspired `EventClock` + NumPy `VectorizedPortfolioEngine` (`64.48x` sweep speedup verified at 600 bars x 6 grids).
- **Workstation & Safeguards**: 12-section Research Lab (`/research`), Live Paper/Groww Desk (`/`) with non-manual regime strategy selection, persistent Agent (`/agent`), AEE worktree engine (`/aee`), and `RiskEngine` 12 deterministic veto rules.

---

## Near-Term Engineering Goals (`v3.2`)

1. **Multi-Provider NSE Market Adapters & Caching**: Add pluggable adapters for official NSE public EOD bhavcopy CSVs and verified alternative feeds under [`src/apexquant/data/providers/`](src/apexquant/data/) alongside explicit rate-limit backoff and stale-data diagnostics.
2. **Survivorship-Free Constituent History**: Expand [`PointInTimeUniverse`](src/apexquant/market/universes.py) beyond large-cap merger notices (`HDFC.NS`, `MINDTREE.NS`) with structured historical NIFTY 50 / NIFTY 500 constituent membership JSON tables so multi-year studies eliminate surviving-constituent selection bias.
3. **Interactive FALSIFY Equity & Erosion Curves**: Extend [`frontend/workstation.html`](frontend/workstation.html) Section 4 to render SVG cumulative net-of-cost vs 0x gross decay charts directly from `/api/research/falsify/reports/{batch_id}`.
4. **Live GitHub Actions Workflow Activation**: Enable `.github/workflows/ci.yml` on `main` (copy from [`docs/ci.workflow.template.yml`](docs/ci.workflow.template.yml)) with Ubuntu Matrix verification across Python 3.11 and 3.12.

## Mid-Term Quantitative Research Goals (`v3.3–v3.4`)

1. **Event-Study FALSIFY Integration**: Connect corporate-action & NLP event feeds (`earnings surprises`, `management changes`, `dividends`) into [`ApexQuantFalsifyEngine`](src/apexquant/falsify/engine.py) using strictly timestamped `publication_timestamp <= bar_timestamp` car/bhar placebo windows.
2. **Walk-Forward Regime-Conditioned Stress Matrix**: Evaluate whether FALSIFY survival holds conditionally inside High-Volatility vs Low-Volatility causal forward HMM regimes (`OUT_OF_SAMPLE` state attribution).
3. **Portfolio-Level Cross-Sectional Neutrality**: Add sector-neutral cross-sectional rank hypotheses (`NSE_SECTOR_MAP`) testing long-short paper rebalancing net of MIS/CNC Indian borrowing & margin costs.

## Long-Term Research Infrastructure (`v4.0`)

1. **True L1/L2 Market Microstructure & Slippage Calibration**: Replace static bps slippage tiers (`5/10/20 bps`) with empirical bid-ask spread and order-book impact curves whenever legitimate exchange tick datasets become available.
2. **PostgreSQL Production Migration Runner**: Introduce explicit versioned Alembic schema migrations complementing SQLite local research setups.

---

## Good First Issues (Beginner-Friendly Contributions)

Pick any scoped task below, comment in a GitHub Issue to claim it, and follow [`CONTRIBUTING.md`](CONTRIBUTING.md):

| Difficulty | Area | Task Description | Key Files & Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| **Good First Issue** | Calendar & NSE Data | Add next-year official NSE trading holidays (`2027`+) & Muhurat session metadata with unit tests | [`indian_equity_agent/market_data/calendar.py`](indian_equity_agent/market_data/calendar.py), [`indian_equity_agent/tests/test_market_data.py`](indian_equity_agent/tests/test_market_data.py) |
| **Good First Issue** | FALSIFY Detectors | Add an outlier win-rate & extreme Sharpe canary check (`Sharpe > 5.0` -> `HIGH` overfitting suspicion flag) in `LeakageAndBiasDetector` | [`src/apexquant/falsify/bias_detector.py`](src/apexquant/falsify/bias_detector.py), [`tests/test_apexquant_falsify.py`](tests/test_apexquant_falsify.py) |
| **Good First Issue** | Workstation UX | Add 1-click **Download Markdown Dossier (.md)** and **Download JSON (.json)** buttons next to loaded reports in Section 4 (`#tab-research`) | [`frontend/workstation.html`](frontend/workstation.html), [`tests/test_apexquant_phase7.py`](tests/test_apexquant_phase7.py) |
| **Good First Issue** | Reproducible Examples | Add `examples/04_hmm_regime_detection.py` reading `datasets/sample_nse_synthetic_ohlcv.csv` and printing causal forward HMM state stability | [`examples/`](examples/README.md), `ruff check` + clean script execution |
| **Moderate** | Statistics & Econometrics | Add White's test / Breusch-Pagan heteroskedasticity check to OLS diagnostics in `StatisticalResearchEngine` | [`indian_equity_agent/research/statistics.py`](indian_equity_agent/research/statistics.py), [`indian_equity_agent/tests/test_phase3_research.py`](indian_equity_agent/tests/test_phase3_research.py) |
| **Moderate** | Data Providers | Implement an NSE public daily EOD Bhavcopy CSV importer adapter matching [`DataProviderProtocol`](src/apexquant/core/interfaces.py) | [`src/apexquant/data/`](src/apexquant/data/), [`tests/test_apexquant_phase2.py`](tests/test_apexquant_phase2.py) |
