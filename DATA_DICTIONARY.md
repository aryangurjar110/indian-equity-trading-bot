# DATA DICTIONARY

## 1. Market Time-Series Models (`core/models.py`)

### `Bar` (OHLCV)
| Field | Type | Constraints / Semantics |
| :--- | :--- | :--- |
| `symbol` | `str` | Exchange ticker (e.g., `RELIANCE.NS`) |
| `timestamp` | `datetime` | Normalized to `Asia/Kolkata` (IST) timezone-aware datetime |
| `open`, `high`, `low`, `close` | `float` | Strictly `> 0`; invariant `high >= max(open, close) >= min(open, close) >= low` |
| `volume` | `int` | `>= 0` bar traded share quantity |
| `oi` | `Optional[int]` | Open interest (`0` for cash equity spot segment) |

### `Tick`
| Field | Type | Caveats |
| :--- | :--- | :--- |
| `last_price` | `float` | Last traded price |
| `bid`, `ask`, `bid_qty`, `ask_qty` | `float` / `int` | **Set to `0.0` / `0` when free feeds (`yfinance`) omit NSE L1 order-book depth** (never fabricated) |
| `timestamp` | `datetime` | IST observation timestamp |

---

## 2. Quantitative Feature Catalog (`features/__init__.py`)

Version identifier: `quant-features-v1.0`. All features at row $t$ depend solely on bars $\le t$.

| Feature Column | Definition & Formula | Min Warmup |
| :--- | :--- | :--- |
| `ret_1`, `ret_5`, `ret_20` | Simple close-to-close return $(C_t / C_{t-k}) - 1$ | 1–20 bars |
| `log_ret_1` | $\ln(C_t / C_{t-1})$ | 1 bar |
| `realized_vol_20` | $\text{std}(\text{log\_ret\_1}, 20) \times \sqrt{\text{ppy}}$ | 10 bars |
| `rolling_vol_60` | $\text{std}(\text{log\_ret\_1}, 60) \times \sqrt{\text{ppy}}$ | 20 bars |
| `parkinson_vol_20` | $\sqrt{\frac{1}{4\ln 2} \text{mean}(\ln(H/L)^2, 20)} \times \sqrt{\text{ppy}}$ | 10 bars |
| `volume_z_20` | $(V_t - \mu_{V,20}) / \sigma_{V,20}$ | 10 bars |
| `drawdown_20` | $C_t / \max_{s \in [t-19, t]} C_s - 1$ | 1 bar |
| `rupee_turnover` | $C_t \times V_t$ (INR) | 0 bars |
| `amihud_illiq_20` | $\text{mean}(|\text{ret\_1}| / (\text{turnover}/10^6), 20)$ | 5 bars |
| `index_ret_1`, `index_ret_20` | Causal forward-filled benchmark return (`^NSEI`) | 20 bars |
| `relative_strength_20` | `ret_20 - index_ret_20` | 20 bars |
| `rolling_beta_60` | $\text{Cov}(r_i, r_m)_{60} / \text{Var}(r_m)_{60}$ | 20 bars |
| `event_count_5d` | Count of classified events with `publication_timestamp` in $(t-5d, t]$ | 0 bars |
| `event_sentiment_mean_5d` | Source-reliability-weighted sentiment in $(t-5d, t]$ | 0 bars |
| `event_sentiment_disagreement_5d` | Sample std dev of sentiment across events in 5-day window | 0 bars |
| `event_novelty_score` | $1 / (1 + \text{prior 30d events in same category})$ | 0 bars |
| `fund_*` | Observed fundamentals applied strictly for index $\ge$ `observed_at` (`NaN` otherwise) | N/A |

---

## 3. Event Intelligence Taxonomy (`core/research_models.py`, `intelligence/`)

### 14 Event Categories (`EventCategory`)
`EARNINGS_SURPRISE`, `REVENUE_ANNOUNCEMENT`, `PROFIT_WARNING`, `MANAGEMENT_CHANGE`, `MERGERS_AND_ACQUISITIONS`, `REGULATORY_DEVELOPMENT`, `GOVERNMENT_POLICY`, `LEGAL_DEVELOPMENT`, `CORPORATE_GOVERNANCE`, `CAPITAL_EXPENDITURE`, `DIVIDEND_ANNOUNCEMENT`, `MACROECONOMIC_EVENT`, `SECTOR_EVENT`, `GENERAL_MARKET_NEWS`.

### Timestamp Separation
- `event_timestamp`: Physical time the underlying economic event occurred.
- `publication_timestamp`: Time information became publicly observable (used strictly as the point-in-time feature join boundary).
- `extraction_timestamp`: Time ApexQuant ingested and parsed the item.

---

## 4. Relational Metadata Tables (`storage/__init__.py`)

- `schema_migrations`: Tracks database schema migration version history.
- `companies`: Symbol, name, sector, industry metadata.
- `dataset_versions`: Tracks `dataset_version`, `checksum_sha256`, `provider`, `row_count`, `quality_json`, `provenance_json`, and Parquet/CSV.gz file path.
- `corporate_actions`: Symbol, action type (`DIVIDEND`/`SPLIT`/`BONUS`/`RIGHTS`/`MERGER`), ex-date, ratio/amount.
- `market_events`: Deduplicated event records keyed by `event_id` and `dedup_hash`.
- `experiments`: Complete `ExperimentRecord` JSON payloads keyed by `experiment_id`, `dataset_version`, `feature_version`, `model_version`, `git_commit_hash`, `random_seed`.
- `model_registry`: Versioned model metrics, calibration diagnostics, and feature importances.
