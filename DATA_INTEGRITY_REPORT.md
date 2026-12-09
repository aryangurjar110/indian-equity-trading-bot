# DATA INTEGRITY REPORT — ApexQuant NSE

**Audit Status:** Audited & Hardened (`audit/deep-research-upgrade`)  
**Primary Validation Module:** `src/apexquant/data/validation/auditor.py`, `indian_equity_agent/data_platform/`, `indian_equity_agent/market_data/`

---

## 1. Point-in-Time & Leakage Controls Verified

| Risk Vector | Verification Finding | Status & Control |
| :--- | :--- | :--- |
| **Backward-Fill Leakage (`.bfill()`)** | Zero `.bfill()` calls exist in `src/apexquant/features/` or `indian_equity_agent/indicators/`. Static scanner (`AEEQuantAuditor`) + regression tests confirm causality. | **Verified Clean** (`test_indicators_strictly_causal_no_bfill_leakage`) |
| **Expanding Feature Causality** | `extract_features(full_df)` equals prefix `extract_features(raw_df.iloc[:k])` bit-for-bit across all columns (`pd.testing.assert_frame_equal`). | **Verified Clean** (`test_causal_feature_slicing_equivalence`) |
| **Event Timestamp Alignment** | Fixed `attach_point_in_time_events` (`src/apexquant/features/events.py`) where `bar_ts` bypassed `_to_ns_epoch` normalization. Events now attach strictly for `publication_timestamp <= bar_timestamp`, with `.as_unit("ns")` safety and UTC-to-IST alignment for naive indexes. | **Fixed & Tested** (`test_pit_events_tz_naive_and_aware_alignment`) |
| **Regime Scaling & Smoothing** | `fit_gaussian_hmm_forward` uses Forward-only causal filtering (`filter_hmm_causal`). Fixed `kmeans_regimes` global scaling by introducing `fit_kmeans_regimes` / `predict_kmeans_causal`. | **Fixed & Tested** (`test_kmeans_causal_out_of_sample_invariance`) |
| **Platt Probability Calibration** | Fixed in-sample holdout leakage in `QuantModelRegistry` so calibrated metrics & permutation importance score strictly on `[half:]` holdout fold. | **Fixed & Tested** (`test_platt_calibration_evaluates_strictly_out_of_sample_holdout`) |
| **Cache Window Contamination** | Fixed `YFinanceSource` cache key omitting `start_date`, `end_date`, and `limit` (`[CONFIRMED-02]`). | **Fixed & Tested** (`test_yfinance_cache_key_isolates_date_windows_and_limits`) |
| **Index Benchmark Tickers** | Fixed `YFinanceSource._format_symbol` appending `.NS` to `^NSEI` / `^NSEBANK` (`[CONFIRMED-11]`). | **Fixed & Tested** (`test_yfinance_preserves_index_caret_symbols`) |

---

## 2. OHLCV Structural Auditing & Corporate Action Integrity

- **Structural Validation (`audit_ohlcv_dataframe`)**:
  - Sorts timestamps strictly monotonically in `Asia/Kolkata` (`IST`), deduplicates repeated index entries (`keep="last"`), and excludes any bar violating `high >= max(open, close) >= min(open, close) >= low`, positive prices `> 0`, or non-negative `volume >= 0`.
  - Flags unexplained single-bar jumps `> 20%` not matching known `corporate_actions` ex-dates via `outlier_jump_count` and warnings.
- **Historical Price Adjustments (`src/apexquant/market/corporate_actions.py`)**:
  - Supports backward split/bonus adjustment (`ratio`) preserving OHLC invariants (`test_property_split_adjustment_preserves_ohlc_ordering`) and dividend handling (`adjust_dividends`).
  - `MultiAssetPortfolioLedger` credits cash dividends (`shares * dividend_per_share`) and adjusts held share quantities & average cost basis cleanly on `SPLIT` ex-dates (`test_multi_asset_ledger_corporate_actions_and_accounting`).
- **Real Observed Check (2020–2026 Flagship Study)**:
  - Downloaded `^NSEI`, `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `INFY.NS`, and `ICICIBANK.NS` (`2020-01-29` to `2026-11-23`, 8,435 total aligned equity rows) via fixed `YFinanceSource`; `audit_ohlcv_dataframe` confirmed **0 invalid OHLC bars, 0 duplicates, and 0 unexplained >20% jump outliers** across all 5 stocks.

---

## 3. Honest Data Provenance & Unresolved Structural Gaps

1. **No Fabricated Order-Book / Circuit Limits**: `YFinanceSource.get_quote()` and `get_instrument()` explicitly leave `bid`/`ask`/`upper_circuit`/`lower_circuit` at `0.0` (unpopulated) when the free feed omits NSE L1 order-book depth. Never fabricated.
2. **Mock & Synthetic Segregation**: `MockMarketDataSource` now uses an isolated instance PRNG (`self._rng`), restricts synthetic intraday bars to NSE hours (`09:15..15:30 IST`), honors `limit`, and tags all outputs `SAMPLE_SYNTHETIC_DATA` (`EpistemicStatus.SAMPLE_SYNTHETIC_DATA`).
3. **Survivorship Bias Remaining Gap**: Free `yfinance` feeds cannot provide full delisted NSE historical panels without institutional exchange archives (`PointInTimeUniverse` implements the point-in-time filtering API ready for historical constituent tables, currently tracking sample mergers such as `HDFC.NS` cleanly).
4. **Point-in-Time Fundamentals**: Fundamental endpoints (`yfinance.Ticker.info`) lack historical restatement/filing dates; automated multi-year fundamental backtesting should NOT use snapshot `yfinance` valuation ratios as historical PIT inputs.
