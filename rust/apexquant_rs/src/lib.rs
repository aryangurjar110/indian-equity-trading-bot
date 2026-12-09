//! `apexquant_rs`: Compiled Rust + PyO3 numerical acceleration extension for ApexQuant.
//!
//! Exposes GIL-released (`py.allow_threads`) backtesting simulation loops, causal OHLCV
//! technical/volatility feature extraction, structural data quality audits, and NSE
//! statutory cost + portfolio risk metrics to Python callers.

mod backtest;
mod features;
mod io;
mod portfolio;

use pyo3::prelude::*;

use backtest::{run_chronological_trade_sim_rs, run_ema_crossover_grid_rs, simulate_weights_rs};
use features::{
    audit_ohlcv_arrays_rs, compute_extract_features_packed_rs, compute_extract_features_rs,
    compute_market_features_packed_rs, compute_market_features_rs,
};
use portfolio::{
    calculate_performance_metrics_rs, calculate_roundtrip_costs_rs, calculate_single_leg_costs_rs,
};

#[pyfunction]
fn backend_info() -> PyResult<String> {
    Ok(format!("apexquant_rs v{}", env!("CARGO_PKG_VERSION")))
}

#[pymodule]
fn apexquant_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(backend_info, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_single_leg_costs_rs, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_roundtrip_costs_rs, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_performance_metrics_rs, m)?)?;
    m.add_function(wrap_pyfunction!(compute_market_features_rs, m)?)?;
    m.add_function(wrap_pyfunction!(compute_market_features_packed_rs, m)?)?;
    m.add_function(wrap_pyfunction!(compute_extract_features_rs, m)?)?;
    m.add_function(wrap_pyfunction!(compute_extract_features_packed_rs, m)?)?;
    m.add_function(wrap_pyfunction!(audit_ohlcv_arrays_rs, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_weights_rs, m)?)?;
    m.add_function(wrap_pyfunction!(run_ema_crossover_grid_rs, m)?)?;
    m.add_function(wrap_pyfunction!(run_chronological_trade_sim_rs, m)?)?;
    Ok(())
}
