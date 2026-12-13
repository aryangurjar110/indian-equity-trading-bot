use std::collections::HashMap;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::features::ewm_adjust_false;
use crate::io::{extract_bool_vec, extract_f64_vec, extract_i64_vec, extract_i8_vec};
use crate::portfolio::{
    compute_performance_metrics_core, compute_roundtrip_costs, perf_out_to_pydict, round_dp,
    sample_std_ddof1, CostRates,
};

struct VecSimOut {
    initial_capital: f64,
    final_capital: f64,
    return_pct: f64,
    max_drawdown_pct: f64,
    annualized_volatility_pct: f64,
    sharpe_ratio: f64,
    total_turnover_multiple: f64,
    equity_curve: Vec<f64>,
}

fn simulate_weights_core(
    close_flat: &[f64],
    weights_flat: &[f64],
    n_rows: usize,
    n_cols: usize,
    initial_capital: f64,
    fee_rate: f64,
    periods_per_year: usize,
    risk_free_rate_annual: f64,
) -> VecSimOut {
    if n_rows == 0 || n_cols == 0 {
        return VecSimOut {
            initial_capital: round_dp(initial_capital, 2),
            final_capital: round_dp(initial_capital, 2),
            return_pct: 0.0,
            max_drawdown_pct: 0.0,
            annualized_volatility_pct: 0.0,
            sharpe_ratio: 0.0,
            total_turnover_multiple: 0.0,
            equity_curve: Vec::new(),
        };
    }

    let mut equity_curve = Vec::with_capacity(n_rows);
    let mut port_net_rets = vec![0.0f64; n_rows];
    let mut prev_held = vec![0.0f64; n_cols];
    let mut curr_eq = initial_capital;
    let mut peak = f64::NEG_INFINITY;
    let mut max_dd_min = 0.0f64;
    let mut total_turnover = 0.0f64;

    // Bar 0: initial weights chosen at bar 0 close; held_w[0] == 0
    if curr_eq > peak {
        peak = curr_eq;
    }
    equity_curve.push(round_dp(curr_eq, 2));

    let mut norm_row = vec![0.0f64; n_cols];

    // Normalized row 0 saved into prev_scaled
    let mut prev_scaled = vec![0.0f64; n_cols];
    {
        let w0 = &weights_flat[0..n_cols];
        let mut rsum = 0.0f64;
        for &wv in w0 {
            let v = if wv.is_finite() { wv } else { 0.0 };
            rsum += v.abs();
        }
        let scale = if rsum > 0.0 { (1.0f64).min(1.0 / rsum) } else { 1.0 };
        for c in 0..n_cols {
            let v = if w0[c].is_finite() { w0[c] } else { 0.0 };
            prev_scaled[c] = v * scale;
        }
    }

    for t in 1..n_rows {
        let px_prev = &close_flat[(t - 1) * n_cols..t * n_cols];
        let px_curr = &close_flat[t * n_cols..(t + 1) * n_cols];
        let w_curr = &weights_flat[t * n_cols..(t + 1) * n_cols];

        // Causal held weights at bar t equal normalized target weights at t - 1
        let mut turnover_t = 0.0f64;
        let mut gross_ret_t = 0.0f64;
        for c in 0..n_cols {
            let hw = prev_scaled[c];
            turnover_t += (hw - prev_held[c]).abs();
            prev_held[c] = hw;

            let p0 = px_prev[c];
            let p1 = px_curr[c];
            let r_asset = if p0.is_finite() && p1.is_finite() && p0 > 0.0 {
                (p1 - p0) / p0
            } else {
                0.0
            };
            gross_ret_t += hw * r_asset;
        }

        // Normalize target weights at bar t for bar t + 1
        let mut rsum = 0.0f64;
        for c in 0..n_cols {
            let v = if w_curr[c].is_finite() { w_curr[c] } else { 0.0 };
            norm_row[c] = v;
            rsum += v.abs();
        }
        let scale = if rsum > 0.0 { (1.0f64).min(1.0 / rsum) } else { 1.0 };
        for c in 0..n_cols {
            prev_scaled[c] = norm_row[c] * scale;
        }

        let net_ret_t = gross_ret_t - (turnover_t * fee_rate);
        port_net_rets[t] = net_ret_t;
        total_turnover += turnover_t;

        let growth_step = (1.0 + net_ret_t).max(0.0);
        curr_eq *= growth_step;
        if curr_eq > peak {
            peak = curr_eq;
        }
        if peak > 0.0 {
            let dd = (curr_eq - peak) / peak;
            if dd < max_dd_min {
                max_dd_min = dd;
            }
        }
        equity_curve.push(round_dp(curr_eq, 2));
    }

    let final_eq = curr_eq;
    let ret_pct = ((final_eq - initial_capital) / initial_capital) * 100.0;
    let max_dd_pct = max_dd_min.abs() * 100.0;

    let std = if n_rows > 2 {
        sample_std_ddof1(&port_net_rets[1..])
    } else {
        0.0
    };
    let eff_ppy = periods_per_year.max(1);
    let rf_per = (1.0 + risk_free_rate_annual).powf(1.0 / (eff_ppy as f64)) - 1.0;
    let ann_factor = (eff_ppy as f64).sqrt();
    let mean_ret = if n_rows > 1 {
        port_net_rets[1..].iter().sum::<f64>() / ((n_rows - 1) as f64)
    } else {
        0.0
    };
    let sharpe = if std > 1e-10 {
        ((mean_ret - rf_per) / std) * ann_factor
    } else {
        0.0
    };

    VecSimOut {
        initial_capital: round_dp(initial_capital, 2),
        final_capital: round_dp(final_eq, 2),
        return_pct: round_dp(ret_pct, 2),
        max_drawdown_pct: round_dp(max_dd_pct, 2),
        annualized_volatility_pct: round_dp(std * ann_factor * 100.0, 2),
        sharpe_ratio: round_dp(sharpe, 2),
        total_turnover_multiple: round_dp(total_turnover, 2),
        equity_curve,
    }
}

#[pyfunction]
#[pyo3(signature = (
    close_flat,
    target_weights_flat,
    n_rows,
    n_cols,
    initial_capital = 500000.0,
    fee_rate = 0.0008,
    periods_per_year = 252,
    risk_free_rate_annual = 0.065
))]
#[allow(clippy::too_many_arguments)]
pub fn simulate_weights_rs<'py>(
    py: Python<'py>,
    close_flat: &Bound<'py, PyAny>,
    target_weights_flat: &Bound<'py, PyAny>,
    n_rows: usize,
    n_cols: usize,
    initial_capital: f64,
    fee_rate: f64,
    periods_per_year: usize,
    risk_free_rate_annual: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let close_vec = extract_f64_vec(py, close_flat)?;
    let w_vec = extract_f64_vec(py, target_weights_flat)?;
    if close_vec.len() != n_rows * n_cols || w_vec.len() != n_rows * n_cols {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "close_flat and target_weights_flat lengths must equal n_rows * n_cols",
        ));
    }

    let out = py.allow_threads(|| {
        simulate_weights_core(
            &close_vec,
            &w_vec,
            n_rows,
            n_cols,
            initial_capital,
            fee_rate,
            periods_per_year,
            risk_free_rate_annual,
        )
    });

    let d = PyDict::new(py);
    d.set_item("epistemic_status", "HISTORICAL_SIMULATION")?;
    d.set_item("initial_capital", out.initial_capital)?;
    d.set_item("final_capital", out.final_capital)?;
    d.set_item("return_pct", out.return_pct)?;
    d.set_item("max_drawdown_pct", out.max_drawdown_pct)?;
    d.set_item("annualized_volatility_pct", out.annualized_volatility_pct)?;
    d.set_item("sharpe_ratio", out.sharpe_ratio)?;
    d.set_item("total_turnover_multiple", out.total_turnover_multiple)?;
    d.set_item("equity_curve", out.equity_curve)?;
    Ok(d)
}

#[derive(Clone, Copy)]
struct GridResultRow {
    fast_window: i64,
    slow_window: i64,
    return_pct: f64,
    sharpe_ratio: f64,
    max_drawdown_pct: f64,
    total_turnover_multiple: f64,
}

#[pyfunction]
#[pyo3(signature = (
    close_flat,
    n_rows,
    n_cols,
    fast_windows,
    slow_windows,
    initial_capital = 500000.0,
    fee_rate = 0.0008,
    periods_per_year = 252,
    risk_free_rate_annual = 0.065
))]
#[allow(clippy::too_many_arguments)]
pub fn run_ema_crossover_grid_rs<'py>(
    py: Python<'py>,
    close_flat: &Bound<'py, PyAny>,
    n_rows: usize,
    n_cols: usize,
    fast_windows: Vec<i64>,
    slow_windows: Vec<i64>,
    initial_capital: f64,
    fee_rate: f64,
    periods_per_year: usize,
    risk_free_rate_annual: f64,
) -> PyResult<Bound<'py, PyList>> {
    let close_vec = extract_f64_vec(py, close_flat)?;
    if close_vec.len() != n_rows * n_cols {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "close_flat length must equal n_rows * n_cols",
        ));
    }

    let rows = py.allow_threads(|| -> Vec<GridResultRow> {
        if n_rows == 0 || n_cols == 0 {
            return Vec::new();
        }

        // Precompute asset returns once (T x N row-major) and transpose prices into col-major (N x T)
        let mut cols: Vec<Vec<f64>> = vec![vec![0.0; n_rows]; n_cols];
        let mut asset_rets = vec![0.0f64; n_rows * n_cols];
        for t in 0..n_rows {
            for c in 0..n_cols {
                let p = close_vec[t * n_cols + c];
                cols[c][t] = p;
                if t > 0 {
                    let p0 = close_vec[(t - 1) * n_cols + c];
                    asset_rets[t * n_cols + c] = if p0.is_finite() && p.is_finite() && p0 > 0.0 {
                        (p - p0) / p0
                    } else {
                        0.0
                    };
                }
            }
        }

        // Precompute EMA row-major (T x N) for every unique window span cleanly
        let mut ema_cache: HashMap<i64, Vec<f64>> = HashMap::new();
        for &w in fast_windows.iter().chain(slow_windows.iter()) {
            if w <= 0 || ema_cache.contains_key(&w) {
                continue;
            }
            let alpha = 2.0 / ((w as f64) + 1.0);
            let mut row_major = vec![0.0f64; n_rows * n_cols];
            for (c, col_vec) in cols.iter().enumerate() {
                let ema_col = ewm_adjust_false(col_vec, alpha, 1);
                for (t, &ev) in ema_col.iter().enumerate() {
                    row_major[t * n_cols + c] = ev;
                }
            }
            ema_cache.insert(w, row_major);
        }

        let per_asset_w = 1.0 / (n_cols.max(1) as f64);
        let eff_ppy = periods_per_year.max(1);
        let rf_per = (1.0 + risk_free_rate_annual).powf(1.0 / (eff_ppy as f64)) - 1.0;
        let ann_factor = (eff_ppy as f64).sqrt();

        let mut results = Vec::new();
        let mut prev_held = vec![0.0f64; n_cols];
        let mut prev_target = vec![0.0f64; n_cols];
        let mut port_net_rets = vec![0.0f64; n_rows];

        for &f in &fast_windows {
            let Some(ema_f) = ema_cache.get(&f) else {
                continue;
            };
            for &s in &slow_windows {
                if f >= s {
                    continue;
                }
                let Some(ema_s) = ema_cache.get(&s) else {
                    continue;
                };

                prev_held.fill(0.0);
                // Bar 0 target weights
                for c in 0..n_cols {
                    prev_target[c] = if ema_f[c] > ema_s[c] { per_asset_w } else { 0.0 };
                }

                let mut curr_eq = initial_capital;
                let mut peak = curr_eq;
                let mut max_dd_min = 0.0f64;
                let mut total_turnover = 0.0f64;
                port_net_rets[0] = 0.0;

                for t in 1..n_rows {
                    let row_off = t * n_cols;
                    let mut turnover_t = 0.0f64;
                    let mut gross_ret_t = 0.0f64;
                    for c in 0..n_cols {
                        let hw = prev_target[c];
                        turnover_t += (hw - prev_held[c]).abs();
                        prev_held[c] = hw;
                        gross_ret_t += hw * asset_rets[row_off + c];

                        prev_target[c] = if ema_f[row_off + c] > ema_s[row_off + c] {
                            per_asset_w
                        } else {
                            0.0
                        };
                    }
                    let net_ret_t = gross_ret_t - (turnover_t * fee_rate);
                    port_net_rets[t] = net_ret_t;
                    total_turnover += turnover_t;

                    curr_eq *= (1.0 + net_ret_t).max(0.0);
                    if curr_eq > peak {
                        peak = curr_eq;
                    }
                    if peak > 0.0 {
                        let dd = (curr_eq - peak) / peak;
                        if dd < max_dd_min {
                            max_dd_min = dd;
                        }
                    }
                }

                let ret_pct = ((curr_eq - initial_capital) / initial_capital) * 100.0;
                let max_dd_pct = max_dd_min.abs() * 100.0;
                let std = if n_rows > 2 {
                    sample_std_ddof1(&port_net_rets[1..])
                } else {
                    0.0
                };
                let mean_ret = if n_rows > 1 {
                    port_net_rets[1..].iter().sum::<f64>() / ((n_rows - 1) as f64)
                } else {
                    0.0
                };
                let sharpe = if std > 1e-10 {
                    ((mean_ret - rf_per) / std) * ann_factor
                } else {
                    0.0
                };

                results.push(GridResultRow {
                    fast_window: f,
                    slow_window: s,
                    return_pct: round_dp(ret_pct, 2),
                    sharpe_ratio: round_dp(sharpe, 2),
                    max_drawdown_pct: round_dp(max_dd_pct, 2),
                    total_turnover_multiple: round_dp(total_turnover, 2),
                });
            }
        }

        results.sort_by(|a, b| {
            b.sharpe_ratio
                .partial_cmp(&a.sharpe_ratio)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        results
    });

    let py_list = PyList::empty(py);
    for r in rows {
        let d = PyDict::new(py);
        d.set_item("fast_window", r.fast_window)?;
        d.set_item("slow_window", r.slow_window)?;
        d.set_item("return_pct", r.return_pct)?;
        d.set_item("sharpe_ratio", r.sharpe_ratio)?;
        d.set_item("max_drawdown_pct", r.max_drawdown_pct)?;
        d.set_item("total_turnover_multiple", r.total_turnover_multiple)?;
        py_list.append(d)?;
    }
    Ok(py_list)
}

#[derive(Clone)]
struct TradeCostRow {
    buy_value: f64,
    sell_value: f64,
    turnover: f64,
    brokerage: f64,
    dp_charges: f64,
    stt: f64,
    exchange_charges: f64,
    sebi_charges: f64,
    ipft_charges: f64,
    stamp_duty: f64,
    gst: f64,
    total_taxes: f64,
    total_charges: f64,
    gross_pnl: f64,
    net_pnl: f64,
    breakeven_points_per_share: f64,
    entry_charges: f64,
    exit_charges: f64,
    raw_total_charges: f64,
    is_short: bool,
}

#[inline]
fn round_to_tick(price: f64, tick_size: f64) -> f64 {
    if !price.is_finite() || price <= 0.0 || tick_size <= 0.0 {
        return 0.0;
    }
    round_dp((price / tick_size).round_ties_even() * tick_size, 2)
}

#[inline]
fn position_size_qty(
    entry_price: f64,
    stop_loss_price: f64,
    cash: f64,
    total_equity: f64,
    bar_volume: i64,
    is_mis: bool,
    max_risk_pct: f64,
    max_position_pct: f64,
    max_volume_pct: f64,
    max_portfolio_exposure_pct: f64,
) -> i64 {
    if !entry_price.is_finite() || entry_price <= 0.0 || !stop_loss_price.is_finite() || stop_loss_price <= 0.0 {
        return 0;
    }
    let stop_distance = (entry_price - stop_loss_price).abs();
    if !stop_distance.is_finite() || stop_distance < 0.05 || total_equity <= 0.0 {
        return 0;
    }

    let is_small = total_equity < 10000.0;
    let leverage = if is_mis || is_small { 5.0 } else { 1.0 };

    let raw_qty_by_risk = if is_small {
        let risk_budget = (total_equity * max_risk_pct).max((total_equity * 0.06).min(20.0));
        let q = (risk_budget / stop_distance).floor() as i64;
        if stop_distance <= entry_price * 0.10 {
            q.max(1)
        } else {
            q
        }
    } else {
        let risk_budget = total_equity * max_risk_pct;
        (risk_budget / stop_distance).floor() as i64
    };

    let fees_safety_buffer = 25.0;
    let usable_cash = (cash - fees_safety_buffer).max(0.0);
    if usable_cash <= 0.0 {
        return 0;
    }

    let raw_qty_by_pos_cap = if is_small {
        let max_pos_val = (usable_cash * leverage) * 0.95;
        (max_pos_val / entry_price).floor() as i64
    } else {
        let max_pos_val = total_equity * max_position_pct;
        (max_pos_val / entry_price).floor() as i64
    };

    let avail_bp = usable_cash * leverage;
    let raw_qty_by_cash = (avail_bp / entry_price).floor() as i64;

    let mut qty = raw_qty_by_risk.min(raw_qty_by_pos_cap).min(raw_qty_by_cash);

    if bar_volume > 0 {
        let liq_cap = ((bar_volume as f64) * max_volume_pct).floor() as i64;
        qty = qty.min(liq_cap);
    }

    // Check RiskEngine MaxPortfolioExposureRule & MaxPositionSizeRule when not small account:
    if !is_small {
        let max_exp_val = total_equity * max_portfolio_exposure_pct;
        let max_pos_val = total_equity * max_position_pct;
        let cap_qty = ((max_exp_val.min(max_pos_val)) / entry_price).floor() as i64;
        qty = qty.min(cap_qty);
    }

    qty.max(0)
}

#[pyfunction]
#[pyo3(signature = (
    open,
    high,
    low,
    close,
    volumes,
    session_days,
    is_squareoff,
    actions,
    signal_sl,
    signal_tgt,
    initial_capital = 500000.0,
    min_lookback = 50,
    slippage_pct = 0.0005,
    cost_multiplier = 1.0,
    execution_timing_next_open = true,
    is_mis = true,
    periods_per_year = 252,
    risk_free_rate_annual = 0.065,
    max_risk_pct = 0.01,
    max_position_pct = 0.10,
    max_volume_pct = 0.01,
    max_bar_participation_pct = 0.05,
    max_portfolio_exposure_pct = 0.80,
    max_daily_loss_pct = 0.02,
    max_drawdown_pct = 0.06,
    breakeven_trigger_r = 1.5,
    min_net_profit_buffer_inr = 0.5,
    tick_size = 0.05,
    brokerage_per_order_max = 20.0,
    brokerage_intraday_pct = 0.0005,
    brokerage_delivery_pct = 0.0010,
    stt_delivery_buy_pct = 0.001,
    stt_delivery_sell_pct = 0.001,
    stt_intraday_sell_pct = 0.00025,
    nse_turnover_fee_pct = 0.0000297,
    sebi_turnover_fee_pct = 0.000001,
    ipft_turnover_fee_pct = 0.000001,
    stamp_duty_delivery_pct = 0.00015,
    stamp_duty_intraday_pct = 0.00003,
    gst_pct = 0.18,
    dp_charge_base_inr = 20.0,
    dp_charge_small_order_inr = 3.50
))]
#[allow(clippy::too_many_arguments)]
pub fn run_chronological_trade_sim_rs<'py>(
    py: Python<'py>,
    open: &Bound<'py, PyAny>,
    high: &Bound<'py, PyAny>,
    low: &Bound<'py, PyAny>,
    close: &Bound<'py, PyAny>,
    volumes: &Bound<'py, PyAny>,
    session_days: &Bound<'py, PyAny>,
    is_squareoff: &Bound<'py, PyAny>,
    actions: &Bound<'py, PyAny>,
    signal_sl: &Bound<'py, PyAny>,
    signal_tgt: &Bound<'py, PyAny>,
    initial_capital: f64,
    min_lookback: usize,
    slippage_pct: f64,
    cost_multiplier: f64,
    execution_timing_next_open: bool,
    is_mis: bool,
    periods_per_year: i64,
    risk_free_rate_annual: f64,
    max_risk_pct: f64,
    max_position_pct: f64,
    max_volume_pct: f64,
    max_bar_participation_pct: f64,
    max_portfolio_exposure_pct: f64,
    max_daily_loss_pct: f64,
    max_drawdown_pct: f64,
    breakeven_trigger_r: f64,
    min_net_profit_buffer_inr: f64,
    tick_size: f64,
    brokerage_per_order_max: f64,
    brokerage_intraday_pct: f64,
    brokerage_delivery_pct: f64,
    stt_delivery_buy_pct: f64,
    stt_delivery_sell_pct: f64,
    stt_intraday_sell_pct: f64,
    nse_turnover_fee_pct: f64,
    sebi_turnover_fee_pct: f64,
    ipft_turnover_fee_pct: f64,
    stamp_duty_delivery_pct: f64,
    stamp_duty_intraday_pct: f64,
    gst_pct: f64,
    dp_charge_base_inr: f64,
    dp_charge_small_order_inr: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let open = extract_f64_vec(py, open)?;
    let high = extract_f64_vec(py, high)?;
    let low = extract_f64_vec(py, low)?;
    let close = extract_f64_vec(py, close)?;
    let volumes = extract_i64_vec(py, volumes)?;
    let session_days = extract_i64_vec(py, session_days)?;
    let is_squareoff = extract_bool_vec(py, is_squareoff)?;
    let actions = extract_i8_vec(py, actions)?;
    let signal_sl = extract_f64_vec(py, signal_sl)?;
    let signal_tgt = extract_f64_vec(py, signal_tgt)?;

    let n = close.len();
    if open.len() != n
        || high.len() != n
        || low.len() != n
        || volumes.len() != n
        || session_days.len() != n
        || is_squareoff.len() != n
        || actions.len() != n
        || signal_sl.len() != n
        || signal_tgt.len() != n
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Input arrays must all have equal length",
        ));
    }

    let rates = CostRates {
        brokerage_per_order_max,
        brokerage_intraday_pct,
        brokerage_delivery_pct,
        stt_delivery_buy_pct,
        stt_delivery_sell_pct,
        stt_intraday_sell_pct,
        nse_turnover_fee_pct,
        sebi_turnover_fee_pct,
        ipft_turnover_fee_pct,
        stamp_duty_delivery_pct,
        stamp_duty_intraday_pct,
        gst_pct,
        dp_charge_base_inr,
        dp_charge_small_order_inr,
    };

    let sim_res = py.allow_threads(|| {
        let mut cash = initial_capital;
        let mut peak_eq = initial_capital;
        let mut daily_starting_equity = initial_capital;
        let mut curr_session_day: i64 = -1;
        let mut daily_realized_pnl = 0.0f64;
        let mut pos_qty: i64 = 0; // positive = long, negative = short
        let mut pos_entry_price = 0.0f64;
        let mut pos_curr_price = 0.0f64;
        let mut pos_sl = 0.0f64;
        let mut pos_tgt = 0.0f64;
        let mut partial_fills_capped = 0i64;
        let mut daily_loss_blocks = 0i64;
        let mut drawdown_blocks = 0i64;

        let bm_idx = min_lookback.saturating_sub(1).min(n.saturating_sub(1));
        let bm_base = close[bm_idx];

        let mut equity_curve = Vec::with_capacity(n - min_lookback + 1);
        let mut benchmark_curve = Vec::with_capacity(n - min_lookback + 1);
        let mut bar_exposures = Vec::with_capacity(n - min_lookback);
        equity_curve.push(initial_capital);
        benchmark_curve.push(initial_capital);

        let mut trade_logs: Vec<TradeCostRow> = Vec::new();
        let mut trade_net_pnls: Vec<f64> = Vec::new();
        let mut trade_charges: Vec<f64> = Vec::new();
        let mut trade_turnovers: Vec<f64> = Vec::new();

        let mut pend_action: i8 = 0;
        let mut pend_sl = 0.0f64;
        let mut pend_tgt = 0.0f64;

        let portfolio_val = |c_val: f64, q_val: i64, cur_p: f64| -> f64 {
            c_val + ((q_val as f64) * cur_p)
        };

        let build_scaled_costs = |qty: i64,
                                  entry_p: f64,
                                  exit_p: f64,
                                  is_short: bool|
         -> TradeCostRow {
            let rc = compute_roundtrip_costs(qty, entry_p, exit_p, is_short, is_mis, &rates);
            if (cost_multiplier - 1.0).abs() < 1e-12 {
                TradeCostRow {
                    buy_value: rc.buy_value,
                    sell_value: rc.sell_value,
                    turnover: rc.turnover,
                    brokerage: rc.brokerage,
                    dp_charges: rc.dp_charges,
                    stt: rc.stt,
                    exchange_charges: rc.exchange_charges,
                    sebi_charges: rc.sebi_charges,
                    ipft_charges: rc.ipft_charges,
                    stamp_duty: rc.stamp_duty,
                    gst: rc.gst,
                    total_taxes: rc.total_taxes,
                    total_charges: rc.total_charges,
                    gross_pnl: rc.gross_pnl,
                    net_pnl: rc.net_pnl,
                    breakeven_points_per_share: rc.breakeven_points_per_share,
                    entry_charges: rc.entry_charges,
                    exit_charges: rc.exit_charges,
                    raw_total_charges: rc.total_charges,
                    is_short,
                }
            } else {
                let raw = rc.total_charges;
                let scaled_c = round_dp(raw * cost_multiplier, 2);
                let scaled_taxes = round_dp(rc.total_taxes * cost_multiplier, 2);
                let scaled_net = round_dp(rc.gross_pnl - scaled_c, 2);
                let qf = qty.abs().max(1) as f64;
                TradeCostRow {
                    buy_value: rc.buy_value,
                    sell_value: rc.sell_value,
                    turnover: rc.turnover,
                    brokerage: round_dp(rc.brokerage * cost_multiplier, 2),
                    dp_charges: round_dp(rc.dp_charges * cost_multiplier, 2),
                    stt: rc.stt,
                    exchange_charges: rc.exchange_charges,
                    sebi_charges: rc.sebi_charges,
                    ipft_charges: rc.ipft_charges,
                    stamp_duty: rc.stamp_duty,
                    gst: rc.gst,
                    total_taxes: scaled_taxes,
                    total_charges: scaled_c,
                    gross_pnl: rc.gross_pnl,
                    net_pnl: scaled_net,
                    breakeven_points_per_share: round_dp(scaled_c / qf, 2),
                    entry_charges: rc.entry_charges,
                    exit_charges: rc.exit_charges,
                    raw_total_charges: raw,
                    is_short,
                }
            }
        };

        let check_risk = |total_eq: f64,
                          peak: f64,
                          daily_start_eq: f64,
                          daily_pnl: f64,
                          sl: f64,
                          entry_p: f64,
                          qty: i64,
                          bv: i64,
                          dl_blocks: &mut i64,
                          dd_blocks: &mut i64|
         -> bool {
            if total_eq <= 0.0 || sl <= 0.0 || entry_p <= 0.0 || qty <= 0 {
                return false;
            }
            if daily_start_eq > 0.0 && daily_pnl < 0.0 && (daily_pnl.abs() / daily_start_eq) >= max_daily_loss_pct {
                *dl_blocks += 1;
                return false;
            }
            if peak > 0.0 && ((peak - total_eq) / peak) >= max_drawdown_pct {
                *dd_blocks += 1;
                return false;
            }
            if (entry_p - sl).abs() < tick_size {
                return false;
            }
            if bv > 0 && (qty as f64) > (bv as f64) * max_volume_pct {
                return false;
            }
            true
        };

        for i in min_lookback..n {
            if curr_session_day == -1 {
                curr_session_day = session_days[i];
            } else if session_days[i] != curr_session_day {
                curr_session_day = session_days[i];
                daily_realized_pnl = 0.0;
                daily_starting_equity = round_dp(portfolio_val(cash, pos_qty, pos_curr_price), 2);
            }

            let fill_open = if open[i].is_finite() && open[i] > 0.0 {
                open[i]
            } else {
                close[i]
            };

            // 1. Execute pending signal at current bar open
            if execution_timing_next_open && pend_action != 0 && pos_qty == 0 {
                let total_eq = round_dp(portfolio_val(cash, pos_qty, pos_curr_price), 2);
                if total_eq > peak_eq {
                    peak_eq = total_eq;
                }
                let mut qty = position_size_qty(
                    fill_open,
                    pend_sl,
                    round_dp(cash, 2),
                    total_eq,
                    volumes[i],
                    is_mis,
                    max_risk_pct,
                    max_position_pct,
                    max_volume_pct,
                    max_portfolio_exposure_pct,
                );
                if volumes[i] > 0 {
                    let liq_cap = (((volumes[i] as f64) * max_bar_participation_pct).floor() as i64).max(1);
                    if qty > liq_cap {
                        qty = liq_cap;
                        partial_fills_capped += 1;
                    }
                }
                if qty > 0
                    && check_risk(
                        total_eq,
                        peak_eq,
                        daily_starting_equity,
                        daily_realized_pnl,
                        pend_sl,
                        fill_open,
                        qty,
                        volumes[i],
                        &mut daily_loss_blocks,
                        &mut drawdown_blocks,
                    )
                {
                    let is_buy = pend_action > 0;
                    let fill_p = if is_buy {
                        round_dp(fill_open * (1.0 + slippage_pct), 2)
                    } else {
                        round_dp(fill_open * (1.0 - slippage_pct), 2)
                    };
                    let order_val = (qty as f64) * fill_p;
                    let can_afford = if is_buy {
                        cash >= order_val
                    } else {
                        let lev = if is_mis { 5.0 } else { 1.0 };
                        let req_m = round_dp(order_val / lev, 2);
                        cash >= req_m
                    };
                    if can_afford {
                        let sl_rounded = round_to_tick(pend_sl, tick_size);
                        let tgt_rounded = if pend_tgt > 0.0 {
                            round_to_tick(pend_tgt, tick_size)
                        } else {
                            0.0
                        };
                        if is_buy {
                            pos_qty = qty;
                            cash -= order_val;
                        } else {
                            pos_qty = -qty;
                            cash += order_val;
                        }
                        pos_entry_price = fill_p;
                        pos_curr_price = fill_p;
                        pos_sl = sl_rounded;
                        pos_tgt = tgt_rounded;
                    }
                }
                pend_action = 0;
            }

            // 2. Exit management (conservative gap-aware intrabar SL before Target & EOD; trailing at close)
            if pos_qty != 0 {
                let curr_p = close[i];
                let eff_high = if high[i].is_finite() && high[i] > 0.0 { high[i] } else { curr_p };
                let eff_low = if low[i].is_finite() && low[i] > 0.0 { low[i] } else { curr_p };
                pos_curr_price = curr_p;
                let is_long = pos_qty > 0;
                let qty_abs = pos_qty.abs();

                let mut exit_trigger_price: Option<f64> = None;

                // Priority 1: Hard Stop-Loss (gap open vs intrabar extreme vs close)
                if is_long && pos_sl > 0.0 {
                    if fill_open <= pos_sl {
                        exit_trigger_price = Some(fill_open);
                    } else if eff_low <= pos_sl || curr_p <= pos_sl {
                        exit_trigger_price = Some(pos_sl);
                    }
                } else if !is_long && pos_sl > 0.0 {
                    if fill_open >= pos_sl {
                        exit_trigger_price = Some(fill_open);
                    } else if eff_high >= pos_sl || curr_p >= pos_sl {
                        exit_trigger_price = Some(pos_sl);
                    }
                }

                // Priority 2: Target Hit (only if SL did not fire; fee-aware net profit gate)
                if exit_trigger_price.is_none() && pos_tgt > 0.0 {
                    let tgt_cand = if is_long {
                        if fill_open >= pos_tgt {
                            Some(fill_open)
                        } else if eff_high >= pos_tgt || curr_p >= pos_tgt {
                            Some(pos_tgt)
                        } else {
                            None
                        }
                    } else if fill_open <= pos_tgt {
                        Some(fill_open)
                    } else if eff_low <= pos_tgt || curr_p <= pos_tgt {
                        Some(pos_tgt)
                    } else {
                        None
                    };
                    if let Some(cand_px) = tgt_cand {
                        let rc_tgt = compute_roundtrip_costs(
                            qty_abs,
                            pos_entry_price,
                            cand_px,
                            !is_long,
                            is_mis,
                            &rates,
                        );
                        if rc_tgt.net_pnl >= min_net_profit_buffer_inr {
                            exit_trigger_price = Some(cand_px);
                        }
                    }
                }

                // Priority 3: Mandatory EOD square-off
                if exit_trigger_price.is_none() && is_squareoff[i] && is_mis {
                    exit_trigger_price = Some(curr_p);
                }

                if let Some(trig_px) = exit_trigger_price {
                    let exit_fill = if is_long {
                        round_dp(trig_px * (1.0 - slippage_pct), 2)
                    } else {
                        round_dp(trig_px * (1.0 + slippage_pct), 2)
                    };
                    let rc_fill = compute_roundtrip_costs(
                        qty_abs,
                        pos_entry_price,
                        exit_fill,
                        !is_long,
                        is_mis,
                        &rates,
                    );
                    if is_long {
                        cash += ((qty_abs as f64) * exit_fill) - rc_fill.total_charges;
                    } else {
                        cash -= ((qty_abs as f64) * exit_fill) + rc_fill.total_charges;
                    }
                    let tc = build_scaled_costs(qty_abs, pos_entry_price, exit_fill, !is_long);
                    if (cost_multiplier - 1.0).abs() >= 1e-12 {
                        cash -= round_dp(tc.total_charges - tc.raw_total_charges, 2);
                    }
                    daily_realized_pnl += tc.net_pnl;
                    trade_net_pnls.push(tc.net_pnl);
                    trade_charges.push(tc.total_charges);
                    trade_turnovers.push(tc.turnover);
                    trade_logs.push(tc);
                    pos_qty = 0;
                    pos_entry_price = 0.0;
                    pos_curr_price = 0.0;
                    pos_sl = 0.0;
                    pos_tgt = 0.0;
                } else {
                    // Priority 4: Causal trailing SL ratchet evaluated strictly at bar close
                    let rc_eval = compute_roundtrip_costs(
                        qty_abs,
                        pos_entry_price,
                        curr_p,
                        !is_long,
                        is_mis,
                        &rates,
                    );
                    let be_pts = rc_eval.breakeven_points_per_share;
                    let initial_risk = if pos_sl > 0.0 {
                        (pos_entry_price - pos_sl).abs()
                    } else {
                        0.0
                    };
                    if is_long && initial_risk > 0.0 {
                        let gain = curr_p - pos_entry_price;
                        if gain >= breakeven_trigger_r * initial_risk {
                            let buf = be_pts + (0.05f64).max(0.05 * initial_risk);
                            let fee_safe_sl = round_dp(pos_entry_price + buf.max(gain * 0.60), 2);
                            if fee_safe_sl > pos_sl {
                                pos_sl = fee_safe_sl;
                            }
                        }
                    } else if !is_long && initial_risk > 0.0 {
                        let gain = pos_entry_price - curr_p;
                        if gain >= breakeven_trigger_r * initial_risk {
                            let buf = be_pts + (0.05f64).max(0.05 * initial_risk);
                            let fee_safe_sl = round_dp(pos_entry_price - buf.max(gain * 0.60), 2);
                            if pos_sl == 0.0 || fee_safe_sl < pos_sl {
                                pos_sl = fee_safe_sl;
                            }
                        }
                    }
                }
            }

            // 3. Entry signal evaluation when flat
            if pos_qty == 0 && actions[i] != 0 {
                if execution_timing_next_open {
                    pend_action = actions[i];
                    pend_sl = signal_sl[i];
                    pend_tgt = signal_tgt[i];
                } else {
                    let total_eq = round_dp(portfolio_val(cash, pos_qty, pos_curr_price), 2);
                    if total_eq > peak_eq {
                        peak_eq = total_eq;
                    }
                    let qty = position_size_qty(
                        close[i],
                        signal_sl[i],
                        round_dp(cash, 2),
                        total_eq,
                        volumes[i],
                        is_mis,
                        max_risk_pct,
                        max_position_pct,
                        max_volume_pct,
                        max_portfolio_exposure_pct,
                    );
                    if qty > 0
                        && check_risk(
                            total_eq,
                            peak_eq,
                            daily_starting_equity,
                            daily_realized_pnl,
                            signal_sl[i],
                            close[i],
                            qty,
                            volumes[i],
                            &mut daily_loss_blocks,
                            &mut drawdown_blocks,
                        )
                    {
                        let is_buy = actions[i] > 0;
                        let fill_p = if is_buy {
                            round_dp(close[i] * (1.0 + slippage_pct), 2)
                        } else {
                            round_dp(close[i] * (1.0 - slippage_pct), 2)
                        };
                        let order_val = (qty as f64) * fill_p;
                        let can_afford = if is_buy {
                            cash >= order_val
                        } else {
                            let lev = if is_mis { 5.0 } else { 1.0 };
                            cash >= round_dp(order_val / lev, 2)
                        };
                        if can_afford {
                            let sl_r = round_to_tick(signal_sl[i], tick_size);
                            let tgt_r = if signal_tgt[i] > 0.0 {
                                round_to_tick(signal_tgt[i], tick_size)
                            } else {
                                0.0
                            };
                            if is_buy {
                                pos_qty = qty;
                                cash -= order_val;
                            } else {
                                pos_qty = -qty;
                                cash += order_val;
                            }
                            pos_entry_price = fill_p;
                            pos_curr_price = fill_p;
                            pos_sl = sl_r;
                            pos_tgt = tgt_r;
                        }
                    }
                }
            }

            let cur_tot = round_dp(portfolio_val(cash, pos_qty, pos_curr_price), 2);
            if cur_tot > peak_eq {
                peak_eq = cur_tot;
            }
            let bar_exp = if cur_tot > 0.0 && pos_qty != 0 {
                ((pos_qty.abs() as f64) * pos_curr_price) / cur_tot
            } else {
                0.0
            };
            bar_exposures.push(bar_exp);
            equity_curve.push(cur_tot);
            let bm_val = if bm_base > 0.0 {
                round_dp(initial_capital * (close[i] / bm_base), 2)
            } else {
                initial_capital
            };
            benchmark_curve.push(bm_val);
        }

        // Forced liquidation at end of horizon
        if pos_qty != 0 && n > 0 {
            let last_close = close[n - 1];
            let is_long = pos_qty > 0;
            let qty_abs = pos_qty.abs();
            let exit_fill = if is_long {
                round_dp(last_close * (1.0 - slippage_pct), 2)
            } else {
                round_dp(last_close * (1.0 + slippage_pct), 2)
            };
            let rc_fill = compute_roundtrip_costs(
                qty_abs,
                pos_entry_price,
                exit_fill,
                !is_long,
                is_mis,
                &rates,
            );
            if is_long {
                cash += ((qty_abs as f64) * exit_fill) - rc_fill.total_charges;
            } else {
                cash -= ((qty_abs as f64) * exit_fill) + rc_fill.total_charges;
            }
            let tc = build_scaled_costs(qty_abs, pos_entry_price, exit_fill, !is_long);
            if (cost_multiplier - 1.0).abs() >= 1e-12 {
                cash -= round_dp(tc.total_charges - tc.raw_total_charges, 2);
            }
            daily_realized_pnl += tc.net_pnl;
            trade_net_pnls.push(tc.net_pnl);
            trade_charges.push(tc.total_charges);
            trade_turnovers.push(tc.turnover);
            trade_logs.push(tc);
            let _ = daily_realized_pnl;
            let final_val = round_dp(cash, 2);
            if let Some(last) = equity_curve.last_mut() {
                *last = final_val;
            }
        }

        let metrics_opt = compute_performance_metrics_core(
            &equity_curve,
            &trade_net_pnls,
            &trade_charges,
            &trade_turnovers,
            risk_free_rate_annual,
            periods_per_year,
            Some(&benchmark_curve),
            Some(&bar_exposures),
        );

        let eq_rounded: Vec<f64> = equity_curve.iter().map(|&v| round_dp(v, 2)).collect();
        (
            metrics_opt,
            eq_rounded,
            benchmark_curve,
            trade_logs,
            partial_fills_capped,
            daily_loss_blocks,
            drawdown_blocks,
        )
    });

    let (metrics_opt, eq_rounded, bm_curve, trade_logs, partial_fills_capped, daily_loss_blocks, drawdown_blocks) = sim_res;
    let out_dict = match metrics_opt {
        Some(ref m) => perf_out_to_pydict(py, m)?,
        None => {
            let d = PyDict::new(py);
            d.set_item("error", "Insufficient equity data for metrics calculation")?;
            return Ok(d);
        }
    };

    out_dict.set_item("bars_tested", n)?;
    out_dict.set_item(
        "execution_timing",
        if execution_timing_next_open {
            "next_open"
        } else {
            "close"
        },
    )?;
    out_dict.set_item("partial_fills_capped", partial_fills_capped)?;
    out_dict.set_item("daily_loss_blocks", daily_loss_blocks)?;
    out_dict.set_item("drawdown_blocks", drawdown_blocks)?;
    out_dict.set_item("equity_curve", eq_rounded)?;
    out_dict.set_item("benchmark_curve", bm_curve)?;

    let py_trades = PyList::empty(py);
    for t in trade_logs {
        let td = PyDict::new(py);
        td.set_item("buy_value", t.buy_value)?;
        td.set_item("sell_value", t.sell_value)?;
        td.set_item("turnover", t.turnover)?;
        td.set_item("brokerage", t.brokerage)?;
        td.set_item("dp_charges", t.dp_charges)?;
        td.set_item("stt", t.stt)?;
        td.set_item("exchange_charges", t.exchange_charges)?;
        td.set_item("sebi_charges", t.sebi_charges)?;
        td.set_item("ipft_charges", t.ipft_charges)?;
        td.set_item("stamp_duty", t.stamp_duty)?;
        td.set_item("gst", t.gst)?;
        td.set_item("total_taxes", t.total_taxes)?;
        td.set_item("total_charges", t.total_charges)?;
        td.set_item("gross_pnl", t.gross_pnl)?;
        td.set_item("net_pnl", t.net_pnl)?;
        td.set_item("breakeven_points_per_share", t.breakeven_points_per_share)?;
        td.set_item("entry_charges", t.entry_charges)?;
        td.set_item("exit_charges", t.exit_charges)?;
        td.set_item("is_short", t.is_short)?;
        if (cost_multiplier - 1.0).abs() >= 1e-12 {
            td.set_item("cost_multiplier", cost_multiplier)?;
            td.set_item("raw_total_charges", t.raw_total_charges)?;
        }
        py_trades.append(td)?;
    }
    out_dict.set_item("trade_logs", py_trades)?;
    Ok(out_dict)
}
