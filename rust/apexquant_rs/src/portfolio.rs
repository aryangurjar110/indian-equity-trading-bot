use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::io::extract_f64_vec;

#[inline]
pub fn round_dp(val: f64, dp: i32) -> f64 {
    if !val.is_finite() {
        return val;
    }
    let factor = 10f64.powi(dp);
    let r = (val * factor).round_ties_even() / factor;
    if r == 0.0 {
        0.0
    } else {
        r
    }
}

#[inline]
pub fn sample_std_ddof1(vals: &[f64]) -> f64 {
    let n = vals.len();
    if n < 2 {
        return 0.0;
    }
    let mean = vals.iter().sum::<f64>() / (n as f64);
    let var = vals
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / ((n - 1) as f64);
    if var > 0.0 {
        var.sqrt()
    } else {
        0.0
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CostRates {
    pub brokerage_per_order_max: f64,
    pub brokerage_intraday_pct: f64,
    pub brokerage_delivery_pct: f64,
    pub stt_delivery_buy_pct: f64,
    pub stt_delivery_sell_pct: f64,
    pub stt_intraday_sell_pct: f64,
    pub nse_turnover_fee_pct: f64,
    pub sebi_turnover_fee_pct: f64,
    pub ipft_turnover_fee_pct: f64,
    pub stamp_duty_delivery_pct: f64,
    pub stamp_duty_intraday_pct: f64,
    pub gst_pct: f64,
    pub dp_charge_base_inr: f64,
    pub dp_charge_small_order_inr: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct SingleLegCosts {
    pub turnover: f64,
    pub brokerage: f64,
    pub dp_charges: f64,
    pub stt: f64,
    pub exchange_charges: f64,
    pub sebi_charges: f64,
    pub ipft_charges: f64,
    pub stamp_duty: f64,
    pub gst: f64,
    pub total_taxes: f64,
    pub total_charges: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct RoundtripCosts {
    pub buy_value: f64,
    pub sell_value: f64,
    pub turnover: f64,
    pub brokerage: f64,
    pub dp_charges: f64,
    pub stt: f64,
    pub exchange_charges: f64,
    pub sebi_charges: f64,
    pub ipft_charges: f64,
    pub stamp_duty: f64,
    pub gst: f64,
    pub total_taxes: f64,
    pub total_charges: f64,
    pub gross_pnl: f64,
    pub net_pnl: f64,
    pub breakeven_points_per_share: f64,
    pub entry_charges: f64,
    pub exit_charges: f64,
}

#[inline]
pub fn compute_single_leg_costs(
    is_buy: bool,
    quantity: i64,
    price: f64,
    is_mis: bool,
    rates: &CostRates,
) -> SingleLegCosts {
    let qty = quantity.abs() as f64;
    let turnover = round_dp(qty * price, 2);

    let brok_rate = if is_mis {
        rates.brokerage_intraday_pct
    } else {
        rates.brokerage_delivery_pct
    };
    let brokerage = rates
        .brokerage_per_order_max
        .min(round_dp(turnover * brok_rate, 2));

    let stt = if is_mis {
        if !is_buy {
            round_dp(turnover * rates.stt_intraday_sell_pct, 2)
        } else {
            0.0
        }
    } else {
        let stt_rate = if is_buy {
            rates.stt_delivery_buy_pct
        } else {
            rates.stt_delivery_sell_pct
        };
        round_dp(turnover * stt_rate, 2)
    };

    let exchange_charges = round_dp(turnover * rates.nse_turnover_fee_pct, 2);
    let sebi_charges = round_dp(turnover * rates.sebi_turnover_fee_pct, 4);
    let ipft_charges = round_dp(turnover * rates.ipft_turnover_fee_pct, 4);

    let stamp_duty = if is_buy {
        let stamp_rate = if is_mis {
            rates.stamp_duty_intraday_pct
        } else {
            rates.stamp_duty_delivery_pct
        };
        round_dp(turnover * stamp_rate, 2)
    } else {
        0.0
    };

    let dp_charges = if !is_mis && !is_buy && turnover > 0.0 {
        let dp_base = if turnover < 100.0 {
            rates.dp_charge_small_order_inr
        } else {
            rates.dp_charge_base_inr
        };
        round_dp(dp_base, 2)
    } else {
        0.0
    };

    let taxable_services = brokerage + exchange_charges + sebi_charges + ipft_charges + dp_charges;
    let gst = round_dp(taxable_services * rates.gst_pct, 2);
    let total_taxes = round_dp(
        stt + exchange_charges + sebi_charges + ipft_charges + stamp_duty + gst,
        2,
    );
    let total_charges = round_dp(brokerage + dp_charges + total_taxes, 2);

    SingleLegCosts {
        turnover,
        brokerage,
        dp_charges,
        stt,
        exchange_charges,
        sebi_charges,
        ipft_charges,
        stamp_duty,
        gst,
        total_taxes,
        total_charges,
    }
}

#[inline]
pub fn compute_roundtrip_costs(
    quantity: i64,
    entry_price: f64,
    exit_price: f64,
    is_short: bool,
    is_mis: bool,
    rates: &CostRates,
) -> RoundtripCosts {
    let qty_abs = quantity.abs();
    let qty_f = qty_abs as f64;
    let (entry_leg, exit_leg, gross_pnl, b_val, s_val) = if is_short {
        let en = compute_single_leg_costs(false, qty_abs, entry_price, is_mis, rates);
        let ex = compute_single_leg_costs(true, qty_abs, exit_price, is_mis, rates);
        let gp = round_dp((entry_price - exit_price) * qty_f, 2);
        (en, ex, gp, ex.turnover, en.turnover)
    } else {
        let en = compute_single_leg_costs(true, qty_abs, entry_price, is_mis, rates);
        let ex = compute_single_leg_costs(false, qty_abs, exit_price, is_mis, rates);
        let gp = round_dp((exit_price - entry_price) * qty_f, 2);
        (en, ex, gp, en.turnover, ex.turnover)
    };

    let total_turnover = round_dp(b_val + s_val, 2);
    let total_brokerage = round_dp(entry_leg.brokerage + exit_leg.brokerage, 2);
    let dp_charges = round_dp(entry_leg.dp_charges + exit_leg.dp_charges, 2);
    let stt = round_dp(entry_leg.stt + exit_leg.stt, 2);
    let exchange_charges = round_dp(entry_leg.exchange_charges + exit_leg.exchange_charges, 2);
    let sebi_charges = round_dp(entry_leg.sebi_charges + exit_leg.sebi_charges, 4);
    let ipft_charges = round_dp(entry_leg.ipft_charges + exit_leg.ipft_charges, 4);
    let stamp_duty = round_dp(entry_leg.stamp_duty + exit_leg.stamp_duty, 2);
    let gst = round_dp(entry_leg.gst + exit_leg.gst, 2);

    let total_taxes = round_dp(
        stt + exchange_charges + sebi_charges + ipft_charges + stamp_duty + gst,
        2,
    );
    let total_charges = round_dp(total_brokerage + dp_charges + total_taxes, 2);
    let net_pnl = round_dp(gross_pnl - total_charges, 2);
    let breakeven_pts = if qty_abs > 0 {
        round_dp(total_charges / qty_f, 2)
    } else {
        0.0
    };

    RoundtripCosts {
        buy_value: b_val,
        sell_value: s_val,
        turnover: total_turnover,
        brokerage: total_brokerage,
        dp_charges,
        stt,
        exchange_charges,
        sebi_charges,
        ipft_charges,
        stamp_duty,
        gst,
        total_taxes,
        total_charges,
        gross_pnl,
        net_pnl,
        breakeven_points_per_share: breakeven_pts,
        entry_charges: entry_leg.total_charges,
        exit_charges: exit_leg.total_charges,
    }
}

#[pyfunction]
#[pyo3(signature = (
    is_buy,
    quantity,
    price,
    is_mis = true,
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
pub fn calculate_single_leg_costs_rs<'py>(
    py: Python<'py>,
    is_buy: bool,
    quantity: i64,
    price: f64,
    is_mis: bool,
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
    let lc = py.allow_threads(|| compute_single_leg_costs(is_buy, quantity, price, is_mis, &rates));
    let d = PyDict::new(py);
    d.set_item("side", if is_buy { "BUY" } else { "SELL" })?;
    d.set_item("quantity", quantity.abs())?;
    d.set_item("price", price)?;
    d.set_item("turnover", lc.turnover)?;
    d.set_item("brokerage", lc.brokerage)?;
    d.set_item("dp_charges", lc.dp_charges)?;
    d.set_item("stt", lc.stt)?;
    d.set_item("exchange_charges", lc.exchange_charges)?;
    d.set_item("sebi_charges", lc.sebi_charges)?;
    d.set_item("ipft_charges", lc.ipft_charges)?;
    d.set_item("stamp_duty", lc.stamp_duty)?;
    d.set_item("gst", lc.gst)?;
    d.set_item("total_taxes", lc.total_taxes)?;
    d.set_item("total_charges", lc.total_charges)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (
    quantity,
    entry_price,
    exit_price,
    is_short = false,
    is_mis = true,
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
pub fn calculate_roundtrip_costs_rs<'py>(
    py: Python<'py>,
    quantity: i64,
    entry_price: f64,
    exit_price: f64,
    is_short: bool,
    is_mis: bool,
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
    let rc = py.allow_threads(|| {
        compute_roundtrip_costs(quantity, entry_price, exit_price, is_short, is_mis, &rates)
    });

    let d = PyDict::new(py);
    d.set_item("buy_value", rc.buy_value)?;
    d.set_item("sell_value", rc.sell_value)?;
    d.set_item("turnover", rc.turnover)?;
    d.set_item("brokerage", rc.brokerage)?;
    d.set_item("dp_charges", rc.dp_charges)?;
    d.set_item("stt", rc.stt)?;
    d.set_item("exchange_charges", rc.exchange_charges)?;
    d.set_item("sebi_charges", rc.sebi_charges)?;
    d.set_item("ipft_charges", rc.ipft_charges)?;
    d.set_item("stamp_duty", rc.stamp_duty)?;
    d.set_item("gst", rc.gst)?;
    d.set_item("total_taxes", rc.total_taxes)?;
    d.set_item("total_charges", rc.total_charges)?;
    d.set_item("gross_pnl", rc.gross_pnl)?;
    d.set_item("net_pnl", rc.net_pnl)?;
    d.set_item("breakeven_points_per_share", rc.breakeven_points_per_share)?;
    d.set_item("entry_charges", rc.entry_charges)?;
    d.set_item("exit_charges", rc.exit_charges)?;
    Ok(d)
}

#[derive(Clone, Debug)]
pub struct PerformanceMetricsOut {
    pub initial_capital: f64,
    pub final_capital: f64,
    pub net_profit: f64,
    pub return_pct: f64,
    pub max_drawdown_pct: f64,
    pub max_drawdown_duration_bars: i64,
    pub annualized_volatility_pct: f64,
    pub periods_per_year_used: i64,
    pub sharpe_ratio: f64,
    pub sortino_ratio: f64,
    pub calmar_ratio: f64,
    pub average_exposure_pct: Option<f64>,
    pub deployed_capital_sharpe_ratio: Option<f64>,
    pub idle_cash_adjusted_return_pct: Option<f64>,
    pub total_trades: i64,
    pub win_rate_pct: f64,
    pub profit_factor: f64,
    pub expectancy_inr: f64,
    pub total_statutory_costs: f64,
    pub turnover_multiple: f64,
    pub benchmark_return_pct: Option<f64>,
    pub excess_over_benchmark_pct: Option<f64>,
    pub exposure_matched_benchmark_return_pct: Option<f64>,
    pub excess_over_exposure_matched_benchmark_pct: Option<f64>,
    pub information_ratio: Option<f64>,
}

pub fn compute_performance_metrics_core(
    equity_curve: &[f64],
    trade_net_pnls: &[f64],
    trade_charges: &[f64],
    trade_turnovers: &[f64],
    risk_free_rate_annual: f64,
    periods_per_year: i64,
    benchmark_curve: Option<&[f64]>,
    bar_exposures: Option<&[f64]>,
) -> Option<PerformanceMetricsOut> {
    if equity_curve.len() < 2 {
        return None;
    }

    let initial_capital = equity_curve[0];
    let final_capital = *equity_curve.last().unwrap_or(&initial_capital);
    let net_profit = final_capital - initial_capital;
    let return_pct = if initial_capital > 0.0 {
        (net_profit / initial_capital) * 100.0
    } else {
        0.0
    };

    let mut running_max = f64::NEG_INFINITY;
    let mut max_dd_min = 0.0f64;
    let mut max_dd_dur = 0i64;
    let mut curr_dur = 0i64;

    let mut returns = Vec::with_capacity(equity_curve.len() - 1);
    for (i, &eq) in equity_curve.iter().enumerate() {
        if eq > running_max {
            running_max = eq;
        }
        if running_max != 0.0 {
            let dd = (eq - running_max) / running_max;
            if dd < max_dd_min {
                max_dd_min = dd;
            }
            if dd < -1e-9 {
                curr_dur += 1;
                if curr_dur > max_dd_dur {
                    max_dd_dur = curr_dur;
                }
            } else {
                curr_dur = 0;
            }
        } else {
            curr_dur = 0;
        }
        if i > 0 {
            let prev = equity_curve[i - 1];
            let r = if prev != 0.0 {
                (eq / prev) - 1.0
            } else {
                0.0
            };
            if r.is_finite() {
                returns.push(r);
            }
        }
    }

    let max_drawdown_pct = max_dd_min.abs() * 100.0;
    let n_periods = returns.len();
    let eff_ppy = periods_per_year.max(1);
    let annualization_factor = if n_periods > 10 {
        (eff_ppy as f64).sqrt()
    } else {
        1.0
    };
    let rf_period = (1.0 + risk_free_rate_annual).powf(1.0 / (eff_ppy as f64)) - 1.0;

    let mean_ret = if !returns.is_empty() {
        returns.iter().sum::<f64>() / (returns.len() as f64)
    } else {
        0.0
    };
    let std_ret = sample_std_ddof1(&returns);
    let annualized_volatility = std_ret * annualization_factor * 100.0;

    let excess_ret = mean_ret - rf_period;
    let sharpe_ratio = if std_ret > 1e-8 {
        (excess_ret / std_ret) * annualization_factor
    } else {
        0.0
    };

    // Standard Target Downside Deviation (Sortino & Price 1994): RMS of min(0, r - rf_per) over ALL periods
    let downside_dev = if !returns.is_empty() {
        let sq_sum: f64 = returns
            .iter()
            .map(|&r| {
                let d = (r - rf_period).min(0.0);
                d * d
            })
            .sum();
        (sq_sum / (returns.len() as f64)).sqrt()
    } else {
        0.0
    };
    let sortino_ratio = if downside_dev > 1e-8 {
        (excess_ret / downside_dev) * annualization_factor
    } else {
        0.0
    };
    let calmar_ratio = if max_drawdown_pct > 0.01 {
        return_pct / max_drawdown_pct
    } else {
        0.0
    };

    let mut avg_exposure_ratio: Option<f64> = None;
    let mut deployed_capital_sharpe: Option<f64> = None;
    let mut idle_cash_adjusted_return_pct: Option<f64> = None;
    if let Some(exps) = bar_exposures {
        if exps.len() == n_periods && n_periods > 0 {
            let mut clamped = Vec::with_capacity(n_periods);
            let mut carry_rets = Vec::with_capacity(n_periods);
            let mut carry_excess = Vec::with_capacity(n_periods);
            let mut exp_sum = 0.0f64;
            let mut carry_eq = 1.0f64;
            for (i, &ev) in exps.iter().enumerate() {
                let e_clamped = if ev.is_finite() { ev.clamp(0.0, 5.0) } else { 0.0 };
                let e_cap = e_clamped.min(1.0);
                clamped.push(e_clamped);
                exp_sum += e_clamped;
                let cr = returns[i] + (1.0 - e_cap) * rf_period;
                carry_rets.push(cr);
                carry_excess.push(cr - rf_period);
                carry_eq *= 1.0 + cr;
            }
            avg_exposure_ratio = Some(exp_sum / (n_periods as f64));
            idle_cash_adjusted_return_pct = Some(round_dp((carry_eq - 1.0) * 100.0, 2));
            let carry_sd = sample_std_ddof1(&carry_rets);
            let carry_mean = carry_excess.iter().sum::<f64>() / (n_periods as f64);
            deployed_capital_sharpe = Some(if carry_sd > 1e-8 {
                round_dp((carry_mean / carry_sd) * annualization_factor, 2)
            } else {
                0.0
            });
        }
    }

    let total_trades = trade_net_pnls.len() as i64;
    let (win_rate, profit_factor, total_costs_paid, turnover_multiple, expectancy) =
        if total_trades > 0 {
            let mut n_win = 0usize;
            let mut gross_profits = 0.0f64;
            let mut gross_losses = 0.0f64;
            let mut pnl_sum = 0.0f64;
            for &p in trade_net_pnls {
                pnl_sum += p;
                if p > 0.0 {
                    n_win += 1;
                    gross_profits += p;
                } else if p < 0.0 {
                    gross_losses += -p;
                }
            }
            let wr = ((n_win as f64) / (total_trades as f64)) * 100.0;
            let pf = if gross_losses > 0.0 {
                gross_profits / gross_losses
            } else if gross_profits > 0.0 {
                gross_profits
            } else {
                0.0
            };
            let costs: f64 = trade_charges.iter().sum();
            let turn: f64 = trade_turnovers.iter().sum();
            let tmult = if initial_capital > 0.0 {
                turn / initial_capital
            } else {
                0.0
            };
            let exp = pnl_sum / (total_trades as f64);
            (wr, pf, costs, tmult, exp)
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0)
        };

    let mut benchmark_return_pct: Option<f64> = None;
    let mut excess_over_benchmark_pct: Option<f64> = None;
    let mut exposure_matched_benchmark_return_pct: Option<f64> = None;
    let mut excess_over_exposure_matched_benchmark_pct: Option<f64> = None;
    let mut information_ratio: Option<f64> = None;

    if let Some(bm) = benchmark_curve {
        if bm.len() == equity_curve.len() && !bm.is_empty() && bm[0] > 0.0 {
            let bm_ret_pct = round_dp(((bm[bm.len() - 1] - bm[0]) / bm[0]) * 100.0, 2);
            benchmark_return_pct = Some(bm_ret_pct);
            excess_over_benchmark_pct = Some(round_dp(return_pct - bm_ret_pct, 2));

            let mut active_rets = Vec::with_capacity(bm.len() - 1);
            let mut bm_rets = Vec::with_capacity(bm.len() - 1);
            for i in 1..bm.len() {
                if equity_curve[i - 1] != 0.0 && bm[i - 1] != 0.0 {
                    let r_eq = (equity_curve[i] / equity_curve[i - 1]) - 1.0;
                    let r_bm = (bm[i] / bm[i - 1]) - 1.0;
                    let diff = r_eq - r_bm;
                    if r_bm.is_finite() {
                        bm_rets.push(r_bm);
                    }
                    if diff.is_finite() {
                        active_rets.push(diff);
                    }
                }
            }
            let active_sd = if active_rets.len() > 1 {
                sample_std_ddof1(&active_rets)
            } else {
                0.0
            };
            let active_mean = if !active_rets.is_empty() {
                active_rets.iter().sum::<f64>() / (active_rets.len() as f64)
            } else {
                0.0
            };
            information_ratio = Some(if active_sd > 1e-8 {
                round_dp((active_mean / active_sd) * annualization_factor, 2)
            } else {
                0.0
            });
            if let Some(avg_exp) = avg_exposure_ratio {
                if !bm_rets.is_empty() {
                    let w_bm = avg_exp.clamp(0.0, 1.0);
                    let mut scaled_eq = 1.0f64;
                    for rb in &bm_rets {
                        scaled_eq *= 1.0 + w_bm * rb;
                    }
                    let exp_bm_pct = round_dp((scaled_eq - 1.0) * 100.0, 2);
                    exposure_matched_benchmark_return_pct = Some(exp_bm_pct);
                    excess_over_exposure_matched_benchmark_pct = Some(round_dp(return_pct - exp_bm_pct, 2));
                }
            }
        }
    }

    Some(PerformanceMetricsOut {
        initial_capital: round_dp(initial_capital, 2),
        final_capital: round_dp(final_capital, 2),
        net_profit: round_dp(net_profit, 2),
        return_pct: round_dp(return_pct, 2),
        max_drawdown_pct: round_dp(max_drawdown_pct, 2),
        max_drawdown_duration_bars: max_dd_dur,
        annualized_volatility_pct: round_dp(annualized_volatility, 2),
        periods_per_year_used: eff_ppy,
        sharpe_ratio: round_dp(sharpe_ratio, 2),
        sortino_ratio: round_dp(sortino_ratio, 2),
        calmar_ratio: round_dp(calmar_ratio, 2),
        average_exposure_pct: avg_exposure_ratio.map(|v| round_dp(v * 100.0, 2)),
        deployed_capital_sharpe_ratio: deployed_capital_sharpe,
        idle_cash_adjusted_return_pct,
        total_trades,
        win_rate_pct: round_dp(win_rate, 2),
        profit_factor: round_dp(profit_factor, 2),
        expectancy_inr: round_dp(expectancy, 2),
        total_statutory_costs: round_dp(total_costs_paid, 2),
        turnover_multiple: round_dp(turnover_multiple, 2),
        benchmark_return_pct,
        excess_over_benchmark_pct,
        exposure_matched_benchmark_return_pct,
        excess_over_exposure_matched_benchmark_pct,
        information_ratio,
    })
}

pub fn perf_out_to_pydict<'py>(
    py: Python<'py>,
    out: &PerformanceMetricsOut,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("epistemic_status", "HISTORICAL_SIMULATION")?;
    d.set_item("initial_capital", out.initial_capital)?;
    d.set_item("final_capital", out.final_capital)?;
    d.set_item("net_profit", out.net_profit)?;
    d.set_item("return_pct", out.return_pct)?;
    d.set_item("max_drawdown_pct", out.max_drawdown_pct)?;
    d.set_item("max_drawdown_duration_bars", out.max_drawdown_duration_bars)?;
    d.set_item("annualized_volatility_pct", out.annualized_volatility_pct)?;
    d.set_item("periods_per_year_used", out.periods_per_year_used)?;
    d.set_item("sharpe_ratio", out.sharpe_ratio)?;
    d.set_item("sortino_ratio", out.sortino_ratio)?;
    d.set_item("calmar_ratio", out.calmar_ratio)?;
    d.set_item("average_exposure_pct", out.average_exposure_pct)?;
    d.set_item("deployed_capital_sharpe_ratio", out.deployed_capital_sharpe_ratio)?;
    d.set_item("idle_cash_adjusted_return_pct", out.idle_cash_adjusted_return_pct)?;
    d.set_item("total_trades", out.total_trades)?;
    d.set_item("win_rate_pct", out.win_rate_pct)?;
    d.set_item("profit_factor", out.profit_factor)?;
    d.set_item("expectancy_inr", out.expectancy_inr)?;
    d.set_item("total_statutory_costs", out.total_statutory_costs)?;
    d.set_item("turnover_multiple", out.turnover_multiple)?;
    d.set_item("benchmark_return_pct", out.benchmark_return_pct)?;
    d.set_item("excess_over_benchmark_pct", out.excess_over_benchmark_pct)?;
    d.set_item(
        "exposure_matched_benchmark_return_pct",
        out.exposure_matched_benchmark_return_pct,
    )?;
    d.set_item(
        "excess_over_exposure_matched_benchmark_pct",
        out.excess_over_exposure_matched_benchmark_pct,
    )?;
    d.set_item("information_ratio", out.information_ratio)?;
    d.set_item(
        "limitations",
        vec![
            "Historical simulation results do not constitute evidence of future profitability.",
            "Simulated fills do not guarantee identical execution capacity in stressed live order books.",
            "Idle broker ledger cash accrues 0% interest per SEBI client-fund regulations; sharpe_ratio deducts 6.5% p.a. risk-free rate across total portfolio capital while deployed_capital_sharpe_ratio credits liquid-fund yield to uninvested cash.",
        ],
    )?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (
    equity_curve,
    trade_net_pnls,
    trade_charges,
    trade_turnovers,
    risk_free_rate_annual = 0.065,
    periods_per_year = 252,
    benchmark_curve = None,
    bar_exposures = None
))]
#[allow(clippy::too_many_arguments)]
pub fn calculate_performance_metrics_rs<'py>(
    py: Python<'py>,
    equity_curve: &Bound<'py, PyAny>,
    trade_net_pnls: &Bound<'py, PyAny>,
    trade_charges: &Bound<'py, PyAny>,
    trade_turnovers: &Bound<'py, PyAny>,
    risk_free_rate_annual: f64,
    periods_per_year: i64,
    benchmark_curve: Option<&Bound<'py, PyAny>>,
    bar_exposures: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let eq_vec = extract_f64_vec(py, equity_curve)?;
    let pnls_vec = extract_f64_vec(py, trade_net_pnls)?;
    let ch_vec = extract_f64_vec(py, trade_charges)?;
    let turn_vec = extract_f64_vec(py, trade_turnovers)?;
    let bm_vec = match benchmark_curve {
        Some(obj) => Some(extract_f64_vec(py, obj)?),
        None => None,
    };
    let exp_vec = match bar_exposures {
        Some(obj) => Some(extract_f64_vec(py, obj)?),
        None => None,
    };

    let out_opt = py.allow_threads(|| {
        compute_performance_metrics_core(
            &eq_vec,
            &pnls_vec,
            &ch_vec,
            &turn_vec,
            risk_free_rate_annual,
            periods_per_year,
            bm_vec.as_deref(),
            exp_vec.as_deref(),
        )
    });

    match out_opt {
        None => {
            let d = PyDict::new(py);
            d.set_item("error", "Insufficient equity data for metrics calculation")?;
            Ok(d)
        }
        Some(out) => perf_out_to_pydict(py, &out),
    }
}
