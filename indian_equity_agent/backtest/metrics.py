"""Performance and Risk Metrics for Indian Equities Backtesting.

Calculates timeframe-aware Sharpe, Sortino, Calmar ratios, Maximum Drawdown,
drawdown duration, turnover, benchmark-relative performance, and cost friction impact.
All simulation metrics carry explicit historical simulation disclaimers.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from apexquant._rust_backend import HAS_RUST_BACKEND, calculate_performance_metrics_rust


def calculate_performance_metrics(
    equity_curve: List[float],
    trades: List[Dict[str, Any]],
    risk_free_rate_annual: float = 0.065,
    periods_per_year: int = 252,
    benchmark_curve: Optional[List[float]] = None,
    bar_exposures: Optional[List[float]] = None,
    use_rust: bool = True,
) -> Dict[str, Any]:
    """Calculates quantitative backtest metrics with accurate annualization & benchmark stats."""
    if not equity_curve or len(equity_curve) < 2:
        return {"error": "Insufficient equity data for metrics calculation"}

    if use_rust and HAS_RUST_BACKEND:
        return calculate_performance_metrics_rust(
            equity_curve=equity_curve,
            trades=trades,
            risk_free_rate_annual=risk_free_rate_annual,
            periods_per_year=periods_per_year,
            benchmark_curve=benchmark_curve,
            bar_exposures=bar_exposures,
        )

    eq_series = pd.Series(equity_curve, dtype=float)
    returns = eq_series.pct_change().dropna()

    initial_capital = float(equity_curve[0])
    final_capital = float(equity_curve[-1])
    net_profit = final_capital - initial_capital
    return_pct = (net_profit / initial_capital) * 100.0 if initial_capital > 0 else 0.0

    # Drawdown & longest underwater duration
    running_max = eq_series.cummax()
    drawdown = (eq_series - running_max) / running_max.replace(0, np.nan)
    max_drawdown_pct = abs(float(drawdown.min())) * 100.0 if not drawdown.empty else 0.0

    max_dd_dur = 0
    curr_dur = 0
    for dd_val in drawdown:
        if dd_val < -1e-9:
            curr_dur += 1
            max_dd_dur = max(max_dd_dur, curr_dur)
        else:
            curr_dur = 0

    n_periods = len(returns)
    eff_ppy = max(1, periods_per_year)
    annualization_factor = math.sqrt(eff_ppy) if n_periods > 10 else 1.0
    rf_period = (1.0 + risk_free_rate_annual) ** (1.0 / eff_ppy) - 1.0

    mean_ret = float(returns.mean()) if not returns.empty else 0.0
    std_ret = float(returns.std()) if not returns.empty else 0.0
    annualized_volatility = std_ret * annualization_factor * 100.0

    excess_ret = mean_ret - rf_period
    sharpe_ratio = (excess_ret / std_ret * annualization_factor) if std_ret > 1e-8 else 0.0

    # Standard Target Downside Deviation (Sortino & Price 1994): RMS of min(0, r_t - MAR) over ALL periods
    if n_periods > 0:
        downside_diff = np.minimum(0.0, returns.to_numpy(dtype=float) - rf_period)
        downside_dev = float(math.sqrt(float(np.mean(downside_diff ** 2))))
    else:
        downside_dev = 0.0
    sortino_ratio = (excess_ret / downside_dev * annualization_factor) if downside_dev > 1e-8 else 0.0

    calmar_ratio = (return_pct / max_drawdown_pct) if max_drawdown_pct > 0.01 else 0.0

    # Deployed capital vs idle brokerage cash metrics
    avg_exposure_ratio: Optional[float] = None
    deployed_capital_sharpe: Optional[float] = None
    idle_cash_adjusted_return_pct: Optional[float] = None
    if bar_exposures is not None and len(bar_exposures) == n_periods and n_periods > 0:
        exp_arr = np.clip(np.asarray(bar_exposures, dtype=float), 0.0, 5.0)
        avg_exposure_ratio = float(np.mean(exp_arr))
        exp_cap = np.minimum(1.0, exp_arr)
        carry_rets = returns.to_numpy(dtype=float) + (1.0 - exp_cap) * rf_period
        carry_eq = float(np.prod(1.0 + carry_rets)) - 1.0
        idle_cash_adjusted_return_pct = round(carry_eq * 100.0, 2)
        carry_excess = carry_rets - rf_period  # == returns - exp_cap * rf_period
        carry_sd = float(pd.Series(carry_rets).std()) if n_periods > 1 else 0.0
        deployed_capital_sharpe = (
            round(float(np.mean(carry_excess)) / carry_sd * annualization_factor, 2) if carry_sd > 1e-8 else 0.0
        )

    # Trade statistics
    total_trades = len(trades)
    if total_trades > 0:
        pnl_list = [float(t.get("net_pnl", 0.0)) for t in trades]
        winning_trades = [p for p in pnl_list if p > 0]
        losing_trades = [p for p in pnl_list if p < 0]

        win_rate = (len(winning_trades) / total_trades) * 100.0
        gross_profits = sum(winning_trades)
        gross_losses = abs(sum(losing_trades))
        profit_factor = (gross_profits / gross_losses) if gross_losses > 0 else (gross_profits if gross_profits > 0 else 0.0)
        total_costs_paid = sum(float(t.get("total_charges", 0.0)) for t in trades)
        total_turnover = sum(float(t.get("turnover", 0.0)) for t in trades)
        turnover_multiple = (total_turnover / initial_capital) if initial_capital > 0 else 0.0
        expectancy = float(np.mean(pnl_list))
    else:
        win_rate = 0.0
        profit_factor = 0.0
        total_costs_paid = 0.0
        turnover_multiple = 0.0
        expectancy = 0.0

    # Benchmark comparison (100%-invested buy-and-hold AND exposure-matched benchmark)
    benchmark_return_pct: Optional[float] = None
    excess_over_benchmark_pct: Optional[float] = None
    exposure_matched_benchmark_return_pct: Optional[float] = None
    excess_over_exposure_matched_benchmark_pct: Optional[float] = None
    information_ratio: Optional[float] = None
    if benchmark_curve and len(benchmark_curve) == len(equity_curve) and benchmark_curve[0] > 0:
        bm_series = pd.Series(benchmark_curve, dtype=float)
        benchmark_return_pct = round(((benchmark_curve[-1] - benchmark_curve[0]) / benchmark_curve[0]) * 100.0, 2)
        excess_over_benchmark_pct = round(return_pct - benchmark_return_pct, 2)
        bm_rets = bm_series.pct_change().dropna()
        active_rets = returns - bm_rets
        active_sd = float(active_rets.std()) if len(active_rets) > 1 else 0.0
        information_ratio = round((float(active_rets.mean()) / active_sd * annualization_factor), 2) if active_sd > 1e-8 else 0.0
        if avg_exposure_ratio is not None and not bm_rets.empty:
            w_bm = min(1.0, max(0.0, avg_exposure_ratio))
            bm_scaled_total = float(np.prod(1.0 + w_bm * bm_rets.to_numpy(dtype=float))) - 1.0
            exposure_matched_benchmark_return_pct = round(bm_scaled_total * 100.0, 2)
            excess_over_exposure_matched_benchmark_pct = round(return_pct - exposure_matched_benchmark_return_pct, 2)

    return {
        "epistemic_status": "HISTORICAL_SIMULATION",
        "initial_capital": round(initial_capital, 2),
        "final_capital": round(final_capital, 2),
        "net_profit": round(net_profit, 2),
        "return_pct": round(return_pct, 2),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
        "max_drawdown_duration_bars": int(max_dd_dur),
        "annualized_volatility_pct": round(annualized_volatility, 2),
        "periods_per_year_used": int(eff_ppy),
        "sharpe_ratio": round(sharpe_ratio, 2),
        "sortino_ratio": round(sortino_ratio, 2),
        "calmar_ratio": round(calmar_ratio, 2),
        "average_exposure_pct": round(avg_exposure_ratio * 100.0, 2) if avg_exposure_ratio is not None else None,
        "deployed_capital_sharpe_ratio": deployed_capital_sharpe,
        "idle_cash_adjusted_return_pct": idle_cash_adjusted_return_pct,
        "total_trades": total_trades,
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2),
        "expectancy_inr": round(expectancy, 2),
        "total_statutory_costs": round(total_costs_paid, 2),
        "turnover_multiple": round(turnover_multiple, 2),
        "benchmark_return_pct": benchmark_return_pct,
        "excess_over_benchmark_pct": excess_over_benchmark_pct,
        "exposure_matched_benchmark_return_pct": exposure_matched_benchmark_return_pct,
        "excess_over_exposure_matched_benchmark_pct": excess_over_exposure_matched_benchmark_pct,
        "information_ratio": information_ratio,
        "limitations": [
            "Historical simulation results do not constitute evidence of future profitability.",
            "Simulated fills do not guarantee identical execution capacity in stressed live order books.",
            "Idle broker ledger cash accrues 0% interest per SEBI client-fund regulations; sharpe_ratio deducts 6.5% p.a. risk-free rate across total portfolio capital while deployed_capital_sharpe_ratio credits liquid-fund yield to uninvested cash.",
        ],
    }
