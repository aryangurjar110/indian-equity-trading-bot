"""Comprehensive numerical equivalence & parity tests comparing PyO3 Rust (`apexquant_rs`) vs pure Python."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from apexquant._rust_backend import HAS_RUST_BACKEND, RUST_BACKEND_VERSION, rust_backend_status
from apexquant.backtesting import VectorizedPortfolioEngine
from apexquant.data.validation.auditor import audit_ohlcv_dataframe
from apexquant.features.feature_registry import FeatureRegistry
from indian_equity_agent.backtest import BacktestEngine, BacktestResearchSuite
from indian_equity_agent.backtest.metrics import calculate_performance_metrics
from indian_equity_agent.core.models import OrderSide, ProductType, StrategySignal
from indian_equity_agent.execution.cost_calculator import IndianCostCalculator
from indian_equity_agent.indicators.price_action import extract_features
from indian_equity_agent.market_data.calendar import IST
from indian_equity_agent.market_data.mock_live_source import MockMarketDataSource
from indian_equity_agent.strategies.base import BaseStrategy
from indian_equity_agent.strategies.mean_reversion import MeanReversionStrategy
from indian_equity_agent.strategies.momentum_breakout import MomentumBreakoutStrategy
from indian_equity_agent.strategies.trend_following import TrendFollowingStrategy
from indian_equity_agent.strategies.volatility_breakout import VolatilityBreakoutStrategy
from indian_equity_agent.strategies.vwap_reversion import VWAPReversionStrategy


def _sample_ohlcv_df(n: int = 320, freq: str = "h", seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-02 09:15", periods=n, freq=freq, tz=IST)
    close = 1200.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, n)))
    open_p = close * (1.0 + rng.normal(0.0, 0.002, n))
    spread = np.abs(rng.normal(0.006, 0.003, n))
    high = np.maximum(open_p, close) * (1.0 + spread)
    low = np.minimum(open_p, close) * (1.0 - spread)
    vol = rng.integers(5000, 350000, n).astype(float)
    return pd.DataFrame(
        {"open": open_p, "high": high, "low": low, "close": close, "volume": vol},
        index=dates,
    )


def test_rust_extension_loaded():
    assert HAS_RUST_BACKEND is True, f"apexquant_rs must be compiled and importable: {rust_backend_status()}"
    assert RUST_BACKEND_VERSION == "0.1.0"


def test_indian_cost_calculator_rust_python_parity():
    py_calc = IndianCostCalculator(use_rust=False)
    rs_calc = IndianCostCalculator(use_rust=True)

    for prod in (ProductType.MIS, ProductType.CNC):
        for side in (OrderSide.BUY, OrderSide.SELL):
            py_leg = py_calc.calculate_single_leg_costs(side, 175, 2456.85, prod)
            rs_leg = rs_calc.calculate_single_leg_costs(side, 175, 2456.85, prod)
            for k, v in py_leg.items():
                if isinstance(v, (int, float)):
                    assert rs_leg[k] == pytest.approx(v, abs=1e-6), f"Leg mismatch {prod} {side} {k}"
                else:
                    assert rs_leg[k] == v

        for is_short in (False, True):
            py_rt = py_calc.calculate_roundtrip_costs(
                quantity=175, entry_price=2456.85, exit_price=2514.23, product=prod, is_short=is_short
            )
            rs_rt = rs_calc.calculate_roundtrip_costs(
                quantity=175, entry_price=2456.85, exit_price=2514.23, product=prod, is_short=is_short
            )
            for k, v in py_rt.items():
                assert rs_rt[k] == pytest.approx(v, abs=1e-6), f"Roundtrip mismatch {prod} short={is_short} {k}"

        py_tie = py_calc.calculate_roundtrip_costs(quantity=175, entry_price=2456.85, exit_price=2514.20, product=prod)
        rs_tie = rs_calc.calculate_roundtrip_costs(quantity=175, entry_price=2456.85, exit_price=2514.20, product=prod)
        assert rs_tie["total_charges"] == pytest.approx(py_tie["total_charges"], abs=0.02)


def test_performance_metrics_rust_python_parity():
    rng = np.random.default_rng(7)
    eq = list(500000.0 * np.cumprod(1.0 + rng.normal(0.0002, 0.011, 400)))
    bm = list(500000.0 * np.cumprod(1.0 + rng.normal(0.0001, 0.010, 400)))
    trades = [{"net_pnl": float(x), "total_charges": 45.25, "turnover": 32000.0} for x in rng.normal(120, 600, 40)]

    py_m = calculate_performance_metrics(eq, trades, periods_per_year=252, benchmark_curve=bm, use_rust=False)
    rs_m = calculate_performance_metrics(eq, trades, periods_per_year=252, benchmark_curve=bm, use_rust=True)
    for k, v in py_m.items():
        if isinstance(v, (int, float)) and v is not None:
            assert rs_m[k] == pytest.approx(v, abs=1e-6), f"Metric mismatch {k}: py={v} vs rs={rs_m[k]}"
        else:
            assert rs_m[k] == v

    # Edge cases: insufficient bars & zero trades
    assert "error" in calculate_performance_metrics([500000.0], [], use_rust=True)
    zero_py = calculate_performance_metrics(eq, [], use_rust=False)
    zero_rs = calculate_performance_metrics(eq, [], use_rust=True)
    assert zero_rs["sharpe_ratio"] == pytest.approx(zero_py["sharpe_ratio"], abs=1e-6)
    assert zero_rs["total_trades"] == 0


def test_feature_registry_and_extract_features_parity():
    df = _sample_ohlcv_df(n=450, freq="h", seed=19)

    py_reg = FeatureRegistry(periods_per_year=252, use_rust=False).compute_market_features(df)
    rs_reg = FeatureRegistry(periods_per_year=252, use_rust=True).compute_market_features(df)
    assert list(py_reg.columns) == list(rs_reg.columns)
    for col in py_reg.columns:
        a = py_reg[col].to_numpy(dtype=float)
        b = rs_reg[col].to_numpy(dtype=float)
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN mask mismatch on {col}"
        if not np.all(np.isnan(a)):
            assert np.nanmax(np.abs(a - b)) < 1e-8, f"Market feature diff too large on {col}"

    py_ext = extract_features(df, use_rust=False)
    rs_ext = extract_features(df, use_rust=True)
    assert list(py_ext.columns) == list(rs_ext.columns)
    for col in py_ext.columns:
        a = py_ext[col].to_numpy(dtype=float)
        b = rs_ext[col].to_numpy(dtype=float)
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN mask mismatch on {col}"
        assert np.nanmax(np.abs(a - b)) < 1e-5, f"Extract feature diff too large on {col}"

    # Verify strict causal prefix truncation invariance under Rust implementation
    k = 125
    pd.testing.assert_frame_equal(rs_ext.iloc[:k], extract_features(df.iloc[:k], use_rust=True))


def test_ohlcv_auditor_rust_python_parity():
    df = _sample_ohlcv_df(n=200, freq="D", seed=5)
    # Inject deliberate anomalies: H < L, negative volume, missing close, unexplained jump
    df.iloc[15, df.columns.get_loc("high")] = df.iloc[15]["low"] * 0.9
    df.iloc[30, df.columns.get_loc("volume")] = -10.0
    df.iloc[45, df.columns.get_loc("close")] = np.nan
    df.iloc[70, df.columns.get_loc("close")] *= 1.35
    df.iloc[70, df.columns.get_loc("high")] = max(df.iloc[70]["high"], df.iloc[70]["close"] * 1.01)

    py_clean, py_rep = audit_ohlcv_dataframe("TEST.NS", df, "mock", "v_py", use_rust=False)
    rs_clean, rs_rep = audit_ohlcv_dataframe("TEST.NS", df, "mock", "v_py", use_rust=True)

    pd.testing.assert_frame_equal(py_clean, rs_clean)
    assert py_rep.row_count == rs_rep.row_count
    assert py_rep.missing_value_count == rs_rep.missing_value_count
    assert py_rep.invalid_ohlc_count == rs_rep.invalid_ohlc_count
    assert py_rep.non_monotonic_timestamp_count == rs_rep.non_monotonic_timestamp_count
    assert py_rep.outlier_jump_count == rs_rep.outlier_jump_count


def test_vectorized_engine_rust_python_parity():
    rng = np.random.default_rng(11)
    idx = pd.date_range("2024-01-01", periods=300, freq="B", tz=IST)
    px = pd.DataFrame({f"SYM{i}.NS": 1000.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.015, 300))) for i in range(6)}, index=idx)
    weights = pd.DataFrame(rng.uniform(0.0, 0.35, size=px.shape), columns=px.columns, index=px.index)

    py_eng = VectorizedPortfolioEngine(use_rust=False)
    rs_eng = VectorizedPortfolioEngine(use_rust=True)

    py_sim = py_eng.simulate_weights(px, weights)
    rs_sim = rs_eng.simulate_weights(px, weights)
    for k in ("final_capital", "return_pct", "max_drawdown_pct", "annualized_volatility_pct", "sharpe_ratio", "total_turnover_multiple"):
        assert rs_sim[k] == pytest.approx(py_sim[k], abs=1e-4), f"simulate_weights mismatch on {k}"
    assert np.max(np.abs(np.asarray(py_sim["equity_curve"]) - np.asarray(rs_sim["equity_curve"]))) < 0.02

    py_grid = py_eng.run_ema_crossover_grid(px, [5, 10, 15], [20, 40, 60])
    rs_grid = rs_eng.run_ema_crossover_grid(px, [5, 10, 15], [20, 40, 60])
    assert len(py_grid) == len(rs_grid)
    for r_py, r_rs in zip(py_grid, rs_grid, strict=True):
        assert r_py["fast_window"] == r_rs["fast_window"]
        assert r_py["slow_window"] == r_rs["slow_window"]
        assert r_rs["return_pct"] == pytest.approx(r_py["return_pct"], abs=0.02)
        assert r_rs["sharpe_ratio"] == pytest.approx(r_py["sharpe_ratio"], abs=0.02)


@pytest.mark.parametrize(
    "strategy_cls",
    [
        TrendFollowingStrategy,
        MeanReversionStrategy,
        MomentumBreakoutStrategy,
        VolatilityBreakoutStrategy,
        VWAPReversionStrategy,
    ],
)
@pytest.mark.parametrize("timing", ["next_open", "close"])
def test_backtest_engine_strategies_parity(strategy_cls, timing):
    bars_1d = MockMarketDataSource(seed=42).get_historical_bars(
        "RELIANCE", start_date=IST.localize(datetime(2024, 1, 1)), end_date=IST.localize(datetime(2026, 6, 1)), interval="1d"
    )
    strat = strategy_cls()
    py_res = BacktestEngine(strategy=strat, initial_capital=500000.0, execution_timing=timing, use_rust=False).run("RELIANCE", bars_1d)
    rs_res = BacktestEngine(strategy=strat, initial_capital=500000.0, execution_timing=timing, use_rust=True).run("RELIANCE", bars_1d)

    assert py_res["total_trades"] == rs_res["total_trades"]
    assert rs_res["final_capital"] == pytest.approx(py_res["final_capital"], abs=0.50)
    assert rs_res["total_statutory_costs"] == pytest.approx(py_res["total_statutory_costs"], abs=0.50)
    assert np.max(np.abs(np.asarray(py_res["benchmark_curve"]) - np.asarray(rs_res["benchmark_curve"]))) == pytest.approx(0.0, abs=1e-6)
    assert np.max(np.abs(np.asarray(py_res["equity_curve"]) - np.asarray(rs_res["equity_curve"]))) < 0.50


def test_custom_python_strategy_preserves_fallback():
    class AlwaysHoldCustom(BaseStrategy):
        def __init__(self):
            super().__init__(name="CustomHold")

        def generate_signal(self, symbol: str, df: pd.DataFrame) -> StrategySignal:
            return StrategySignal(symbol=symbol, action="HOLD", strategy_name=self.name, entry_price=float(df["close"].iloc[-1]))

    bars = MockMarketDataSource(seed=10).get_historical_bars(
        "TCS", start_date=IST.localize(datetime(2026, 1, 1)), end_date=IST.localize(datetime(2026, 5, 1)), interval="1d"
    )
    res = BacktestEngine(strategy=AlwaysHoldCustom(), use_rust=True).run("TCS", bars)
    assert res["total_trades"] == 0
    assert res["final_capital"] == 500000.0

    # Sensitivity suite executes cleanly with Rust acceleration enabled
    sens = BacktestResearchSuite(initial_capital=500000.0).run_cost_and_slippage_sensitivity(
        TrendFollowingStrategy(), "TCS", bars, slippage_grid=[0.0005, 0.001], cost_multipliers=[1.0, 2.0]
    )
    assert len(sens) == 4
