"""Typed PyO3 Rust bridge for ApexQuant hot numerical kernels with safe pure-Python fallback."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

try:
    import apexquant_rs as _rs  # type: ignore[import-not-found]

    HAS_RUST_BACKEND: bool = True
    RUST_BACKEND_VERSION: str = str(getattr(_rs, "__version__", "0.1.0"))
    RUST_IMPORT_ERROR: Optional[str] = None
except Exception as exc:  # pragma: no cover - triggered only when native wheel unavailable
    _rs = None
    HAS_RUST_BACKEND = False
    RUST_BACKEND_VERSION = "unavailable"
    RUST_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


def get_rust_module() -> Any:
    """Returns compiled `apexquant_rs` module when available, else None."""
    return _rs


def rust_backend_status() -> Dict[str, Any]:
    """Reports honest runtime availability of compiled PyO3 Rust acceleration."""
    return {
        "active": HAS_RUST_BACKEND,
        "module": "apexquant_rs",
        "version": RUST_BACKEND_VERSION,
        "error": RUST_IMPORT_ERROR,
    }


def extract_session_day_ids(index: pd.Index) -> np.ndarray:
    """Extracts fast integer YYYYMMDD session IDs matching `pd.DatetimeIndex.date` grouping."""
    n = len(index)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if isinstance(index, pd.DatetimeIndex):
        return (index.year * 10000 + index.month * 100 + index.day).to_numpy(dtype=np.int64)
    return np.zeros(n, dtype=np.int64)


def compute_market_features_rust_df(df: pd.DataFrame, periods_per_year: int = 252) -> pd.DataFrame:
    """Computes all 16 FeatureRegistry causal market features using compiled Rust."""
    if _rs is None:
        raise RuntimeError("apexquant_rs native extension is not loaded")
    n = len(df)
    day_ids = extract_session_day_ids(df.index)
    names, fbytes = _rs.compute_market_features_packed_rs(
        np.ascontiguousarray(df["open"], dtype=np.float64),
        np.ascontiguousarray(df["high"], dtype=np.float64),
        np.ascontiguousarray(df["low"], dtype=np.float64),
        np.ascontiguousarray(df["close"], dtype=np.float64),
        np.ascontiguousarray(df["volume"], dtype=np.float64),
        np.ascontiguousarray(day_ids, dtype=np.int64),
        int(periods_per_year),
    )
    mat = np.array(
        np.frombuffer(fbytes, dtype=np.dtype("<f8")).reshape(len(names), n),
        copy=True,
    )
    out = pd.DataFrame(index=df.index)
    for idx, col in enumerate(names):
        out[col] = mat[idx]
    return out


def compute_extract_features_rust_df(df: pd.DataFrame) -> pd.DataFrame:
    """Computes all 22 `extract_features` columns cleanly using compiled Rust."""
    if _rs is None:
        raise RuntimeError("apexquant_rs native extension is not loaded")
    n = len(df)
    day_ids = extract_session_day_ids(df.index)
    names, fbytes, ibytes = _rs.compute_extract_features_packed_rs(
        np.ascontiguousarray(df["high"], dtype=np.float64),
        np.ascontiguousarray(df["low"], dtype=np.float64),
        np.ascontiguousarray(df["close"], dtype=np.float64),
        np.ascontiguousarray(df["volume"], dtype=np.float64),
        np.ascontiguousarray(day_ids, dtype=np.int64),
    )
    mat = np.array(
        np.frombuffer(fbytes, dtype=np.dtype("<f8")).reshape(len(names), n),
        copy=True,
    )
    st_dir = np.array(np.frombuffer(ibytes, dtype=np.dtype("<i8")), copy=True).astype(int)

    out = df.copy()
    # Preserve exact column order matching pure-Python extract_features
    ordered_float_cols = {nm: mat[idx] for idx, nm in enumerate(names)}
    for col in (
        "ema_9",
        "ema_20",
        "ema_50",
        "ema_200",
        "atr_14",
        "bb_mid",
        "bb_upper",
        "bb_lower",
        "bb_width",
        "rsi_14",
        "macd",
        "macd_signal",
        "macd_hist",
        "adx",
        "plus_di",
        "minus_di",
        "supertrend",
    ):
        out[col] = ordered_float_cols[col]
    out["supertrend_dir"] = st_dir
    for col in ("donchian_upper", "donchian_lower", "vol_surge", "vwap"):
        out[col] = ordered_float_cols[col]
    return out


def simulate_weights_rust(
    close_mat: np.ndarray,
    weight_mat: np.ndarray,
    initial_capital: float,
    fee_rate: float,
    periods_per_year: int,
    risk_free_rate_annual: float,
) -> Dict[str, Any]:
    """Delegates (T x N) vectorized portfolio simulation to compiled Rust."""
    if _rs is None:
        raise RuntimeError("apexquant_rs native extension is not loaded")
    n_rows, n_cols = close_mat.shape
    return dict(
        _rs.simulate_weights_rs(
            np.ascontiguousarray(close_mat, dtype=np.float64).ravel(),
            np.ascontiguousarray(weight_mat, dtype=np.float64).ravel(),
            int(n_rows),
            int(n_cols),
            float(initial_capital),
            float(fee_rate),
            int(periods_per_year),
            float(risk_free_rate_annual),
        )
    )


def run_ema_crossover_grid_rust(
    close_mat: np.ndarray,
    fast_windows: List[int],
    slow_windows: List[int],
    initial_capital: float,
    fee_rate: float,
    periods_per_year: int,
    risk_free_rate_annual: float,
) -> List[Dict[str, Any]]:
    """Delegates (fast x slow) EMA crossover matrix sweep to compiled Rust."""
    if _rs is None:
        raise RuntimeError("apexquant_rs native extension is not loaded")
    n_rows, n_cols = close_mat.shape
    return list(
        _rs.run_ema_crossover_grid_rs(
            np.ascontiguousarray(close_mat, dtype=np.float64).ravel(),
            int(n_rows),
            int(n_cols),
            [int(w) for w in fast_windows],
            [int(w) for w in slow_windows],
            float(initial_capital),
            float(fee_rate),
            int(periods_per_year),
            float(risk_free_rate_annual),
        )
    )


def calculate_performance_metrics_rust(
    equity_curve: List[float],
    trades: List[Dict[str, Any]],
    risk_free_rate_annual: float,
    periods_per_year: int,
    benchmark_curve: Optional[List[float]],
    bar_exposures: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Computes backtest equity/risk metrics and benchmark stats in Rust."""
    if _rs is None:
        raise RuntimeError("apexquant_rs native extension is not loaded")
    eq_arr = np.asarray(equity_curve, dtype=np.float64)
    pnls_arr = np.asarray([float(t.get("net_pnl", 0.0)) for t in trades], dtype=np.float64)
    charges_arr = np.asarray([float(t.get("total_charges", 0.0)) for t in trades], dtype=np.float64)
    turns_arr = np.asarray([float(t.get("turnover", 0.0)) for t in trades], dtype=np.float64)
    bm_arg = (
        np.asarray(benchmark_curve, dtype=np.float64)
        if benchmark_curve is not None and len(benchmark_curve) == len(equity_curve) and len(benchmark_curve) > 0 and benchmark_curve[0] > 0
        else None
    )
    exp_arg = (
        np.asarray(bar_exposures, dtype=np.float64)
        if bar_exposures is not None and len(bar_exposures) == max(0, len(equity_curve) - 1) and len(bar_exposures) > 0
        else None
    )
    return dict(
        _rs.calculate_performance_metrics_rs(
            eq_arr,
            pnls_arr,
            charges_arr,
            turns_arr,
            float(risk_free_rate_annual),
            int(periods_per_year),
            bm_arg,
            exp_arg,
        )
    )


def _safe_num_arr(series: pd.Series, default: float = 0.0) -> np.ndarray:
    arr = series.to_numpy(dtype=np.float64, copy=False)
    return np.where(np.isfinite(arr), arr, default)


def extract_builtin_strategy_signals(
    strategy: Any,
    feat_df: pd.DataFrame,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Vectorizes signal generation for built-in stateless ApexQuant strategies cleanly.

    Returns (actions[int8], stop_losses[f64], targets[f64]) or None for custom subclasses.
    """
    cls_name = type(strategy).__name__
    n = len(feat_df)
    if n == 0:
        return None

    actions = np.zeros(n, dtype=np.int8)
    stop_losses = np.zeros(n, dtype=np.float64)
    targets = np.zeros(n, dtype=np.float64)
    idx = np.arange(n)

    if cls_name == "TrendFollowingStrategy" and type(strategy).__module__.endswith("trend_following"):
        ef_col = f"ema_{strategy.ema_fast}"
        es_col = f"ema_{strategy.ema_slow}"
        if ef_col not in feat_df.columns or es_col not in feat_df.columns:
            return None
        min_len = max(int(strategy.ema_slow), 35)
        c = feat_df["close"].to_numpy(dtype=np.float64)
        atr = np.maximum(feat_df["atr_14"].to_numpy(dtype=np.float64), 1.0)
        ef = feat_df[ef_col].to_numpy(dtype=np.float64)
        es = feat_df[es_col].to_numpy(dtype=np.float64)
        adx = feat_df["adx"].to_numpy(dtype=np.float64)
        st_dir = feat_df["supertrend_dir"].to_numpy(dtype=np.int64)
        st_val = feat_df["supertrend"].to_numpy(dtype=np.float64)

        buy_m = (idx + 1 >= min_len) & (ef > es) & (adx >= strategy.min_adx) & (st_dir == 1) & (c > st_val) & (c > ef)
        sell_m = (idx + 1 >= min_len) & (~buy_m) & (ef < es) & (adx >= strategy.min_adx) & (st_dir == -1) & (c < st_val) & (c < ef)

        actions[buy_m] = 1
        stop_losses[buy_m] = np.round(np.maximum(st_val[buy_m], c[buy_m] - strategy.atr_multiplier_stop * atr[buy_m]), 2)
        targets[buy_m] = np.round(c[buy_m] + strategy.atr_multiplier_target * atr[buy_m], 2)
        actions[sell_m] = -1
        stop_losses[sell_m] = np.round(np.minimum(st_val[sell_m], c[sell_m] + strategy.atr_multiplier_stop * atr[sell_m]), 2)
        targets[sell_m] = np.round(c[sell_m] - strategy.atr_multiplier_target * atr[sell_m], 2)
        return actions, stop_losses, targets

    if cls_name == "MeanReversionStrategy" and type(strategy).__module__.endswith("mean_reversion"):
        c = feat_df["close"].to_numpy(dtype=np.float64)
        low = feat_df["low"].to_numpy(dtype=np.float64)
        high = feat_df["high"].to_numpy(dtype=np.float64)
        bb_u = feat_df["bb_upper"].to_numpy(dtype=np.float64)
        bb_l = feat_df["bb_lower"].to_numpy(dtype=np.float64)
        rsi = feat_df["rsi_14"].to_numpy(dtype=np.float64)
        vwap = feat_df["vwap"].to_numpy(dtype=np.float64)
        atr = np.maximum(feat_df["atr_14"].to_numpy(dtype=np.float64), 1.0)

        sl_buy = np.round(c - strategy.atr_stop_multiplier * atr, 2)
        tgt_all = np.round(vwap, 2)
        buy_m = (idx + 1 >= 30) & (low <= bb_l) & (rsi <= strategy.rsi_oversold) & (vwap > c) & ((tgt_all - c) >= (c - sl_buy))

        sl_sell = np.round(c + strategy.atr_stop_multiplier * atr, 2)
        sell_m = (idx + 1 >= 30) & (~buy_m) & (high >= bb_u) & (rsi >= strategy.rsi_overbought) & (vwap < c) & ((c - tgt_all) >= (sl_sell - c))

        actions[buy_m] = 1
        stop_losses[buy_m] = sl_buy[buy_m]
        targets[buy_m] = tgt_all[buy_m]
        actions[sell_m] = -1
        stop_losses[sell_m] = sl_sell[sell_m]
        targets[sell_m] = tgt_all[sell_m]
        return actions, stop_losses, targets

    if cls_name == "MomentumBreakoutStrategy" and type(strategy).__module__.endswith("momentum_breakout"):
        if int(strategy.donchian_period) != 20:
            return None
        min_len = int(strategy.donchian_period) + 10
        c = feat_df["close"].to_numpy(dtype=np.float64)
        high = feat_df["high"].to_numpy(dtype=np.float64)
        low = feat_df["low"].to_numpy(dtype=np.float64)
        d_up = feat_df["donchian_upper"].shift(1).to_numpy(dtype=np.float64)
        d_low = feat_df["donchian_lower"].shift(1).to_numpy(dtype=np.float64)
        vol_s = feat_df["vol_surge"].to_numpy(dtype=np.float64)
        rsi = feat_df["rsi_14"].to_numpy(dtype=np.float64)
        atr = np.maximum(feat_df["atr_14"].to_numpy(dtype=np.float64), 1.0)
        sdist = strategy.atr_stop_multiplier * atr

        buy_m = (idx + 1 >= min_len) & (high >= d_up) & (vol_s >= strategy.volume_surge_min) & (rsi >= strategy.rsi_bullish_min) & (rsi <= strategy.rsi_bullish_max)
        sell_m = (idx + 1 >= min_len) & (~buy_m) & (low <= d_low) & (vol_s >= strategy.volume_surge_min) & (rsi >= (100.0 - strategy.rsi_bullish_max)) & (rsi <= (100.0 - strategy.rsi_bullish_min))

        actions[buy_m] = 1
        stop_losses[buy_m] = np.round(c[buy_m] - sdist[buy_m], 2)
        targets[buy_m] = np.round(c[buy_m] + sdist[buy_m] * strategy.risk_reward_ratio, 2)
        actions[sell_m] = -1
        stop_losses[sell_m] = np.round(c[sell_m] + sdist[sell_m], 2)
        targets[sell_m] = np.round(c[sell_m] - sdist[sell_m] * strategy.risk_reward_ratio, 2)
        return actions, stop_losses, targets

    if cls_name == "VolatilityBreakoutStrategy" and type(strategy).__module__.endswith("volatility_breakout"):
        c = feat_df["close"].to_numpy(dtype=np.float64)
        bb_u = feat_df["bb_upper"].to_numpy(dtype=np.float64)
        bb_l = feat_df["bb_lower"].to_numpy(dtype=np.float64)
        curr_w = feat_df["bb_width"].to_numpy(dtype=np.float64)
        prev_w = feat_df["bb_width"].shift(1).to_numpy(dtype=np.float64)
        atr = np.maximum(feat_df["atr_14"].to_numpy(dtype=np.float64), 1.0)
        vol_s = feat_df["vol_surge"].to_numpy(dtype=np.float64)

        squeeze = (idx + 1 >= 30) & (prev_w <= strategy.bandwidth_threshold) & (curr_w > prev_w) & (vol_s >= 1.2)
        buy_m = squeeze & (c > bb_u)
        sell_m = squeeze & (~buy_m) & (c < bb_l)

        actions[buy_m] = 1
        stop_losses[buy_m] = np.round(c[buy_m] - strategy.atr_multiplier_stop * atr[buy_m], 2)
        targets[buy_m] = np.round(c[buy_m] + strategy.atr_multiplier_target * atr[buy_m], 2)
        actions[sell_m] = -1
        stop_losses[sell_m] = np.round(c[sell_m] + strategy.atr_multiplier_stop * atr[sell_m], 2)
        targets[sell_m] = np.round(c[sell_m] - strategy.atr_multiplier_target * atr[sell_m], 2)
        return actions, stop_losses, targets

    if cls_name == "VWAPReversionStrategy" and type(strategy).__module__.endswith("vwap_reversion"):
        c = np.round(_safe_num_arr(feat_df["close"], 0.0), 2)
        vwap = np.round(_safe_num_arr(feat_df["vwap"], 0.0), 2)
        rsi = np.round(_safe_num_arr(feat_df["rsi_14"], 50.0), 2)
        atr = np.round(_safe_num_arr(feat_df["atr_14"], 0.0), 2)
        vol_s = np.round(_safe_num_arr(feat_df["vol_surge"], 1.0), 2)
        bb_l = np.round(_safe_num_arr(feat_df["bb_lower"], 0.0), 2)
        bb_u = np.round(_safe_num_arr(feat_df["bb_upper"], 0.0), 2)

        valid = (idx + 1 >= 20) & (c > 0.0) & (vwap > 0.0) & (atr > 0.0)
        vwap_dev = np.where(vwap > 0.0, (c - vwap) / np.where(vwap > 0.0, vwap, 1.0), 0.0)

        sl_buy = np.round(c - strategy.atr_multiplier * atr, 2)
        tgt_all = np.round(vwap, 2)
        buy_m = valid & ((vwap_dev <= -strategy.vwap_deviation_threshold) | (c <= bb_l)) & (rsi <= strategy.rsi_oversold) & (vol_s >= strategy.min_vol_surge) & ((tgt_all - c) >= 1.3 * (c - sl_buy))

        sl_sell = np.round(c + strategy.atr_multiplier * atr, 2)
        sell_m = valid & (~buy_m) & ((vwap_dev >= strategy.vwap_deviation_threshold) | (c >= bb_u)) & (rsi >= strategy.rsi_overbought) & (vol_s >= strategy.min_vol_surge) & ((c - tgt_all) >= 1.3 * (sl_sell - c))

        actions[buy_m] = 1
        stop_losses[buy_m] = sl_buy[buy_m]
        targets[buy_m] = tgt_all[buy_m]
        actions[sell_m] = -1
        stop_losses[sell_m] = sl_sell[sell_m]
        targets[sell_m] = tgt_all[sell_m]
        return actions, stop_losses, targets

    return None


def run_chronological_trade_sim_rust(
    *,
    open_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    volumes_arr: np.ndarray,
    session_days_arr: np.ndarray,
    is_squareoff: List[bool],
    actions: np.ndarray,
    signal_sl: np.ndarray,
    signal_tgt: np.ndarray,
    initial_capital: float,
    min_lookback: int,
    slippage_pct: float,
    cost_multiplier: float,
    execution_timing_next_open: bool,
    is_mis: bool,
    periods_per_year: int,
    risk_free_rate_annual: float,
    max_risk_pct: float,
    max_position_pct: float,
    max_volume_pct: float,
    max_bar_participation_pct: float,
    max_portfolio_exposure_pct: float,
    max_daily_loss_pct: float,
    max_drawdown_pct: float,
    breakeven_trigger_r: float,
    min_net_profit_buffer_inr: float,
    tick_size: float,
    cost_rate_kwargs: Dict[str, float],
) -> Dict[str, Any]:
    """Executes single-asset chronological simulation and NSE statutory accounting in Rust."""
    if _rs is None:
        raise RuntimeError("apexquant_rs native extension is not loaded")
    return dict(
        _rs.run_chronological_trade_sim_rs(
            np.ascontiguousarray(open_arr, dtype=np.float64),
            np.ascontiguousarray(high_arr, dtype=np.float64),
            np.ascontiguousarray(low_arr, dtype=np.float64),
            np.ascontiguousarray(close_arr, dtype=np.float64),
            np.ascontiguousarray(volumes_arr, dtype=np.int64),
            np.ascontiguousarray(session_days_arr, dtype=np.int64),
            is_squareoff,
            np.ascontiguousarray(actions, dtype=np.int8),
            np.ascontiguousarray(signal_sl, dtype=np.float64),
            np.ascontiguousarray(signal_tgt, dtype=np.float64),
            initial_capital=float(initial_capital),
            min_lookback=int(min_lookback),
            slippage_pct=float(slippage_pct),
            cost_multiplier=float(cost_multiplier),
            execution_timing_next_open=bool(execution_timing_next_open),
            is_mis=bool(is_mis),
            periods_per_year=int(periods_per_year),
            risk_free_rate_annual=float(risk_free_rate_annual),
            max_risk_pct=float(max_risk_pct),
            max_position_pct=float(max_position_pct),
            max_volume_pct=float(max_volume_pct),
            max_bar_participation_pct=float(max_bar_participation_pct),
            max_portfolio_exposure_pct=float(max_portfolio_exposure_pct),
            max_daily_loss_pct=float(max_daily_loss_pct),
            max_drawdown_pct=float(max_drawdown_pct),
            breakeven_trigger_r=float(breakeven_trigger_r),
            min_net_profit_buffer_inr=float(min_net_profit_buffer_inr),
            tick_size=float(tick_size),
            **cost_rate_kwargs,
        )
    )
