use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::io::{extract_f64_vec, extract_i64_vec, pack_f64_columns_le, pack_i64_vec_le};

#[inline]
pub fn ewm_adjust_false(vals: &[f64], alpha: f64, min_periods: usize) -> Vec<f64> {
    let n = vals.len();
    let mut out = vec![f64::NAN; n];
    let mut state = 0.0f64;
    let mut initialized = false;
    let mut count = 0usize;
    let one_minus = 1.0 - alpha;

    for (i, &x) in vals.iter().enumerate() {
        if x.is_finite() {
            if !initialized {
                state = x;
                initialized = true;
            } else {
                state = alpha * x + one_minus * state;
            }
            count += 1;
            if count >= min_periods {
                out[i] = state;
            }
        }
    }
    out
}

#[inline]
pub fn rolling_mean_vec(vals: &[f64], window: usize, min_periods: usize) -> Vec<f64> {
    let n = vals.len();
    let mut out = vec![f64::NAN; n];
    for i in 0..n {
        let start = (i + 1).saturating_sub(window);
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for &v in &vals[start..=i] {
            if v.is_finite() {
                sum += v;
                cnt += 1;
            }
        }
        if cnt > 0 && cnt >= min_periods {
            out[i] = sum / (cnt as f64);
        }
    }
    out
}

#[inline]
pub fn rolling_std_ddof1_vec(vals: &[f64], window: usize, min_periods: usize) -> Vec<f64> {
    let n = vals.len();
    let mut out = vec![f64::NAN; n];
    let eff_min = min_periods.max(2);
    for i in 0..n {
        let start = (i + 1).saturating_sub(window);
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for &v in &vals[start..=i] {
            if v.is_finite() {
                sum += v;
                cnt += 1;
            }
        }
        if cnt >= eff_min {
            let mean = sum / (cnt as f64);
            let mut ssq = 0.0f64;
            for &v in &vals[start..=i] {
                if v.is_finite() {
                    let d = v - mean;
                    ssq += d * d;
                }
            }
            let var = ssq / ((cnt - 1) as f64);
            out[i] = if var > 0.0 { var.sqrt() } else { 0.0 };
        }
    }
    out
}

#[inline]
pub fn rolling_max_vec(vals: &[f64], window: usize, min_periods: usize) -> Vec<f64> {
    let n = vals.len();
    let mut out = vec![f64::NAN; n];
    for i in 0..n {
        let start = (i + 1).saturating_sub(window);
        let mut best = f64::NEG_INFINITY;
        let mut cnt = 0usize;
        for &v in &vals[start..=i] {
            if v.is_finite() {
                if v > best {
                    best = v;
                }
                cnt += 1;
            }
        }
        if cnt > 0 && cnt >= min_periods {
            out[i] = best;
        }
    }
    out
}

#[inline]
pub fn rolling_min_vec(vals: &[f64], window: usize, min_periods: usize) -> Vec<f64> {
    let n = vals.len();
    let mut out = vec![f64::NAN; n];
    for i in 0..n {
        let start = (i + 1).saturating_sub(window);
        let mut best = f64::INFINITY;
        let mut cnt = 0usize;
        for &v in &vals[start..=i] {
            if v.is_finite() {
                if v < best {
                    best = v;
                }
                cnt += 1;
            }
        }
        if cnt > 0 && cnt >= min_periods {
            out[i] = best;
        }
    }
    out
}

#[inline]
pub fn pct_change_vec(vals: &[f64], k: usize) -> Vec<f64> {
    let n = vals.len();
    let mut out = vec![f64::NAN; n];
    for i in k..n {
        let prev = vals[i - k];
        let curr = vals[i];
        if curr.is_finite() && prev.is_finite() && prev != 0.0 {
            out[i] = (curr / prev) - 1.0;
        }
    }
    out
}

#[inline]
pub fn compute_rsi_core(close: &[f64], period: usize) -> Vec<f64> {
    let n = close.len();
    let mut gain = vec![f64::NAN; n];
    let mut loss = vec![f64::NAN; n];
    for i in 1..n {
        if close[i].is_finite() && close[i - 1].is_finite() {
            let d = close[i] - close[i - 1];
            gain[i] = if d > 0.0 { d } else { 0.0 };
            loss[i] = if d < 0.0 { -d } else { 0.0 };
        }
    }
    let alpha = 1.0 / (period as f64);
    let avg_g = ewm_adjust_false(&gain, alpha, period);
    let avg_l = ewm_adjust_false(&loss, alpha, period);

    let mut rsi = vec![50.0f64; n];
    for i in 0..n {
        let g = avg_g[i];
        let l = avg_l[i];
        if g.is_finite() && l.is_finite() && l != 0.0 {
            let rs = g / l;
            rsi[i] = 100.0 - (100.0 / (1.0 + rs));
        }
    }
    rsi
}

#[inline]
pub fn compute_atr_core(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    let n = close.len();
    let mut tr = vec![f64::NAN; n];
    for i in 0..n {
        let hl = high[i] - low[i];
        if i == 0 {
            tr[i] = hl;
        } else {
            let pc = close[i - 1];
            let tr1 = hl;
            let tr2 = (high[i] - pc).abs();
            let tr3 = (low[i] - pc).abs();
            let mut m = f64::NEG_INFINITY;
            for cand in [tr1, tr2, tr3] {
                if cand.is_finite() && cand > m {
                    m = cand;
                }
            }
            tr[i] = if m.is_finite() { m } else { f64::NAN };
        }
    }
    ewm_adjust_false(&tr, 1.0 / (period as f64), period)
}

#[inline]
pub fn compute_vwap_core(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    day_ids: &[i64],
) -> Vec<f64> {
    let n = close.len();
    let mut out = vec![0.0f64; n];
    let mut cum_vol = 0.0f64;
    let mut cum_tp_vol = 0.0f64;
    let mut prev_day = i64::MIN;
    let mut last_valid: Option<f64> = None;

    for i in 0..n {
        let day = day_ids.get(i).copied().unwrap_or(0);
        if i == 0 || day != prev_day {
            cum_vol = 0.0;
            cum_tp_vol = 0.0;
            prev_day = day;
        }
        let tp = (high[i] + low[i] + close[i]) / 3.0;
        let v = volume[i];
        cum_vol += v;
        cum_tp_vol += tp * v;
        if cum_vol != 0.0 && cum_vol.is_finite() {
            let vw = cum_tp_vol / cum_vol;
            out[i] = vw;
            last_valid = Some(vw);
        } else {
            out[i] = last_valid.unwrap_or(tp);
        }
    }
    out
}

fn compute_market_features_core(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    day_ids: &[i64],
    periods_per_year: i64,
) -> Vec<(&'static str, Vec<f64>)> {
    let n = close.len();
    let ann = (periods_per_year.max(1) as f64).sqrt();
    let ret_1 = pct_change_vec(close, 1);
    let mut log_ret_1 = vec![f64::NAN; n];
    for i in 1..n {
        if close[i] > 0.0 && close[i - 1] > 0.0 {
            log_ret_1[i] = (close[i] / close[i - 1]).ln();
        }
    }
    let ret_5 = pct_change_vec(close, 5);
    let ret_20 = pct_change_vec(close, 20);
    let roll_high_20 = rolling_max_vec(close, 20, 1);
    let mut drawdown_20 = vec![f64::NAN; n];
    for i in 0..n {
        let rh = roll_high_20[i];
        if rh.is_finite() && rh != 0.0 {
            drawdown_20[i] = (close[i] / rh) - 1.0;
        }
    }
    let rsi_14 = compute_rsi_core(close, 14);
    let sma_20 = rolling_mean_vec(close, 20, 20);

    let rvol_20_raw = rolling_std_ddof1_vec(&log_ret_1, 20, 10);
    let realized_vol_20: Vec<f64> = rvol_20_raw.iter().map(|v| v * ann).collect();
    let rvol_60_raw = rolling_std_ddof1_vec(&log_ret_1, 60, 20);
    let rolling_vol_60: Vec<f64> = rvol_60_raw.iter().map(|v| v * ann).collect();

    let ln2 = 2.0f64.ln();
    let mut park_sq = vec![f64::NAN; n];
    let mut gk_var = vec![f64::NAN; n];
    for i in 0..n {
        let hl_ok = high[i].is_finite() && low[i].is_finite() && low[i] > 0.0;
        let hl_ratio = if hl_ok {
            (high[i] / low[i]).max(1.0).ln()
        } else {
            f64::NAN
        };
        if hl_ratio.is_finite() {
            park_sq[i] = (hl_ratio * hl_ratio) / (4.0 * ln2);
        }
        if hl_ratio.is_finite() && open[i].is_finite() && open[i] > 0.0 && close[i].is_finite() {
            let co_ratio = (close[i] / open[i]).max(1e-6).ln();
            let val = 0.5 * (hl_ratio * hl_ratio) - (2.0 * ln2 - 1.0) * (co_ratio * co_ratio);
            gk_var[i] = val.max(0.0);
        }
    }
    let park_mean = rolling_mean_vec(&park_sq, 20, 10);
    let parkinson_vol_20: Vec<f64> = park_mean
        .into_iter()
        .map(|v| if v.is_finite() { v.sqrt() * ann } else { f64::NAN })
        .collect();
    let gk_mean = rolling_mean_vec(&gk_var, 20, 10);
    let garman_klass_vol_20: Vec<f64> = gk_mean
        .into_iter()
        .map(|v| if v.is_finite() { v.sqrt() * ann } else { f64::NAN })
        .collect();
    let atr_14 = compute_atr_core(high, low, close, 14);

    let vol_mean = rolling_mean_vec(volume, 20, 10);
    let vol_std = rolling_std_ddof1_vec(volume, 20, 10);
    let mut volume_z_20 = vec![f64::NAN; n];
    let mut rupee_turnover = vec![0.0f64; n];
    let mut amihud_raw = vec![f64::NAN; n];
    for i in 0..n {
        if vol_mean[i].is_finite() && vol_std[i].is_finite() && vol_std[i] != 0.0 {
            volume_z_20[i] = (volume[i] - vol_mean[i]) / vol_std[i];
        }
        let rt = close[i] * volume[i];
        rupee_turnover[i] = rt;
        let tm = rt / 1e6;
        if ret_1[i].is_finite() && tm.is_finite() && tm != 0.0 {
            amihud_raw[i] = ret_1[i].abs() / tm;
        }
    }
    let amihud_illiq_20 = rolling_mean_vec(&amihud_raw, 20, 5);
    let vwap = compute_vwap_core(high, low, close, volume, day_ids);

    vec![
        ("ret_1", ret_1),
        ("log_ret_1", log_ret_1),
        ("ret_5", ret_5),
        ("ret_20", ret_20),
        ("drawdown_20", drawdown_20),
        ("rsi_14", rsi_14),
        ("sma_20", sma_20),
        ("realized_vol_20", realized_vol_20),
        ("rolling_vol_60", rolling_vol_60),
        ("parkinson_vol_20", parkinson_vol_20),
        ("garman_klass_vol_20", garman_klass_vol_20),
        ("atr_14", atr_14),
        ("volume_z_20", volume_z_20),
        ("rupee_turnover", rupee_turnover),
        ("amihud_illiq_20", amihud_illiq_20),
        ("vwap", vwap),
    ]
}

#[pyfunction]
#[pyo3(signature = (open, high, low, close, volume, day_ids, periods_per_year = 252))]
pub fn compute_market_features_rs<'py>(
    py: Python<'py>,
    open: &Bound<'py, PyAny>,
    high: &Bound<'py, PyAny>,
    low: &Bound<'py, PyAny>,
    close: &Bound<'py, PyAny>,
    volume: &Bound<'py, PyAny>,
    day_ids: &Bound<'py, PyAny>,
    periods_per_year: i64,
) -> PyResult<Bound<'py, PyDict>> {
    let o = extract_f64_vec(py, open)?;
    let h = extract_f64_vec(py, high)?;
    let l = extract_f64_vec(py, low)?;
    let c = extract_f64_vec(py, close)?;
    let v = extract_f64_vec(py, volume)?;
    let d = extract_i64_vec(py, day_ids)?;
    let n = c.len();
    if o.len() != n || h.len() != n || l.len() != n || v.len() != n {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Input OHLCV arrays must have matching lengths",
        ));
    }

    let cols = py.allow_threads(|| compute_market_features_core(&o, &h, &l, &c, &v, &d, periods_per_year));
    let dict = PyDict::new(py);
    for (name, arr) in cols {
        dict.set_item(name, arr)?;
    }
    Ok(dict)
}

#[pyfunction]
#[pyo3(signature = (open, high, low, close, volume, day_ids, periods_per_year = 252))]
pub fn compute_market_features_packed_rs<'py>(
    py: Python<'py>,
    open: &Bound<'py, PyAny>,
    high: &Bound<'py, PyAny>,
    low: &Bound<'py, PyAny>,
    close: &Bound<'py, PyAny>,
    volume: &Bound<'py, PyAny>,
    day_ids: &Bound<'py, PyAny>,
    periods_per_year: i64,
) -> PyResult<(Vec<String>, Bound<'py, PyBytes>)> {
    let o = extract_f64_vec(py, open)?;
    let h = extract_f64_vec(py, high)?;
    let l = extract_f64_vec(py, low)?;
    let c = extract_f64_vec(py, close)?;
    let v = extract_f64_vec(py, volume)?;
    let d = extract_i64_vec(py, day_ids)?;
    let n = c.len();
    if o.len() != n || h.len() != n || l.len() != n || v.len() != n {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Input OHLCV arrays must have matching lengths",
        ));
    }

    let cols = py.allow_threads(|| compute_market_features_core(&o, &h, &l, &c, &v, &d, periods_per_year));
    Ok(pack_f64_columns_le(py, &cols))
}

fn compute_extract_features_core(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    day_ids: &[i64],
) -> (Vec<(&'static str, Vec<f64>)>, Vec<i64>) {
    let n = close.len();
    let ema_9 = ewm_adjust_false(close, 2.0 / 10.0, 1);
    let ema_20 = ewm_adjust_false(close, 2.0 / 21.0, 1);
    let ema_50 = ewm_adjust_false(close, 2.0 / 51.0, 1);
    let ema_200 = ewm_adjust_false(close, 2.0 / 201.0, 1);

    let atr_14 = compute_atr_core(high, low, close, 14);
    let bb_mid = rolling_mean_vec(close, 20, 20);
    let bb_std = rolling_std_ddof1_vec(close, 20, 20);
    let mut bb_upper = vec![f64::NAN; n];
    let mut bb_lower = vec![f64::NAN; n];
    let mut bb_width = vec![f64::NAN; n];
    for i in 0..n {
        if bb_mid[i].is_finite() && bb_std[i].is_finite() {
            let u = bb_mid[i] + 2.0 * bb_std[i];
            let l = bb_mid[i] - 2.0 * bb_std[i];
            bb_upper[i] = u;
            bb_lower[i] = l;
            if bb_mid[i] != 0.0 {
                bb_width[i] = (u - l) / bb_mid[i];
            }
        }
    }

    let rsi_14 = compute_rsi_core(close, 14);

    let ema_12 = ewm_adjust_false(close, 2.0 / 13.0, 1);
    let ema_26 = ewm_adjust_false(close, 2.0 / 27.0, 1);
    let mut macd = vec![f64::NAN; n];
    for i in 0..n {
        macd[i] = ema_12[i] - ema_26[i];
    }
    let macd_signal = ewm_adjust_false(&macd, 2.0 / 10.0, 1);
    let mut macd_hist = vec![f64::NAN; n];
    for i in 0..n {
        macd_hist[i] = macd[i] - macd_signal[i];
    }

    let mut plus_dm = vec![0.0f64; n];
    let mut minus_dm = vec![0.0f64; n];
    for i in 1..n {
        let up = high[i] - high[i - 1];
        let dn = low[i - 1] - low[i];
        if up > dn && up > 0.0 {
            plus_dm[i] = up;
        }
        if dn > up && dn > 0.0 {
            minus_dm[i] = dn;
        }
    }
    let alpha14 = 1.0 / 14.0;
    let sm_plus = ewm_adjust_false(&plus_dm, alpha14, 14);
    let sm_minus = ewm_adjust_false(&minus_dm, alpha14, 14);
    let mut plus_di = vec![f64::NAN; n];
    let mut minus_di = vec![f64::NAN; n];
    let mut dx = vec![0.0f64; n];
    for i in 0..n {
        if sm_plus[i].is_finite() && atr_14[i].is_finite() {
            plus_di[i] = 100.0 * (sm_plus[i] / atr_14[i]);
        }
        if sm_minus[i].is_finite() && atr_14[i].is_finite() {
            minus_di[i] = 100.0 * (sm_minus[i] / atr_14[i]);
        }
        let sum_di = plus_di[i] + minus_di[i];
        if sum_di.is_finite() && sum_di != 0.0 {
            dx[i] = 100.0 * (plus_di[i] - minus_di[i]).abs() / sum_di;
        }
    }
    let adx = ewm_adjust_false(&dx, alpha14, 14);

    let atr_10 = compute_atr_core(high, low, close, 10);
    let mut b_up = vec![0.0f64; n];
    let mut b_low = vec![0.0f64; n];
    for i in 0..n {
        let a = if atr_10[i].is_finite() {
            atr_10[i]
        } else {
            high[i] - low[i]
        };
        let hl2 = (high[i] + low[i]) * 0.5;
        b_up[i] = hl2 + 3.0 * a;
        b_low[i] = hl2 - 3.0 * a;
    }
    let mut up_arr = vec![0.0f64; n];
    let mut low_arr = vec![0.0f64; n];
    let mut tr_arr = vec![1i64; n];
    for i in 0..n {
        if i == 0 || !up_arr[i - 1].is_finite() {
            up_arr[i] = b_up[i];
            low_arr[i] = b_low[i];
            tr_arr[i] = 1;
            continue;
        }
        let prev_up = up_arr[i - 1];
        let prev_low = low_arr[i - 1];
        let prev_c = close[i - 1];
        let curr_c = close[i];
        up_arr[i] = if b_up[i] < prev_up || prev_c > prev_up {
            b_up[i]
        } else {
            prev_up
        };
        low_arr[i] = if b_low[i] > prev_low || prev_c < prev_low {
            b_low[i]
        } else {
            prev_low
        };
        let prev_t = tr_arr[i - 1];
        if prev_t == 1 && curr_c < low_arr[i] {
            tr_arr[i] = -1;
        } else if prev_t == -1 && curr_c > up_arr[i] {
            tr_arr[i] = 1;
        } else {
            tr_arr[i] = prev_t;
        }
    }
    let mut supertrend = vec![0.0f64; n];
    for i in 0..n {
        supertrend[i] = if tr_arr[i] == 1 { low_arr[i] } else { up_arr[i] };
    }

    let donchian_upper = rolling_max_vec(high, 20, 20);
    let donchian_lower = rolling_min_vec(low, 20, 20);
    let vol_sma = rolling_mean_vec(volume, 20, 20);
    let mut vol_surge = vec![1.0f64; n];
    for i in 0..n {
        if vol_sma[i].is_finite() && vol_sma[i] != 0.0 && volume[i].is_finite() {
            vol_surge[i] = volume[i] / vol_sma[i];
        }
    }
    let vwap = compute_vwap_core(high, low, close, volume, day_ids);

    let fcols = vec![
        ("ema_9", ema_9),
        ("ema_20", ema_20),
        ("ema_50", ema_50),
        ("ema_200", ema_200),
        ("atr_14", atr_14),
        ("bb_mid", bb_mid),
        ("bb_upper", bb_upper),
        ("bb_lower", bb_lower),
        ("bb_width", bb_width),
        ("rsi_14", rsi_14),
        ("macd", macd),
        ("macd_signal", macd_signal),
        ("macd_hist", macd_hist),
        ("adx", adx),
        ("plus_di", plus_di),
        ("minus_di", minus_di),
        ("supertrend", supertrend),
        ("donchian_upper", donchian_upper),
        ("donchian_lower", donchian_lower),
        ("vol_surge", vol_surge),
        ("vwap", vwap),
    ];
    (fcols, tr_arr)
}

#[pyfunction]
#[pyo3(signature = (high, low, close, volume, day_ids))]
pub fn compute_extract_features_rs<'py>(
    py: Python<'py>,
    high: &Bound<'py, PyAny>,
    low: &Bound<'py, PyAny>,
    close: &Bound<'py, PyAny>,
    volume: &Bound<'py, PyAny>,
    day_ids: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let h = extract_f64_vec(py, high)?;
    let l = extract_f64_vec(py, low)?;
    let c = extract_f64_vec(py, close)?;
    let v = extract_f64_vec(py, volume)?;
    let d = extract_i64_vec(py, day_ids)?;
    let n = c.len();
    if h.len() != n || l.len() != n || v.len() != n {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Input HLCV arrays must have matching lengths",
        ));
    }

    let (float_cols, st_dir) = py.allow_threads(|| compute_extract_features_core(&h, &l, &c, &v, &d));
    let dict = PyDict::new(py);
    for (name, arr) in float_cols {
        dict.set_item(name, arr)?;
    }
    dict.set_item("supertrend_dir", st_dir)?;
    Ok(dict)
}

#[pyfunction]
#[pyo3(signature = (high, low, close, volume, day_ids))]
pub fn compute_extract_features_packed_rs<'py>(
    py: Python<'py>,
    high: &Bound<'py, PyAny>,
    low: &Bound<'py, PyAny>,
    close: &Bound<'py, PyAny>,
    volume: &Bound<'py, PyAny>,
    day_ids: &Bound<'py, PyAny>,
) -> PyResult<(Vec<String>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let h = extract_f64_vec(py, high)?;
    let l = extract_f64_vec(py, low)?;
    let c = extract_f64_vec(py, close)?;
    let v = extract_f64_vec(py, volume)?;
    let d = extract_i64_vec(py, day_ids)?;
    let n = c.len();
    if h.len() != n || l.len() != n || v.len() != n {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Input HLCV arrays must have matching lengths",
        ));
    }

    let (float_cols, st_dir) = py.allow_threads(|| compute_extract_features_core(&h, &l, &c, &v, &d));
    let (names, fbytes) = pack_f64_columns_le(py, &float_cols);
    let ibytes = pack_i64_vec_le(py, &st_dir);
    Ok((names, fbytes, ibytes))
}

#[pyfunction]
#[pyo3(signature = (timestamps_ns, open, high, low, close, volume, outlier_jump_pct = 0.22))]
pub fn audit_ohlcv_arrays_rs<'py>(
    py: Python<'py>,
    timestamps_ns: &Bound<'py, PyAny>,
    open: &Bound<'py, PyAny>,
    high: &Bound<'py, PyAny>,
    low: &Bound<'py, PyAny>,
    close: &Bound<'py, PyAny>,
    volume: &Bound<'py, PyAny>,
    outlier_jump_pct: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let ts = extract_i64_vec(py, timestamps_ns)?;
    let o = extract_f64_vec(py, open)?;
    let h = extract_f64_vec(py, high)?;
    let l = extract_f64_vec(py, low)?;
    let c = extract_f64_vec(py, close)?;
    let v = extract_f64_vec(py, volume)?;
    let n = ts.len();
    if o.len() != n || h.len() != n || l.len() != n || c.len() != n || v.len() != n {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Input arrays must have equal length",
        ));
    }

    let (non_mono, missing_cells, invalid_mask, jump_indices) = py.allow_threads(|| {
        let mut non_mono_cnt = 0i64;
        let mut missing_cnt = 0i64;
        let mut invalid = vec![false; n];
        let mut jumps: Vec<usize> = Vec::new();
        let mut prev_valid_close: Option<f64> = None;

        for i in 0..n {
            if i > 0 && ts[i] < ts[i - 1] {
                non_mono_cnt += 1;
            }
            let vals = [o[i], h[i], l[i], c[i], v[i]];
            let mut has_nan = false;
            for val in vals {
                if !val.is_finite() {
                    missing_cnt += 1;
                    has_nan = true;
                }
            }
            if has_nan {
                invalid[i] = true;
                continue;
            }
            let max_oc = o[i].max(c[i]);
            let min_oc = o[i].min(c[i]);
            let bad = o[i] <= 0.0
                || h[i] <= 0.0
                || l[i] <= 0.0
                || c[i] <= 0.0
                || h[i] < l[i]
                || h[i] < max_oc
                || l[i] > min_oc
                || v[i] < 0.0;
            if bad {
                invalid[i] = true;
            } else {
                if let Some(pc) = prev_valid_close {
                    if pc > 0.0 && ((c[i] - pc).abs() / pc) > outlier_jump_pct {
                        jumps.push(i);
                    }
                }
                prev_valid_close = Some(c[i]);
            }
        }
        (non_mono_cnt, missing_cnt, invalid, jumps)
    });

    let d = PyDict::new(py);
    d.set_item("non_monotonic_count", non_mono)?;
    d.set_item("missing_cell_count", missing_cells)?;
    d.set_item("invalid_mask", invalid_mask)?;
    d.set_item("jump_indices", jump_indices)?;
    Ok(d)
}
