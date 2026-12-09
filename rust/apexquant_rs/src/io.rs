use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

pub fn extract_f64_vec(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(buf) = PyBuffer::<f64>::get(obj) {
        let len = buf.item_count();
        let mut out = vec![0.0f64; len];
        buf.copy_to_slice(py, &mut out)?;
        return Ok(out);
    }
    obj.extract::<Vec<f64>>()
}

pub fn extract_i64_vec(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    if let Ok(buf) = PyBuffer::<i64>::get(obj) {
        let len = buf.item_count();
        let mut out = vec![0i64; len];
        buf.copy_to_slice(py, &mut out)?;
        return Ok(out);
    }
    obj.extract::<Vec<i64>>()
}

pub fn extract_i8_vec(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<i8>> {
    if let Ok(buf) = PyBuffer::<i8>::get(obj) {
        let len = buf.item_count();
        let mut out = vec![0i8; len];
        buf.copy_to_slice(py, &mut out)?;
        return Ok(out);
    }
    obj.extract::<Vec<i8>>()
}

pub fn extract_bool_vec(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
    if let Ok(buf) = PyBuffer::<u8>::get(obj) {
        let len = buf.item_count();
        let mut raw = vec![0u8; len];
        buf.copy_to_slice(py, &mut raw)?;
        return Ok(raw.into_iter().map(|b| b != 0).collect());
    }
    obj.extract::<Vec<bool>>()
}

pub fn pack_f64_columns_le<'py>(py: Python<'py>, cols: &[(&str, Vec<f64>)]) -> (Vec<String>, Bound<'py, PyBytes>) {
    let n = cols.first().map(|(_, v)| v.len()).unwrap_or(0);
    let mut raw = Vec::with_capacity(cols.len() * n * 8);
    let mut names = Vec::with_capacity(cols.len());
    for (name, arr) in cols {
        names.push((*name).to_string());
        for &v in arr {
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    (names, PyBytes::new(py, &raw))
}

pub fn pack_i64_vec_le<'py>(py: Python<'py>, arr: &[i64]) -> Bound<'py, PyBytes> {
    let mut raw = Vec::with_capacity(arr.len() * 8);
    for &v in arr {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    PyBytes::new(py, &raw)
}
