//! Port of `jax/_src/scipy/stats/multivariate_normal.py`.

use std::f64::consts::PI;
use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, Num, num_to_f64, nums_to_storage, storage_to_nums};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

fn host(array: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    (&**array as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| value_error("expected a host array"))
}

fn to_f64_vec(array: &HostArray) -> Vec<f64> {
    storage_to_nums(array.storage())
        .into_iter()
        .map(num_to_f64)
        .collect()
}

fn scalar_output(val: f64, dtype: DType) -> CoreIrValue {
    let out_dtype = if matches!(dtype, DType::Float64) {
        DType::Float64
    } else {
        DType::Float32
    };
    Arc::new(
        HostArray::from_storage(vec![], nums_to_storage(&[Num::F(val)], out_dtype))
            .expect("scalar shape matches buffer"),
    ) as CoreIrValue
}

/// `jax.scipy.stats.multivariate_normal.logpdf`.
pub fn logpdf(
    x: &CoreIrValue,
    mean: &CoreIrValue,
    cov: &CoreIrValue,
    allow_singular: bool,
) -> Result<CoreIrValue, CoreIrError> {
    if allow_singular {
        return Err(not_implemented(
            "allow_singular argument of multivariate_normal.logpdf",
        ));
    }
    let x_h = host(x)?;
    let mean_h = host(mean)?;
    let cov_h = host(cov)?;

    let x_vals = to_f64_vec(x_h);
    let m_vals = to_f64_vec(mean_h);
    let c_vals = to_f64_vec(cov_h);

    if mean_h.shape().is_empty() {
        let diff = x_vals[0] - m_vals[0];
        let v = c_vals[0];
        let lp = -0.5 * diff * diff / v - 0.5 * ((2.0 * PI).ln() + v.ln());
        return Ok(scalar_output(lp, x_h.dtype()));
    }

    let n = *mean_h.shape().last().unwrap();
    if x_h.shape() != mean_h.shape() {
        return Err(value_error(
            "multivariate_normal.logpdf got incompatible shapes",
        ));
    }
    let diff: Vec<f64> = x_vals
        .iter()
        .zip(m_vals.iter())
        .map(|(xi, mi)| xi - mi)
        .collect();

    if cov_h.shape().is_empty() {
        let v = c_vals[0];
        let quad: f64 = diff.iter().map(|d| d * d).sum();
        let lp = -0.5 * quad / v - (n as f64) * 0.5 * ((2.0 * PI).ln() + v.ln());
        return Ok(scalar_output(lp, x_h.dtype()));
    }

    if cov_h.shape() != [n, n] {
        return Err(value_error(
            "multivariate_normal.logpdf got incompatible shapes",
        ));
    }
    let cov_mat = faer::Mat::from_fn(n, n, |r, c| c_vals[r * n + c]);
    let chol = cov_mat
        .llt(faer::Side::Lower)
        .map_err(|_| value_error("covariance matrix must be positive definite"))?;
    use faer::linalg::solvers::Solve;
    let l = chol.L();
    let rhs = faer::Mat::from_fn(n, 1, |r, _| diff[r]);
    let inv_diff = chol.solve(&rhs);
    let quad: f64 = (0..n).map(|i| diff[i] * inv_diff[(i, 0)]).sum();
    let log_det_half: f64 = (0..n).map(|i| l[(i, i)].ln()).sum();
    let lp = -0.5 * quad - (n as f64) * 0.5 * (2.0 * PI).ln() - log_det_half;
    Ok(scalar_output(lp, x_h.dtype()))
}

/// `jax.scipy.stats.multivariate_normal.pdf`.
pub fn pdf(
    x: &CoreIrValue,
    mean: &CoreIrValue,
    cov: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let lp = logpdf(x, mean, cov, false)?;
    let h = host(&lp)?;
    let v = to_f64_vec(h)[0].exp();
    Ok(scalar_output(v, h.dtype()))
}
