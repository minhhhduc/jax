//! Port of `jax/_src/scipy/cluster/vq.py`.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{
    HostArray, HostStorage, Num, num_to_f64, numpy_promote, nums_to_storage, storage_to_nums,
};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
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

#[doc(hidden)]
pub trait VqOperand: crate::numpy::NumpyOperand {
    type Tuple2;
    fn finish_tuple2(r: Result<(CoreIrValue, CoreIrValue), CoreIrError>) -> Self::Tuple2;
}

macro_rules! impl_core_vq_operand {
    ($($ty:ty),*) => {
        $(
            impl VqOperand for $ty {
                type Tuple2 = Result<(CoreIrValue, CoreIrValue), CoreIrError>;
                fn finish_tuple2(r: Self::Tuple2) -> Self::Tuple2 {
                    r
                }
            }
        )*
    };
}
impl_core_vq_operand!(CoreIrValue, &CoreIrValue, crate::JaxValue, &crate::JaxValue);

macro_rules! impl_array_vq_operand {
    ($($ty:ty),*) => {
        $(
            impl VqOperand for $ty {
                type Tuple2 = (crate::Array, crate::Array);
                fn finish_tuple2(
                    r: Result<(CoreIrValue, CoreIrValue), CoreIrError>,
                ) -> Self::Tuple2 {
                    crate::array::or_panic(r.and_then(|(a, b)| {
                        Ok((crate::Array::from_core(a)?, crate::Array::from_core(b)?))
                    }))
                }
            }
        )*
    };
}
impl_array_vq_operand!(crate::Array, &crate::Array);

/// `jax.scipy.cluster.vq.vq`: assign each observation to its nearest code book
/// entry by Euclidean distance. Returns `(codes, distances)`.
pub fn vq<A: VqOperand + ?Sized, B: crate::numpy::NumpyOperand + ?Sized>(
    obs: &A,
    code_book: &B,
) -> A::Tuple2 {
    A::finish_tuple2((|| vq_with_options_core(&obs.core_value()?, &code_book.core_value()?, true))())
}

/// Source-compatible `check_finite` option; JAX intentionally ignores it.
pub fn vq_with_options<A: VqOperand + ?Sized, B: crate::numpy::NumpyOperand + ?Sized>(
    obs: &A,
    code_book: &B,
    check_finite: bool,
) -> A::Tuple2 {
    A::finish_tuple2((|| {
        vq_with_options_core(&obs.core_value()?, &code_book.core_value()?, check_finite)
    })())
}

fn vq_with_options_core(
    obs: &CoreIrValue,
    code_book: &CoreIrValue,
    _check_finite: bool,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let obs_host = host(obs)?;
    let cb_host = host(code_book)?;
    if obs_host.shape().len() != cb_host.shape().len() {
        return Err(value_error(
            "Observation and code_book should have the same rank",
        ));
    }
    let (m, n, k) = match obs_host.shape().len() {
        1 => (obs_host.shape()[0], 1usize, cb_host.shape()[0]),
        2 => {
            if obs_host.shape()[1] != cb_host.shape()[1] {
                return Err(value_error(format!(
                    "Observation feature size {} does not match code_book feature size {}",
                    obs_host.shape()[1],
                    cb_host.shape()[1]
                )));
            }
            (obs_host.shape()[0], obs_host.shape()[1], cb_host.shape()[0])
        }
        _ => return Err(value_error("ndim different than 1 or 2 are not supported")),
    };
    if k == 0 {
        return Err(value_error("code_book must not be empty"));
    }

    let obs_vals = to_f64_vec(obs_host);
    let cb_vals = to_f64_vec(cb_host);
    let mut codes = Vec::with_capacity(m);
    let mut dists = Vec::with_capacity(m);

    for i in 0..m {
        let mut best_code = 0i32;
        let mut best_dist = f64::INFINITY;
        for c in 0..k {
            let mut sum_sq = 0.0;
            for j in 0..n {
                let diff = obs_vals[i * n + j] - cb_vals[c * n + j];
                sum_sq += diff * diff;
            }
            let dist = sum_sq.sqrt();
            if dist < best_dist {
                best_dist = dist;
                best_code = c as i32;
            }
        }
        codes.push(best_code);
        dists.push(Num::F(best_dist));
    }

    let promoted =
        numpy_promote(obs_host.dtype(), cb_host.dtype()).map_err(|e| value_error(e.to_string()))?;
    let dist_dtype = if matches!(promoted, DType::Float64) {
        DType::Float64
    } else {
        DType::Float32
    };
    let codes_arr = Arc::new(
        HostArray::from_storage(vec![m], HostStorage::I32(codes))
            .expect("vq codes shape matches buffer"),
    ) as CoreIrValue;
    let dists_arr = Arc::new(
        HostArray::from_storage(vec![m], nums_to_storage(&dists, dist_dtype))
            .expect("vq dists shape matches buffer"),
    ) as CoreIrValue;
    Ok((codes_arr, dists_arr))
}

/// Normalizes each feature column of row-major `[n_obs, n_features]` by its std dev.
pub fn whiten(obs: &[f64], n_obs: usize, n_features: usize) -> Result<Vec<f64>, CoreIrError> {
    if n_obs == 0 || n_features == 0 || obs.len() != n_obs * n_features {
        return Err(value_error("invalid observation dimensions for whiten"));
    }
    let mut out = vec![0.0; obs.len()];
    for f in 0..n_features {
        let mean = (0..n_obs).map(|i| obs[i * n_features + f]).sum::<f64>() / n_obs as f64;
        let var = (0..n_obs)
            .map(|i| (obs[i * n_features + f] - mean).powi(2))
            .sum::<f64>()
            / n_obs as f64;
        let std = var.sqrt();
        for i in 0..n_obs {
            let v = obs[i * n_features + f];
            out[i * n_features + f] = if std == 0.0 { v } else { v / std };
        }
    }
    Ok(out)
}

/// Deterministic Lloyd's k-means clustering returning `(centroids, mean_distortion)`.
pub fn kmeans_lloyd(
    obs: &[f64],
    n_obs: usize,
    n_features: usize,
    init_centroids: &[f64],
    k: usize,
    max_iter: usize,
) -> Result<(Vec<f64>, f64), CoreIrError> {
    if n_obs == 0 || k == 0 || n_features == 0 {
        return Err(value_error("n_obs, k, and n_features must be non-zero"));
    }
    if obs.len() != n_obs * n_features || init_centroids.len() != k * n_features {
        return Err(value_error("buffer length does not match shape"));
    }
    let mut centroids = init_centroids.to_vec();
    let mut distortion = 0.0;
    for _ in 0..max_iter {
        let mut sums = vec![0.0; k * n_features];
        let mut counts = vec![0_usize; k];
        distortion = 0.0;
        for i in 0..n_obs {
            let mut best_c = 0;
            let mut best_d2 = f64::INFINITY;
            for c in 0..k {
                let mut d2 = 0.0;
                for f in 0..n_features {
                    let diff = obs[i * n_features + f] - centroids[c * n_features + f];
                    d2 += diff * diff;
                }
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_c = c;
                }
            }
            distortion += best_d2.sqrt();
            counts[best_c] += 1;
            for f in 0..n_features {
                sums[best_c * n_features + f] += obs[i * n_features + f];
            }
        }
        let mut changed = false;
        for c in 0..k {
            if counts[c] > 0 {
                for f in 0..n_features {
                    let next = sums[c * n_features + f] / counts[c] as f64;
                    if (next - centroids[c * n_features + f]).abs() > 1e-12 {
                        changed = true;
                    }
                    centroids[c * n_features + f] = next;
                }
            }
        }
        if !changed {
            break;
        }
    }
    Ok((centroids, distortion / n_obs as f64))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numpy as jnp;

    #[test]
    fn vq_array_api_and_core_compat() {
        let obs = jnp::array([[1.1f32, 2.1, 3.1], [5.9, 4.8, 6.2]]);
        let cb = jnp::array([
            [1.0f32, 2.0, 3.0],
            [2.0, 3.0, 4.0],
            [3.0, 4.0, 5.0],
            [4.0, 5.0, 6.0],
        ]);
        let (codes, dists): (crate::Array, crate::Array) = vq(&obs, &cb);
        assert_eq!(codes.shape(), vec![2]);
        assert_eq!(dists.shape(), vec![2]);
        let (codes2, dists2): (crate::Array, crate::Array) = vq_with_options(&obs, &cb, false);
        assert_eq!(codes2.shape(), vec![2]);
        assert_eq!(dists2.shape(), vec![2]);

        // Higher-ranked fn-pointer backwards compatibility for &CoreIrValue.
        let _f1: for<'a, 'b> fn(
            &'a CoreIrValue,
            &'b CoreIrValue,
        ) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> = vq;
        let _f2: for<'a, 'b> fn(
            &'a CoreIrValue,
            &'b CoreIrValue,
            bool,
        ) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> = vq_with_options;
    }
}
