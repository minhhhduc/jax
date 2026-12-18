//! Port of `jax/_src/scipy/cluster/vq.py`.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{
    HostArray, HostStorage, Num, num_to_f64, nums_to_storage, numpy_promote, storage_to_nums,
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

/// `jax.scipy.cluster.vq.vq`: assign each observation to its nearest code book
/// entry by Euclidean distance. Returns `(codes, distances)`.
pub fn vq(
    obs: &CoreIrValue,
    code_book: &CoreIrValue,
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

    let promoted = numpy_promote(obs_host.dtype(), cb_host.dtype())
        .map_err(|e| value_error(e.to_string()))?;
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
