//! Numerically stable activation helpers from `jax/_src/nn/functions.py`.

use crate::_src::core::{CoreIrValue, SourceError};
use crate::numpy::lax_numpy as jnp;

fn scalar(value: f32) -> Result<CoreIrValue, SourceError> {
    let array =
        crate::_src::host_array::HostArray::scalar(crate::_src::host_array::HostScalar::F32(value))
            .map_err(|error| {
                SourceError::new(
                    crate::_src::core::SourceErrorClass::ValueError,
                    error.to_string(),
                )
            })?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}

/// Source `log1mexp`: stable `log(1 - exp(-x))`, undefined for `x < 0`.
pub fn log1mexp(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let threshold = scalar(std::f32::consts::LN_2)?;
    let below = jnp::less(x, &threshold).map_err(source_error)?;
    let neg_x = jnp::negative(x).map_err(source_error)?;
    let expm1 = jnp::expm1(&neg_x).map_err(source_error)?;
    let branch_low =
        jnp::log(&jnp::negative(&expm1).map_err(source_error)?).map_err(source_error)?;
    let exp = jnp::exp(&neg_x).map_err(source_error)?;
    let branch_high =
        jnp::log1p(&jnp::negative(&exp).map_err(source_error)?).map_err(source_error)?;
    jnp::where_(&below, &branch_low, &branch_high).map_err(source_error)
}

fn map_f64(x: &CoreIrValue, f: impl Fn(f64) -> f64) -> Result<CoreIrValue, SourceError> {
    let host = (&**x as &dyn std::any::Any)
        .downcast_ref::<crate::_src::host_array::HostArray>()
        .ok_or_else(|| {
            SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
                "expected a host array",
            )
        })?;
    let dtype = match host.dtype() {
        crate::_src::dtypes::DType::Float64 => crate::_src::dtypes::DType::Float64,
        _ => crate::_src::dtypes::DType::Float32,
    };
    let nums: Vec<crate::_src::host_array::Num> =
        crate::_src::host_array::storage_to_nums(host.storage())
            .into_iter()
            .map(|n| crate::_src::host_array::Num::F(f(crate::_src::host_array::num_to_f64(n))))
            .collect();
    let out = crate::_src::host_array::HostArray::from_storage(
        host.shape().to_vec(),
        crate::_src::host_array::nums_to_storage(&nums, dtype),
    )
    .map_err(|e| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            e.to_string(),
        )
    })?;
    Ok(std::sync::Arc::new(out) as CoreIrValue)
}

/// Rectified linear unit: `max(x, 0)`.
pub fn relu(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    map_f64(x, |v| v.max(0.0))
}

/// Leaky ReLU: `x` if `x >= 0`, else `negative_slope * x`.
pub fn leaky_relu(x: &CoreIrValue, negative_slope: f64) -> Result<CoreIrValue, SourceError> {
    map_f64(x, |v| if v >= 0.0 { v } else { negative_slope * v })
}

/// Exponential linear unit: `x` if `x > 0`, else `alpha * (exp(x) - 1)`.
pub fn elu(x: &CoreIrValue, alpha: f64) -> Result<CoreIrValue, SourceError> {
    map_f64(x, |v| if v > 0.0 { v } else { alpha * v.exp_m1() })
}

/// Logistic sigmoid: `1 / (1 + exp(-x))`.
pub fn sigmoid(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    map_f64(x, |v| {
        if v >= 0.0 {
            1.0 / (1.0 + (-v).exp())
        } else {
            let e = v.exp();
            e / (1.0 + e)
        }
    })
}

/// Stable `log(sigmoid(x))`.
pub fn log_sigmoid(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    map_f64(x, |v| {
        if v >= 0.0 {
            -(-v).exp().ln_1p()
        } else {
            v - v.exp().ln_1p()
        }
    })
}

/// Stable `log(1 + exp(x))`.
pub fn softplus(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    map_f64(x, |v| {
        if v > 0.0 {
            v + (-v).exp().ln_1p()
        } else {
            v.exp().ln_1p()
        }
    })
}

/// SiLU / Swish activation: `x * sigmoid(x)`.
pub fn silu(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    map_f64(x, |v| {
        let s = if v >= 0.0 {
            1.0 / (1.0 + (-v).exp())
        } else {
            let e = v.exp();
            e / (1.0 + e)
        };
        v * s
    })
}

/// Alias for [`silu`].
pub fn swish(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    silu(x)
}

/// Gaussian Error Linear Unit (exact via `erf` when `approximate == false`,
/// tanh approximation otherwise).
pub fn gelu(x: &CoreIrValue, approximate: bool) -> Result<CoreIrValue, SourceError> {
    if approximate {
        let k = (2.0 / std::f64::consts::PI).sqrt();
        map_f64(x, |v| 0.5 * v * (1.0 + (k * (v + 0.044_715 * v * v * v)).tanh()))
    } else {
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        map_f64(x, |v| 0.5 * v * (1.0 + so_special::erf(v * inv_sqrt2)))
    }
}

/// Stable `log_softmax` along the last axis.
pub fn log_softmax(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let host = (&**x as &dyn std::any::Any)
        .downcast_ref::<crate::_src::host_array::HostArray>()
        .ok_or_else(|| {
            SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
                "expected a host array",
            )
        })?;
    let shape = host.shape().to_vec();
    if shape.is_empty() {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            "log_softmax requires rank >= 1",
        ));
    }
    let last = *shape.last().unwrap();
    let vals: Vec<f64> = crate::_src::host_array::storage_to_nums(host.storage())
        .into_iter()
        .map(crate::_src::host_array::num_to_f64)
        .collect();
    let mut out = vec![0.0; vals.len()];
    if last > 0 {
        for (in_row, out_row) in vals.chunks_exact(last).zip(out.chunks_exact_mut(last)) {
            let max_v = in_row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let log_sum = in_row.iter().map(|v| (v - max_v).exp()).sum::<f64>().ln() + max_v;
            for (o, &v) in out_row.iter_mut().zip(in_row.iter()) {
                *o = v - log_sum;
            }
        }
    }
    let dtype = match host.dtype() {
        crate::_src::dtypes::DType::Float64 => crate::_src::dtypes::DType::Float64,
        _ => crate::_src::dtypes::DType::Float32,
    };
    let nums: Vec<crate::_src::host_array::Num> =
        out.into_iter().map(crate::_src::host_array::Num::F).collect();
    let arr = crate::_src::host_array::HostArray::from_storage(
        shape,
        crate::_src::host_array::nums_to_storage(&nums, dtype),
    )
    .map_err(|e| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            e.to_string(),
        )
    })?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// Stable `softmax` along the last axis.
pub fn softmax(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let lsm = log_softmax(x)?;
    map_f64(&lsm, f64::exp)
}

/// Continuously differentiable ELU: `max(x, 0) + min(0, alpha * (exp(x / alpha) - 1))`.
pub fn celu(x: &CoreIrValue, alpha: f64) -> Result<CoreIrValue, SourceError> {
    map_f64(x, |v| {
        v.max(0.0) + (alpha * (v / alpha).exp_m1()).min(0.0)
    })
}

/// Scaled exponential linear unit (`jax.nn.selu`).
pub fn selu(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    const ALPHA: f64 = 1.673_263_242_354_377_2;
    const SCALE: f64 = 1.050_700_987_355_480_5;
    map_f64(x, |v| {
        SCALE * if v > 0.0 { v } else { ALPHA * v.exp_m1() }
    })
}

/// Mish activation: `x * tanh(softplus(x))`.
pub fn mish(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    map_f64(x, |v| {
        let sp = if v > 0.0 {
            v + (-v).exp().ln_1p()
        } else {
            v.exp().ln_1p()
        };
        v * sp.tanh()
    })
}

/// Stable `logsumexp` along the last axis.
pub fn logsumexp(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let host = (&**x as &dyn std::any::Any)
        .downcast_ref::<crate::_src::host_array::HostArray>()
        .ok_or_else(|| {
            SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
                "expected a host array",
            )
        })?;
    let mut shape = host.shape().to_vec();
    if shape.is_empty() {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            "logsumexp requires rank >= 1",
        ));
    }
    let last = shape.pop().unwrap();
    let vals: Vec<f64> = crate::_src::host_array::storage_to_nums(host.storage())
        .into_iter()
        .map(crate::_src::host_array::num_to_f64)
        .collect();
    let mut out = Vec::with_capacity(vals.len() / last.max(1));
    if last == 0 {
        let count: usize = shape.iter().product::<usize>().max(1);
        out.resize(count, f64::NEG_INFINITY);
    } else {
        for row in vals.chunks_exact(last) {
            let max_v = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            out.push(row.iter().map(|v| (v - max_v).exp()).sum::<f64>().ln() + max_v);
        }
    }
    let dtype = match host.dtype() {
        crate::_src::dtypes::DType::Float64 => crate::_src::dtypes::DType::Float64,
        _ => crate::_src::dtypes::DType::Float32,
    };
    let nums: Vec<crate::_src::host_array::Num> =
        out.into_iter().map(crate::_src::host_array::Num::F).collect();
    let arr = crate::_src::host_array::HostArray::from_storage(
        shape,
        crate::_src::host_array::nums_to_storage(&nums, dtype),
    )
    .map_err(|e| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            e.to_string(),
        )
    })?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// One-hot encode integer indices `x` into `num_classes` float32 columns.
pub fn one_hot(x: &CoreIrValue, num_classes: usize) -> Result<CoreIrValue, SourceError> {
    let host = (&**x as &dyn std::any::Any)
        .downcast_ref::<crate::_src::host_array::HostArray>()
        .ok_or_else(|| {
            SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
                "expected a host array",
            )
        })?;
    let mut shape = host.shape().to_vec();
    shape.push(num_classes);
    let indices: Vec<i64> = crate::_src::host_array::storage_to_nums(host.storage())
        .into_iter()
        .map(|n| crate::_src::host_array::num_to_f64(n) as i64)
        .collect();
    let mut out = vec![0.0f32; indices.len() * num_classes];
    for (row, &idx) in indices.iter().enumerate() {
        if idx >= 0 && (idx as usize) < num_classes {
            out[row * num_classes + idx as usize] = 1.0;
        }
    }
    let arr = crate::_src::host_array::HostArray::from_storage(
        shape,
        crate::_src::host_array::HostStorage::F32(out),
    )
    .map_err(|e| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            e.to_string(),
        )
    })?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

fn source_error(error: crate::_src::core::CoreIrError) -> SourceError {
    match error {
        crate::_src::core::CoreIrError::Source(error) => error,
        other => SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            other.to_string(),
        ),
    }
}
