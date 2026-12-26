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
    let storage = match host.storage() {
        crate::_src::host_array::HostStorage::F64(values) => {
            crate::_src::host_array::HostStorage::F64(values.iter().map(|&v| f(v)).collect())
        }
        crate::_src::host_array::HostStorage::F32(values) => {
            crate::_src::host_array::HostStorage::F32(
                values.iter().map(|&v| f(f64::from(v)) as f32).collect(),
            )
        }
        other => {
            let out: Vec<f32> = crate::_src::host_array::storage_to_nums(other)
                .into_iter()
                .map(|n| f(crate::_src::host_array::num_to_f64(n)) as f32)
                .collect();
            crate::_src::host_array::HostStorage::F32(out)
        }
    };
    let out = crate::_src::host_array::HostArray::from_storage(host.shape().to_vec(), storage)
        .map_err(|e| {
            SourceError::new(
                crate::_src::core::SourceErrorClass::ValueError,
                e.to_string(),
            )
        })?;
    Ok(std::sync::Arc::new(out) as CoreIrValue)
}

/// Rectified linear unit: `max(x, 0)` (propagates NaN; traced with custom JVP
/// `select(x > 0, g, 0)` matching `jax/_src/nn/functions.py:103-105`).
pub fn relu(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let mut out = crate::_src::lax::eval::eval_primitive_host(
        crate::_src::lax::lax::relu_p(),
        std::slice::from_ref(x),
        crate::_src::core::JaxprParams::default(),
    )
    .map_err(source_error)?;
    out.pop().ok_or_else(|| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::RuntimeError,
            "relu returned no outputs",
        )
    })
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
    let storage = match host.storage() {
        crate::_src::host_array::HostStorage::F64(vals) => {
            let mut out = vec![0.0_f64; vals.len()];
            if last > 0 {
                for (in_row, out_row) in vals.chunks_exact(last).zip(out.chunks_exact_mut(last)) {
                    let max_v = in_row.iter().copied().fold(f64::NEG_INFINITY, |a, b| {
                        if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
                    });
                    let log_sum_exp = in_row.iter().map(|v| (v - max_v).exp()).sum::<f64>().ln();
                    for (o, &v) in out_row.iter_mut().zip(in_row.iter()) {
                        *o = (v - max_v) - log_sum_exp;
                    }
                }
            }
            crate::_src::host_array::HostStorage::F64(out)
        }
        crate::_src::host_array::HostStorage::F32(vals) => {
            let mut out = vec![0.0_f32; vals.len()];
            if last > 0 {
                for (in_row, out_row) in vals.chunks_exact(last).zip(out.chunks_exact_mut(last)) {
                    let max_v = in_row.iter().copied().fold(f32::NEG_INFINITY, |a, b| {
                        if a.is_nan() || b.is_nan() { f32::NAN } else { a.max(b) }
                    });
                    let log_sum_exp = in_row
                        .iter()
                        .map(|&v| f64::from(v - max_v).exp())
                        .sum::<f64>()
                        .ln();
                    for (o, &v) in out_row.iter_mut().zip(in_row.iter()) {
                        *o = (f64::from(v - max_v) - log_sum_exp) as f32;
                    }
                }
            }
            crate::_src::host_array::HostStorage::F32(out)
        }
        other => {
            let vals: Vec<f64> = crate::_src::host_array::storage_to_nums(other)
                .into_iter()
                .map(crate::_src::host_array::num_to_f64)
                .collect();
            let mut out = vec![0.0_f32; vals.len()];
            if last > 0 {
                for (in_row, out_row) in vals.chunks_exact(last).zip(out.chunks_exact_mut(last)) {
                    let max_v = in_row.iter().copied().fold(f64::NEG_INFINITY, |a, b| {
                        if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
                    });
                    let log_sum_exp = in_row.iter().map(|v| (v - max_v).exp()).sum::<f64>().ln();
                    for (o, &v) in out_row.iter_mut().zip(in_row.iter()) {
                        *o = ((v - max_v) - log_sum_exp) as f32;
                    }
                }
            }
            crate::_src::host_array::HostStorage::F32(out)
        }
    };
    let arr = crate::_src::host_array::HostArray::from_storage(shape, storage).map_err(|e| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            e.to_string(),
        )
    })?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// Stable `softmax` along the last axis.
pub fn softmax(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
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
            "softmax requires rank >= 1",
        ));
    }
    let last = *shape.last().unwrap();
    let storage = match host.storage() {
        crate::_src::host_array::HostStorage::F64(vals) => {
            let mut out = vec![0.0_f64; vals.len()];
            if last > 0 {
                for (in_row, out_row) in vals.chunks_exact(last).zip(out.chunks_exact_mut(last)) {
                    let max_v = in_row.iter().copied().fold(f64::NEG_INFINITY, |a, b| {
                        if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
                    });
                    let mut sum = 0.0_f64;
                    for (o, &v) in out_row.iter_mut().zip(in_row.iter()) {
                        let e = (v - max_v).exp();
                        *o = e;
                        sum += e;
                    }
                    let inv = 1.0 / sum;
                    for o in out_row.iter_mut() {
                        *o *= inv;
                    }
                }
            }
            crate::_src::host_array::HostStorage::F64(out)
        }
        crate::_src::host_array::HostStorage::F32(vals) => {
            let mut out = vec![0.0_f32; vals.len()];
            if last > 0 {
                for (in_row, out_row) in vals.chunks_exact(last).zip(out.chunks_exact_mut(last)) {
                    let max_v = in_row.iter().copied().fold(f32::NEG_INFINITY, |a, b| {
                        if a.is_nan() || b.is_nan() { f32::NAN } else { a.max(b) }
                    });
                    let mut sum = 0.0_f64;
                    for (o, &v) in out_row.iter_mut().zip(in_row.iter()) {
                        let e = f64::from(v - max_v).exp();
                        *o = e as f32;
                        sum += e;
                    }
                    let inv = (1.0 / sum) as f32;
                    for o in out_row.iter_mut() {
                        *o *= inv;
                    }
                }
            }
            crate::_src::host_array::HostStorage::F32(out)
        }
        _ => {
            let lsm = log_softmax(x)?;
            return map_f64(&lsm, f64::exp);
        }
    };
    let arr = crate::_src::host_array::HostArray::from_storage(shape, storage).map_err(|e| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            e.to_string(),
        )
    })?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// Continuously differentiable ELU: `max(x, 0) + min(0, alpha * (exp(x / alpha) - 1))`.
pub fn celu(x: &CoreIrValue, alpha: f64) -> Result<CoreIrValue, SourceError> {
    map_f64(x, |v| {
        if v.is_nan() {
            v
        } else {
            v.max(0.0) + (alpha * (v / alpha).exp_m1()).min(0.0)
        }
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

/// Stable `logsumexp` over all axes (upstream default `axis=None`).
pub fn logsumexp(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let host = (&**x as &dyn std::any::Any)
        .downcast_ref::<crate::_src::host_array::HostArray>()
        .ok_or_else(|| {
            SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
                "expected a host array",
            )
        })?;
    let vals: Vec<f64> = crate::_src::host_array::storage_to_nums(host.storage())
        .into_iter()
        .map(crate::_src::host_array::num_to_f64)
        .collect();
    let result = if vals.is_empty() {
        f64::NEG_INFINITY
    } else {
        let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, |a, b| {
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else {
                a.max(b)
            }
        });
        if max_v == f64::NEG_INFINITY {
            f64::NEG_INFINITY
        } else if max_v == f64::INFINITY {
            f64::INFINITY
        } else {
            vals.iter().map(|v| (v - max_v).exp()).sum::<f64>().ln() + max_v
        }
    };
    let dtype = match host.dtype() {
        crate::_src::dtypes::DType::Float64 => crate::_src::dtypes::DType::Float64,
        _ => crate::_src::dtypes::DType::Float32,
    };
    let arr = crate::_src::host_array::HostArray::from_storage(
        vec![],
        crate::_src::host_array::nums_to_storage(
            &[crate::_src::host_array::Num::F(result)],
            dtype,
        ),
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
    let indices: Vec<Option<usize>> = crate::_src::host_array::storage_to_nums(host.storage())
        .into_iter()
        .map(|n| match n {
            crate::_src::host_array::Num::I(v) if v >= 0 && v < num_classes as i128 => {
                Some(v as usize)
            }
            crate::_src::host_array::Num::U(v) if v < num_classes as u128 => Some(v as usize),
            crate::_src::host_array::Num::F(v)
                if v.is_finite() && v.fract() == 0.0 && v >= 0.0 && v < num_classes as f64 =>
            {
                Some(v as usize)
            }
            crate::_src::host_array::Num::C(r, i)
                if i == 0.0
                    && r.is_finite()
                    && r.fract() == 0.0
                    && r >= 0.0
                    && r < num_classes as f64 =>
            {
                Some(r as usize)
            }
            _ => None,
        })
        .collect();
    let mut out = vec![0.0f32; indices.len() * num_classes];
    for (row, idx) in indices.into_iter().enumerate() {
        if let Some(idx) = idx {
            out[row * num_classes + idx] = 1.0;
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

/// `jax.nn.identity`: returns the input unchanged.
pub fn identity(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    Ok(std::sync::Arc::clone(x))
}

/// `jax.nn.squareplus`: `0.5 * (x + sqrt(x^2 + b))`.
pub fn squareplus(x: &CoreIrValue, b: f64) -> Result<CoreIrValue, SourceError> {
    map_f64(x, |v| {
        if v.is_nan() {
            v
        } else if v.is_infinite() && v.is_sign_negative() {
            0.0
        } else {
            let sqz = v.hypot(b.sqrt());
            if v < 0.0 {
                0.5 * b / (sqz - v)
            } else {
                0.5 * (v + sqz)
            }
        }
    })
}

/// `jax.nn.sparse_plus`: piecewise smooth sparse ReLU approximation.
pub fn sparse_plus(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    map_f64(x, |v| {
        if v <= -1.0 {
            0.0
        } else if v >= 1.0 {
            v
        } else {
            0.25 * (v + 1.0) * (v + 1.0)
        }
    })
}

/// `jax.nn.soft_sign`: `x / (|x| + 1)` (returns `±1` for `±inf`).
pub fn soft_sign(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    map_f64(x, |v| {
        if v.is_infinite() {
            v.signum()
        } else {
            v / (v.abs() + 1.0)
        }
    })
}

/// `jax.nn.sparse_sigmoid`: piecewise linear sigmoid clamped to `[0, 1]`.
pub fn sparse_sigmoid(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    map_f64(x, |v| {
        if v.is_nan() {
            v
        } else {
            (0.5 * (v + 1.0)).clamp(0.0, 1.0)
        }
    })
}

/// `jax.nn.hard_tanh`: clamp to `[-1, 1]`.
pub fn hard_tanh(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    map_f64(x, |v| if v.is_nan() { v } else { v.clamp(-1.0, 1.0) })
}

/// `jax.nn.relu6`: clamp to `[0, 6]`.
pub fn relu6(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    map_f64(x, |v| if v.is_nan() { v } else { v.clamp(0.0, 6.0) })
}

/// `jax.nn.hard_sigmoid`: `relu6(x + 3) / 6`.
pub fn hard_sigmoid(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    map_f64(x, |v| {
        if v.is_nan() {
            v
        } else {
            (v + 3.0).clamp(0.0, 6.0) / 6.0
        }
    })
}

/// `jax.nn.hard_silu`: `x * hard_sigmoid(x)`.
pub fn hard_silu(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    map_f64(x, |v| {
        if v.is_nan() {
            v
        } else {
            v * (v + 3.0).clamp(0.0, 6.0) / 6.0
        }
    })
}

/// `jax.nn.glu`: Gated Linear Unit splitting along the last axis.
pub fn glu(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let host = (&**x as &dyn std::any::Any)
        .downcast_ref::<crate::_src::host_array::HostArray>()
        .ok_or_else(|| {
            SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
                "expected a host array",
            )
        })?;
    let mut shape = host.shape().to_vec();
    let last = shape.pop().ok_or_else(|| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::IndexError,
            "tuple index out of range",
        )
    })?;
    if !last.is_multiple_of(2) {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::AssertionError,
            "axis size must be divisible by 2",
        ));
    }
    let half = last / 2;
    shape.push(half);
    let vals: Vec<f64> = crate::_src::host_array::storage_to_nums(host.storage())
        .into_iter()
        .map(crate::_src::host_array::num_to_f64)
        .collect();
    let mut out = Vec::with_capacity(vals.len() / 2);
    if last > 0 {
        for row in vals.chunks_exact(last) {
            for i in 0..half {
                let a = row[i];
                let b = row[half + i];
                out.push(a / (1.0 + (-b).exp()));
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

/// `jax.nn.logmeanexp`: `logsumexp(x) - log(size)` over all axes (upstream default `axis=None`).
pub fn logmeanexp(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let host = (&**x as &dyn std::any::Any)
        .downcast_ref::<crate::_src::host_array::HostArray>()
        .ok_or_else(|| {
            SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
                "expected a host array",
            )
        })?;
    let n: usize = host.shape().iter().product();
    let lse = logsumexp(x)?;
    let log_n = (n as f64).ln();
    map_f64(&lse, |v| v - log_n)
}

/// `jax.nn.standardize`: zero-mean, unit-variance normalization along the last axis.
pub fn standardize(x: &CoreIrValue, epsilon: f64) -> Result<CoreIrValue, SourceError> {
    let host = (&**x as &dyn std::any::Any)
        .downcast_ref::<crate::_src::host_array::HostArray>()
        .ok_or_else(|| {
            SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
                "expected a host array",
            )
        })?;
    let shape = host.shape().to_vec();
    let last = *shape.last().ok_or_else(|| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            "standardize requires rank >= 1",
        )
    })?;
    let vals: Vec<f64> = crate::_src::host_array::storage_to_nums(host.storage())
        .into_iter()
        .map(crate::_src::host_array::num_to_f64)
        .collect();
    let mut out = Vec::with_capacity(vals.len());
    if last > 0 {
        for row in vals.chunks_exact(last) {
            let mean = row.iter().sum::<f64>() / last as f64;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / last as f64;
            let denom = (var + epsilon).sqrt();
            for &v in row {
                out.push((v - mean) / denom);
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

/// Upstream `_get_causal_mask`: boolean lower-triangular mask of shape `[t, s]`.
pub fn get_causal_mask(t: usize, s: usize) -> Vec<bool> {
    let mut mask = Vec::with_capacity(t * s);
    for i in 0..t {
        for j in 0..s {
            mask.push(i >= j);
        }
    }
    mask
}

/// `jax.nn.dot_product_attention`: scaled dot-product attention for 2-D `[T, D]` / `[S, D]` host arrays.
pub fn dot_product_attention(
    query: &CoreIrValue,
    key: &CoreIrValue,
    value: &CoreIrValue,
    is_causal: bool,
    scale: Option<f64>,
) -> Result<CoreIrValue, SourceError> {
    use crate::_src::host_array::{HostArray, HostStorage, num_to_f64, storage_to_nums};
    fn as_host(v: &CoreIrValue) -> Result<&crate::_src::host_array::HostArray, SourceError> {
        (&**v as &dyn std::any::Any)
            .downcast_ref::<crate::_src::host_array::HostArray>()
            .ok_or_else(|| {
                SourceError::new(
                    crate::_src::core::SourceErrorClass::TypeError,
                    "expected a host array",
                )
            })
    }
    let q = as_host(query)?;
    let k = as_host(key)?;
    let v = as_host(value)?;
    let (t, d) = match q.shape() {
        [t, d] => (*t, *d),
        other => {
            return Err(SourceError::new(
                crate::_src::core::SourceErrorClass::ValueError,
                format!("dot_product_attention expects 2-D query, got {other:?}"),
            ));
        }
    };
    let (s, dk) = match k.shape() {
        [s, dk] => (*s, *dk),
        other => {
            return Err(SourceError::new(
                crate::_src::core::SourceErrorClass::ValueError,
                format!("dot_product_attention expects 2-D key, got {other:?}"),
            ));
        }
    };
    let (sv, dv) = match v.shape() {
        [sv, dv] => (*sv, *dv),
        other => {
            return Err(SourceError::new(
                crate::_src::core::SourceErrorClass::ValueError,
                format!("dot_product_attention expects 2-D value, got {other:?}"),
            ));
        }
    };
    if d != dk || s != sv {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            "dot_product_attention shape mismatch between query/key/value",
        ));
    }
    let qv: Vec<f64> = storage_to_nums(q.storage()).into_iter().map(num_to_f64).collect();
    let kv: Vec<f64> = storage_to_nums(k.storage()).into_iter().map(num_to_f64).collect();
    let vv: Vec<f64> = storage_to_nums(v.storage()).into_iter().map(num_to_f64).collect();
    let sc = scale.unwrap_or_else(|| 1.0 / (d.max(1) as f64).sqrt());

    // Delegate Q @ K^T and P @ V matrix multiplications to `faer`.
    let q_mat = faer::Mat::<f64>::from_fn(t, d, |i, m| qv[i * d + m]);
    let kt_mat = faer::Mat::<f64>::from_fn(d, s, |m, j| kv[j * d + m]);
    let v_mat = faer::Mat::<f64>::from_fn(s, dv, |j, m| vv[j * dv + m]);
    let scores = (&q_mat * &kt_mat) * faer::Scale(sc);
    let mut probs_norm = faer::Mat::<f64>::zeros(t, s);
    for i in 0..t {
        let mut max_l = f64::NEG_INFINITY;
        for j in 0..s {
            if !(is_causal && j > i) {
                let val = scores[(i, j)];
                if val > max_l {
                    max_l = val;
                }
            }
        }
        let mut denom = 0.0;
        for j in 0..s {
            if !(is_causal && j > i) {
                let w = (scores[(i, j)] - max_l).exp();
                probs_norm[(i, j)] = w;
                denom += w;
            }
        }
        if denom > 0.0 {
            for j in 0..s {
                probs_norm[(i, j)] /= denom;
            }
        }
    }
    let out_mat = &probs_norm * &v_mat;
    let mut out = Vec::with_capacity(t * dv);
    for i in 0..t {
        for m in 0..dv {
            out.push(out_mat[(i, m)] as f32);
        }
    }
    let arr = HostArray::from_storage(vec![t, dv], HostStorage::F32(out)).map_err(|e| {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::_src::host_array::{HostArray, HostStorage};
    use std::sync::Arc;

    #[test]
    fn nan_propagation_and_inf_stability() {
        let x = Arc::new(HostArray::from_vec_f32(vec![f32::NAN])) as CoreIrValue;
        for f in [relu, sparse_sigmoid, hard_tanh, relu6, hard_sigmoid, hard_silu] {
            let out = f(&x).unwrap();
            let HostStorage::F32(v) = out.downcast_ref::<HostArray>().unwrap().storage() else { panic!() };
            assert!(v[0].is_nan());
        }
        let c_out = celu(&x, 1.0).unwrap();
        let HostStorage::F32(cv) = c_out.downcast_ref::<HostArray>().unwrap().storage() else { panic!() };
        assert!(cv[0].is_nan());

        let infs = Arc::new(HostArray::from_vec_f32(vec![f32::NEG_INFINITY, f32::INFINITY])) as CoreIrValue;
        let ss_out = soft_sign(&infs).unwrap();
        let HostStorage::F32(ss) = ss_out.downcast_ref::<HostArray>().unwrap().storage() else { panic!() };
        assert_eq!(ss, &[-1.0, 1.0]);
        let sp_out = squareplus(&infs, 4.0).unwrap();
        let HostStorage::F32(sp) = sp_out.downcast_ref::<HostArray>().unwrap().storage() else { panic!() };
        assert_eq!(sp[0], 0.0);
        assert!(sp[1].is_infinite() && sp[1].is_sign_positive());

        let neginf = Arc::new(HostArray::from_vec_f32(vec![f32::NEG_INFINITY, f32::NEG_INFINITY])) as CoreIrValue;
        let lse_out = logsumexp(&neginf).unwrap();
        let HostStorage::F32(lse) = lse_out.downcast_ref::<HostArray>().unwrap().storage() else { panic!() };
        assert_eq!(lse, &[f32::NEG_INFINITY]);
        // JAX 0.12.1 log_softmax([-inf, -inf]) produces [NaN, NaN] from (-inf) - (-inf).
        let lsm_out = log_softmax(&neginf).unwrap();
        let HostStorage::F32(lsm) = lsm_out.downcast_ref::<HostArray>().unwrap().storage() else { panic!() };
        assert!(lsm.iter().all(|v| v.is_nan()));
    }
}
