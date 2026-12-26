//! Numerically stable activation helpers from `jax/_src/nn/functions.py`.

use std::sync::Arc;

use num_complex::{Complex32, Complex64};

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::{self, DType, DTypeKind};
use crate::_src::host_array::{HostArray, HostStorage};
use crate::_src::lax::lax;
use crate::_src::numpy::lax_numpy::{host_shape, value_dtype};
use crate::_src::numpy::util::broadcast_shapes;
use crate::numpy::lax_numpy as jnp;

fn scalar_of(dtype: DType, value: f64) -> Result<CoreIrValue, SourceError> {
    let storage = match dtype {
        DType::Float64 => HostStorage::F64(vec![value]),
        DType::Float32 => HostStorage::F32(vec![value as f32]),
        DType::Complex128 => HostStorage::C128(vec![Complex64::new(value, 0.0)]),
        DType::Complex64 => HostStorage::C64(vec![Complex32::new(value as f32, 0.0)]),
        DType::Int64 => HostStorage::I64(vec![value as i64]),
        DType::Int32 => HostStorage::I32(vec![value as i32]),
        DType::Int16 => HostStorage::I16(vec![value as i16]),
        DType::Int8 => HostStorage::I8(vec![value as i8]),
        DType::Uint64 => HostStorage::U64(vec![value as u64]),
        DType::Uint32 => HostStorage::U32(vec![value as u32]),
        DType::Uint16 => HostStorage::U16(vec![value as u16]),
        DType::Uint8 => HostStorage::U8(vec![value as u8]),
        DType::Bool => HostStorage::Bool(vec![value != 0.0]),
        _ => HostStorage::F32(vec![value as f32]),
    };
    let array = HostArray::from_storage(vec![], storage)
        .map_err(|error| SourceError::new(SourceErrorClass::ValueError, error.to_string()))?;
    Ok(Arc::new(array) as CoreIrValue)
}

fn promote_to_inexact(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let dt = value_dtype(x).map_err(source_error)?;
    let target = dtypes::to_inexact_dtype(dt);
    if dt == target {
        Ok(Arc::clone(x))
    } else {
        jnp::astype(x, target).map_err(source_error)
    }
}

fn is_complex_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::Complex64 | DType::Complex128)
}

/// Elementwise division via `lax::div` preserving exact inexact dtype (`f64`/`c128`
/// without `x64=False` downcasting) and broadcasting operands cleanly for both host
/// arrays and traced values.
fn div_exact(lhs: &CoreIrValue, rhs: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let ls = host_shape(lhs).map_err(source_error)?;
    let rs = host_shape(rhs).map_err(source_error)?;
    if ls == rs {
        return lax::div(lhs, rhs).map_err(source_error);
    }
    let target = broadcast_shapes(&[ls.as_slice(), rs.as_slice()]).map_err(source_error)?;
    let lhs_b = if ls == target {
        Arc::clone(lhs)
    } else {
        jnp::broadcast_to(lhs, &target).map_err(source_error)?
    };
    let rhs_b = if rs == target {
        Arc::clone(rhs)
    } else {
        jnp::broadcast_to(rhs, &target).map_err(source_error)?
    };
    lax::div(&lhs_b, &rhs_b).map_err(source_error)
}

/// `where_(cond, x, y)` broadcasting all three operands to their common shape so
/// `lax::select_p` works identically on concrete arrays and `DynamicJaxprTracer`s.
fn where_aligned(
    cond: &CoreIrValue,
    x: &CoreIrValue,
    y: &CoreIrValue,
) -> Result<CoreIrValue, SourceError> {
    let cs = host_shape(cond).map_err(source_error)?;
    let xs = host_shape(x).map_err(source_error)?;
    let ys = host_shape(y).map_err(source_error)?;
    let target =
        broadcast_shapes(&[cs.as_slice(), xs.as_slice(), ys.as_slice()]).map_err(source_error)?;
    let c = if cs == target {
        Arc::clone(cond)
    } else {
        jnp::broadcast_to(cond, &target).map_err(source_error)?
    };
    let a = if xs == target {
        Arc::clone(x)
    } else {
        jnp::broadcast_to(x, &target).map_err(source_error)?
    };
    let b = if ys == target {
        Arc::clone(y)
    } else {
        jnp::broadcast_to(y, &target).map_err(source_error)?
    };
    jnp::where_(&c, &a, &b).map_err(source_error)
}

fn clamp_exact(lo: f64, x: &CoreIrValue, hi: f64) -> Result<CoreIrValue, SourceError> {
    let dt = value_dtype(x).map_err(source_error)?;
    let shape = host_shape(x).map_err(source_error)?;
    let lo_v = jnp::broadcast_to(&scalar_of(dt, lo)?, &shape).map_err(source_error)?;
    let hi_v = jnp::broadcast_to(&scalar_of(dt, hi)?, &shape).map_err(source_error)?;
    lax::clamp(&lo_v, x, &hi_v).map_err(source_error)
}

/// Source `log1mexp`: stable `log(1 - exp(-x))`, undefined for `x < 0`.
pub fn log1mexp(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let x = promote_to_inexact(x)?;
    let dt = value_dtype(&x).map_err(source_error)?;
    let threshold = scalar_of(dt, std::f64::consts::LN_2)?;
    let below = jnp::less(&x, &threshold).map_err(source_error)?;
    let neg_x = jnp::negative(&x).map_err(source_error)?;
    let expm1 = lax::expm1(&neg_x).map_err(source_error)?;
    let branch_low =
        lax::log(&jnp::negative(&expm1).map_err(source_error)?).map_err(source_error)?;
    let exp = lax::exp(&neg_x).map_err(source_error)?;
    let branch_high =
        lax::log1p(&jnp::negative(&exp).map_err(source_error)?).map_err(source_error)?;
    where_aligned(&below, &branch_low, &branch_high)
}

fn map_f64_inexact(x: &CoreIrValue, f: impl Fn(f64) -> f64) -> Result<CoreIrValue, SourceError> {
    let host = (&**x as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| SourceError::new(SourceErrorClass::TypeError, "expected a host array"))?;
    let target = dtypes::to_inexact_dtype(host.dtype());
    let storage = match (host.storage(), target) {
        (HostStorage::F64(values), _) => HostStorage::F64(values.iter().map(|&v| f(v)).collect()),
        (HostStorage::F32(values), _) => {
            HostStorage::F32(values.iter().map(|&v| f(f64::from(v)) as f32).collect())
        }
        (other, DType::Float64) => {
            let out: Vec<f64> = crate::_src::host_array::storage_to_nums(other)
                .into_iter()
                .map(|n| f(crate::_src::host_array::num_to_f64(n)))
                .collect();
            HostStorage::F64(out)
        }
        (other, _) => {
            let out: Vec<f32> = crate::_src::host_array::storage_to_nums(other)
                .into_iter()
                .map(|n| f(crate::_src::host_array::num_to_f64(n)) as f32)
                .collect();
            HostStorage::F32(out)
        }
    };
    let out = HostArray::from_storage(host.shape().to_vec(), storage)
        .map_err(|e| SourceError::new(SourceErrorClass::ValueError, e.to_string()))?;
    Ok(Arc::new(out) as CoreIrValue)
}

/// Rectified linear unit: `max(x, 0)` (propagates NaN; traced with custom JVP
/// `select(x > 0, g, 0)` matching `jax/_src/nn/functions.py:103-105`).
pub fn relu(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let mut out = crate::_src::lax::eval::eval_primitive_host(
        lax::relu_p(),
        std::slice::from_ref(x),
        crate::_src::core::JaxprParams::default(),
    )
    .map_err(source_error)?;
    out.pop().ok_or_else(|| {
        SourceError::new(
            SourceErrorClass::RuntimeError,
            "relu returned no outputs",
        )
    })
}

/// Leaky ReLU: `x` if `x >= 0`, else `negative_slope * x`.
pub fn leaky_relu(x: &CoreIrValue, negative_slope: f64) -> Result<CoreIrValue, SourceError> {
    let x = promote_to_inexact(x)?;
    let dt = value_dtype(&x).map_err(source_error)?;
    let zero = scalar_of(dt, 0.0)?;
    let slope = scalar_of(dt, negative_slope)?;
    let ge = jnp::greater_equal(&x, &zero).map_err(source_error)?;
    let neg_branch = jnp::multiply(&slope, &x).map_err(source_error)?;
    where_aligned(&ge, &x, &neg_branch)
}

/// Exponential linear unit: `x` if `x > 0`, else `alpha * (exp(x) - 1)`.
pub fn elu(x: &CoreIrValue, alpha: f64) -> Result<CoreIrValue, SourceError> {
    let x = promote_to_inexact(x)?;
    let dt = value_dtype(&x).map_err(source_error)?;
    let zero = scalar_of(dt, 0.0)?;
    let alpha_v = scalar_of(dt, alpha)?;
    let gt = jnp::greater(&x, &zero).map_err(source_error)?;
    let safe_x = where_aligned(&gt, &zero, &x)?;
    let neg_branch =
        jnp::multiply(&alpha_v, &lax::expm1(&safe_x).map_err(source_error)?)
            .map_err(source_error)?;
    where_aligned(&gt, &x, &neg_branch)
}

/// Logistic sigmoid: `1 / (1 + exp(-x))`.
pub fn sigmoid(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let x = promote_to_inexact(x)?;
    let dt = value_dtype(&x).map_err(source_error)?;
    let one = scalar_of(dt, 1.0)?;
    if is_complex_dtype(dt) {
        let neg_x = jnp::negative(&x).map_err(source_error)?;
        let denom = jnp::add(&one, &lax::exp(&neg_x).map_err(source_error)?)
            .map_err(source_error)?;
        return div_exact(&one, &denom);
    }
    let zero = scalar_of(dt, 0.0)?;
    let ge = jnp::greater_equal(&x, &zero).map_err(source_error)?;
    let neg_abs = jnp::negative(&jnp::abs(&x).map_err(source_error)?).map_err(source_error)?;
    let e = lax::exp(&neg_abs).map_err(source_error)?;
    let num = where_aligned(&ge, &one, &e)?;
    let denom = jnp::add(&one, &e).map_err(source_error)?;
    div_exact(&num, &denom)
}

/// Stable `log(sigmoid(x))` = `-softplus(-x)` (matching `jax/_src/nn/functions.py`).
fn log_sigmoid_core(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let dt = value_dtype(x).map_err(source_error)?;
    let x = if dt == DType::Bool {
        promote_to_inexact(x)?
    } else {
        Arc::clone(x)
    };
    let neg_x = jnp::negative(&x).map_err(source_error)?;
    let sp = softplus(&neg_x)?;
    jnp::negative(&sp).map_err(source_error)
}

/// Stable `log(1 + exp(x))`.
pub fn softplus(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let x = promote_to_inexact(x)?;
    let dt = value_dtype(&x).map_err(source_error)?;
    if is_complex_dtype(dt) {
        return lax::log1p(&lax::exp(&x).map_err(source_error)?).map_err(source_error);
    }
    let zero = scalar_of(dt, 0.0)?;
    let pos = jnp::maximum(&x, &zero).map_err(source_error)?;
    let neg_abs = jnp::negative(&jnp::abs(&x).map_err(source_error)?).map_err(source_error)?;
    let tail = lax::log1p(&lax::exp(&neg_abs).map_err(source_error)?).map_err(source_error)?;
    jnp::add(&pos, &tail).map_err(source_error)
}

/// SiLU / Swish activation: `x * sigmoid(x)`.
pub fn silu(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let x = promote_to_inexact(x)?;
    let s = sigmoid(&x)?;
    jnp::multiply(&x, &s).map_err(source_error)
}

/// Alias for [`silu`].
pub fn swish(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    silu(x)
}

/// Gaussian Error Linear Unit (exact via `erf` when `approximate == false`,
/// tanh approximation otherwise).
pub fn gelu(x: &CoreIrValue, approximate: bool) -> Result<CoreIrValue, SourceError> {
    if approximate {
        let x = promote_to_inexact(x)?;
        let dt = value_dtype(&x).map_err(source_error)?;
        let half = scalar_of(dt, 0.5)?;
        let one = scalar_of(dt, 1.0)?;
        let k = scalar_of(dt, (2.0 / std::f64::consts::PI).sqrt())?;
        let coeff = scalar_of(dt, 0.044_715)?;
        let x2 = jnp::multiply(&x, &x).map_err(source_error)?;
        let x3 = jnp::multiply(&x2, &x).map_err(source_error)?;
        let inner = jnp::multiply(
            &k,
            &jnp::add(&x, &jnp::multiply(&coeff, &x3).map_err(source_error)?)
                .map_err(source_error)?,
        )
        .map_err(source_error)?;
        let t = lax::tanh(&inner).map_err(source_error)?;
        let factor = jnp::multiply(&half, &jnp::add(&one, &t).map_err(source_error)?)
            .map_err(source_error)?;
        jnp::multiply(&x, &factor).map_err(source_error)
    } else {
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        map_f64_inexact(x, |v| 0.5 * v * (1.0 + so_special::erf(v * inv_sqrt2)))
    }
}

/// Stable `log_softmax` along the last axis (matching `jax/_src/nn/functions.py`).
fn log_softmax_core(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let x_stop = crate::lax::stop_gradient(x).map_err(source_error)?;
    let x_max = jnp::max(&x_stop, Some(&[-1]), true).map_err(source_error)?;
    let shifted = jnp::subtract(x, &x_max).map_err(source_error)?;
    let shifted = promote_to_inexact(&shifted)?;
    let exp_shifted = lax::exp(&shifted).map_err(source_error)?;
    let sum_exp = jnp::sum(&exp_shifted, Some(&[-1]), true).map_err(source_error)?;
    let log_sum_exp = lax::log(&sum_exp).map_err(source_error)?;
    jnp::subtract(&shifted, &log_sum_exp).map_err(source_error)
}

/// Stable `softmax` along the last axis (matching `jax/_src/nn/functions.py`).
fn softmax_core(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let x_stop = crate::lax::stop_gradient(x).map_err(source_error)?;
    let x_max = jnp::max(&x_stop, Some(&[-1]), true).map_err(source_error)?;
    let shifted = promote_to_inexact(&jnp::subtract(x, &x_max).map_err(source_error)?)?;
    let unnormalized = lax::exp(&shifted).map_err(source_error)?;
    let denom = jnp::sum(&unnormalized, Some(&[-1]), true).map_err(source_error)?;
    div_exact(&unnormalized, &denom)
}

/// Continuously differentiable ELU: `max(x, 0) + min(0, alpha * (exp(x / alpha) - 1))`.
pub fn celu(x: &CoreIrValue, alpha: f64) -> Result<CoreIrValue, SourceError> {
    let x = promote_to_inexact(x)?;
    let dt = value_dtype(&x).map_err(source_error)?;
    let zero = scalar_of(dt, 0.0)?;
    let alpha_v = scalar_of(dt, alpha)?;
    let pos = jnp::maximum(&x, &zero).map_err(source_error)?;
    let clamped = jnp::minimum(&x, &zero).map_err(source_error)?;
    let scaled = div_exact(&clamped, &alpha_v)?;
    let neg = jnp::multiply(&alpha_v, &lax::expm1(&scaled).map_err(source_error)?)
        .map_err(source_error)?;
    jnp::add(&pos, &neg).map_err(source_error)
}

/// Scaled exponential linear unit (`jax.nn.selu`).
pub fn selu(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    const ALPHA: f64 = 1.673_263_242_354_377_2;
    const SCALE: f64 = 1.050_700_987_355_480_5;
    let e = elu(x, ALPHA)?;
    let dt = value_dtype(&e).map_err(source_error)?;
    let scale = scalar_of(dt, SCALE)?;
    jnp::multiply(&scale, &e).map_err(source_error)
}

/// Mish activation: `x * tanh(softplus(x))`.
pub fn mish(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let x = promote_to_inexact(x)?;
    let sp = softplus(&x)?;
    let t = lax::tanh(&sp).map_err(source_error)?;
    jnp::multiply(&x, &t).map_err(source_error)
}

/// Stable `logsumexp` over all axes (upstream default `axis=None`).
fn logsumexp_core(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let x = promote_to_inexact(x)?;
    let dt = value_dtype(&x).map_err(source_error)?;
    let shape = host_shape(&x).map_err(source_error)?;
    if shape.iter().product::<usize>() == 0 {
        return scalar_of(dt, f64::NEG_INFINITY);
    }
    let x_stop = crate::lax::stop_gradient(&x).map_err(source_error)?;
    let x_max = jnp::max(&x_stop, None, false).map_err(source_error)?;
    if is_complex_dtype(dt) {
        let shifted = jnp::subtract(&x, &x_max).map_err(source_error)?;
        let sum_exp =
            jnp::sum(&lax::exp(&shifted).map_err(source_error)?, None, false)
                .map_err(source_error)?;
        let log_sum = lax::log(&sum_exp).map_err(source_error)?;
        return jnp::add(&log_sum, &x_max).map_err(source_error);
    }
    let finite = lax::is_finite(&x_max).map_err(source_error)?;
    let zero = scalar_of(dt, 0.0)?;
    let safe_max = where_aligned(&finite, &x_max, &zero)?;
    let shifted = jnp::subtract(&x, &safe_max).map_err(source_error)?;
    let sum_exp =
        jnp::sum(&lax::exp(&shifted).map_err(source_error)?, None, false).map_err(source_error)?;
    let lse = jnp::add(&lax::log(&sum_exp).map_err(source_error)?, &safe_max)
        .map_err(source_error)?;
    where_aligned(&finite, &lse, &x_max)
}

/// One-hot encode integer indices `x` into `num_classes` float32 columns.
pub fn one_hot(x: &CoreIrValue, num_classes: usize) -> Result<CoreIrValue, SourceError> {
    let dt = value_dtype(x).map_err(source_error)?;
    let (lhs, cmp_dt) = if dt == DType::Bool {
        (jnp::astype(x, DType::Int32).map_err(source_error)?, DType::Int32)
    } else {
        (Arc::clone(x), dt)
    };
    let iota_i32 = lax::iota(DType::Int32, &[num_classes], 0).map_err(source_error)?;
    let classes = if cmp_dt == DType::Int32 {
        iota_i32
    } else {
        jnp::astype(&iota_i32, cmp_dt).map_err(source_error)?
    };
    let expanded = jnp::expand_dims(&lhs, -1).map_err(source_error)?;
    let matches = jnp::equal(&expanded, &classes).map_err(source_error)?;
    let out_dt =
        dtypes::canonicalize_dtype(&crate::_src::abstract_arrays::dtype_config(), DType::Float64);
    jnp::astype(&matches, out_dt).map_err(source_error)
}

/// `jax.nn.identity`: returns the input unchanged.
pub fn identity(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    Ok(Arc::clone(x))
}

/// `jax.nn.squareplus`: `0.5 * (x + sqrt(x^2 + b))`.
pub fn squareplus(x: &CoreIrValue, b: f64) -> Result<CoreIrValue, SourceError> {
    let x = promote_to_inexact(x)?;
    let dt = value_dtype(&x).map_err(source_error)?;
    let zero = scalar_of(dt, 0.0)?;
    let half = scalar_of(dt, 0.5)?;
    let b_v = scalar_of(dt, b)?;
    let sqz = lax::sqrt(
        &jnp::add(&jnp::multiply(&x, &x).map_err(source_error)?, &b_v).map_err(source_error)?,
    )
    .map_err(source_error)?;
    let pos_branch =
        jnp::multiply(&half, &jnp::add(&x, &sqz).map_err(source_error)?).map_err(source_error)?;
    let half_b = scalar_of(dt, 0.5 * b)?;
    let neg_branch = div_exact(&half_b, &jnp::subtract(&sqz, &x).map_err(source_error)?)?;
    let is_neg = jnp::less(&x, &zero).map_err(source_error)?;
    where_aligned(&is_neg, &neg_branch, &pos_branch)
}

/// `jax.nn.sparse_plus`: piecewise smooth sparse ReLU approximation.
pub fn sparse_plus(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let x = promote_to_inexact(x)?;
    let dt = value_dtype(&x).map_err(source_error)?;
    let neg_one = scalar_of(dt, -1.0)?;
    let zero = scalar_of(dt, 0.0)?;
    let one = scalar_of(dt, 1.0)?;
    let quarter = scalar_of(dt, 0.25)?;
    let xp1 = jnp::add(&x, &one).map_err(source_error)?;
    let mid = jnp::multiply(&quarter, &jnp::multiply(&xp1, &xp1).map_err(source_error)?)
        .map_err(source_error)?;
    let ge1 = jnp::greater_equal(&x, &one).map_err(source_error)?;
    let upper = where_aligned(&ge1, &x, &mid)?;
    let le_neg1 = jnp::less_equal(&x, &neg_one).map_err(source_error)?;
    where_aligned(&le_neg1, &zero, &upper)
}

/// `jax.nn.soft_sign`: `x / (|x| + 1)` (returns `±1` for `±inf`).
pub fn soft_sign(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let x = promote_to_inexact(x)?;
    let dt = value_dtype(&x).map_err(source_error)?;
    let one = scalar_of(dt, 1.0)?;
    if is_complex_dtype(dt) {
        let ax = jnp::abs(&x).map_err(source_error)?;
        let ax_c = jnp::astype(&ax, dt).map_err(source_error)?;
        let denom = jnp::add(&ax_c, &one).map_err(source_error)?;
        return div_exact(&x, &denom);
    }
    let zero = scalar_of(dt, 0.0)?;
    let inf = scalar_of(dt, f64::INFINITY)?;
    let ax = jnp::abs(&x).map_err(source_error)?;
    let is_inf = jnp::equal(&ax, &inf).map_err(source_error)?;
    let safe_x = where_aligned(&is_inf, &zero, &x)?;
    let denom =
        jnp::add(&jnp::abs(&safe_x).map_err(source_error)?, &one).map_err(source_error)?;
    let finite_branch = div_exact(&safe_x, &denom)?;
    let inf_branch = jnp::sign(&x).map_err(source_error)?;
    where_aligned(&is_inf, &inf_branch, &finite_branch)
}

/// `jax.nn.sparse_sigmoid`: piecewise linear sigmoid clamped to `[0, 1]`.
pub fn sparse_sigmoid(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let x = promote_to_inexact(x)?;
    let dt = value_dtype(&x).map_err(source_error)?;
    let half = scalar_of(dt, 0.5)?;
    let one = scalar_of(dt, 1.0)?;
    let scaled =
        jnp::multiply(&half, &jnp::add(&x, &one).map_err(source_error)?).map_err(source_error)?;
    clamp_exact(0.0, &scaled, 1.0)
}

/// `jax.nn.hard_tanh`: clamp to `[-1, 1]`.
pub fn hard_tanh(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let dt = value_dtype(x).map_err(source_error)?;
    match dt.kind() {
        DTypeKind::UnsignedInteger => clamp_exact(0.0, x, 1.0),
        DTypeKind::Bool => {
            let x_i = jnp::astype(
                x,
                dtypes::canonicalize_dtype(
                    &crate::_src::abstract_arrays::dtype_config(),
                    DType::Int64,
                ),
            )
            .map_err(source_error)?;
            clamp_exact(-1.0, &x_i, 1.0)
        }
        _ => clamp_exact(-1.0, x, 1.0),
    }
}

/// `jax.nn.relu6`: clamp to `[0, 6]`.
pub fn relu6(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let x = promote_to_inexact(x)?;
    clamp_exact(0.0, &x, 6.0)
}

/// `jax.nn.hard_sigmoid`: `relu6(x + 3) / 6`.
pub fn hard_sigmoid(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let x = promote_to_inexact(x)?;
    let dt = value_dtype(&x).map_err(source_error)?;
    let three = scalar_of(dt, 3.0)?;
    let six = scalar_of(dt, 6.0)?;
    let shifted = jnp::add(&x, &three).map_err(source_error)?;
    div_exact(&relu6(&shifted)?, &six)
}

/// `jax.nn.hard_silu`: `x * hard_sigmoid(x)`.
pub fn hard_silu(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let x = promote_to_inexact(x)?;
    let hs = hard_sigmoid(&x)?;
    jnp::multiply(&x, &hs).map_err(source_error)
}

/// `jax.nn.glu`: Gated Linear Unit splitting along the last axis.
pub fn glu(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let shape = host_shape(x).map_err(source_error)?;
    let last = *shape
        .last()
        .ok_or_else(|| SourceError::new(SourceErrorClass::IndexError, "tuple index out of range"))?;
    if !last.is_multiple_of(2) {
        return Err(SourceError::new(
            SourceErrorClass::AssertionError,
            "axis size must be divisible by 2",
        ));
    }
    let x = promote_to_inexact(x)?;
    let parts = jnp::split(&x, 2, -1).map_err(source_error)?;
    let gate = sigmoid(&parts[1])?;
    jnp::multiply(&parts[0], &gate).map_err(source_error)
}

/// `jax.nn.logmeanexp`: `logsumexp(x) - log(size)` over all axes (upstream default `axis=None`).
fn logmeanexp_core(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let shape = host_shape(x).map_err(source_error)?;
    let n: usize = shape.iter().product();
    let lse = logsumexp(x)?;
    let dt = value_dtype(&lse).map_err(source_error)?;
    let log_n = scalar_of(dt, (n as f64).ln())?;
    jnp::subtract(&lse, &log_n).map_err(source_error)
}

/// `jax.nn.standardize`: zero-mean, unit-variance normalization along the last axis.
pub fn standardize(x: &CoreIrValue, epsilon: f64) -> Result<CoreIrValue, SourceError> {
    let shape = host_shape(x).map_err(source_error)?;
    let last = *shape.last().ok_or_else(|| {
        SourceError::new(
            SourceErrorClass::ValueError,
            "standardize requires rank >= 1",
        )
    })?;
    let x = promote_to_inexact(x)?;
    if last == 0 {
        return Ok(x);
    }
    let dt = value_dtype(&x).map_err(source_error)?;
    let inv_n = scalar_of(dt, 1.0 / last as f64)?;
    let mean = jnp::multiply(&jnp::sum(&x, Some(&[-1]), true).map_err(source_error)?, &inv_n)
        .map_err(source_error)?;
    let centered = jnp::subtract(&x, &mean).map_err(source_error)?;
    let sq = jnp::multiply(&centered, &centered).map_err(source_error)?;
    let var = jnp::multiply(&jnp::sum(&sq, Some(&[-1]), true).map_err(source_error)?, &inv_n)
        .map_err(source_error)?;
    let eps = scalar_of(dt, epsilon)?;
    let denom = lax::sqrt(&jnp::add(&var, &eps).map_err(source_error)?).map_err(source_error)?;
    div_exact(&centered, &denom)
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

/// `jax.nn.dot_product_attention`: scaled dot-product attention for 2-D `[T, D]` / `[S, D]` arrays.
pub fn dot_product_attention(
    query: &CoreIrValue,
    key: &CoreIrValue,
    value: &CoreIrValue,
    is_causal: bool,
    scale: Option<f64>,
) -> Result<CoreIrValue, SourceError> {
    let q_shape = host_shape(query).map_err(source_error)?;
    let k_shape = host_shape(key).map_err(source_error)?;
    let v_shape = host_shape(value).map_err(source_error)?;
    let (t, d) = match q_shape.as_slice() {
        [t, d] => (*t, *d),
        other => {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!("dot_product_attention expects 2-D query, got {other:?}"),
            ));
        }
    };
    let (s, dk) = match k_shape.as_slice() {
        [s, dk] => (*s, *dk),
        other => {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!("dot_product_attention expects 2-D key, got {other:?}"),
            ));
        }
    };
    let (sv, _dv) = match v_shape.as_slice() {
        [sv, dv] => (*sv, *dv),
        other => {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!("dot_product_attention expects 2-D value, got {other:?}"),
            ));
        }
    };
    if d != dk || s != sv {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            "dot_product_attention shape mismatch between query/key/value",
        ));
    }
    let q = promote_to_inexact(query)?;
    let dt = value_dtype(&q).map_err(source_error)?;
    let k = if value_dtype(key).map_err(source_error)? == dt {
        Arc::clone(key)
    } else {
        jnp::astype(key, dt).map_err(source_error)?
    };
    let v = if value_dtype(value).map_err(source_error)? == dt {
        Arc::clone(value)
    } else {
        jnp::astype(value, dt).map_err(source_error)?
    };
    let kt = jnp::transpose(&k, Some(&[1, 0])).map_err(source_error)?;
    let scores = jnp::matmul(&q, &kt).map_err(source_error)?;
    let sc = scalar_of(dt, scale.unwrap_or_else(|| 1.0 / (d.max(1) as f64).sqrt()))?;
    let mut logits = jnp::multiply(&scores, &sc).map_err(source_error)?;
    if is_causal {
        let mask_arr = HostArray::from_storage(vec![t, s], HostStorage::Bool(get_causal_mask(t, s)))
            .map_err(|e| SourceError::new(SourceErrorClass::ValueError, e.to_string()))?;
        let mask = Arc::new(mask_arr) as CoreIrValue;
        let neg_inf = scalar_of(dt, f64::NEG_INFINITY)?;
        logits = where_aligned(&mask, &logits, &neg_inf)?;
    }
    let weights = softmax(&logits)?;
    jnp::matmul(&weights, &v).map_err(source_error)
}

fn source_error(error: crate::_src::core::CoreIrError) -> SourceError {
    match error {
        crate::_src::core::CoreIrError::Source(error) => error,
        other => SourceError::new(
            SourceErrorClass::TypeError,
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

    #[test]
    fn nn_functions_trace_under_make_jaxpr_and_grad() {
        use crate::_src::api::{grad, make_jaxpr, JaxCallable};
        use crate::_src::core::ShapedArray;
        use num_bigint::BigInt;

        let aval4 = ShapedArray::new(vec![BigInt::from(4)], DType::Float32, false);
        let x = Arc::new(HostArray::from_vec_f32(vec![-1.0, 0.5, 2.0, 1.0])) as CoreIrValue;
        // Traceable activations + reductions under BOTH make_jaxpr and grad.
        for f in [
            sigmoid,
            silu,
            soft_sign,
            hard_tanh,
            relu6,
            hard_sigmoid,
            hard_silu,
            sparse_plus,
            sparse_sigmoid,
            softmax,
            log_softmax,
            logsumexp,
            logmeanexp,
        ] {
            let jaxpr = make_jaxpr(
                move |args: &[CoreIrValue]| {
                    Ok(vec![f(&args[0]).map_err(crate::_src::core::CoreIrError::Source)?])
                },
                std::slice::from_ref(&aval4),
            )
            .unwrap();
            assert!(!jaxpr.eqns().read().unwrap().is_empty());
            let g = grad(move |args: &[CoreIrValue]| {
                let y = f(&args[0]).map_err(crate::_src::core::CoreIrError::Source)?;
                let shape = host_shape(&y)?;
                if shape.is_empty() {
                    Ok(vec![y])
                } else {
                    Ok(vec![jnp::sum(&y, None, false)?])
                }
            });
            let gv = JaxCallable::call1(&g, &x).unwrap();
            assert_eq!(gv.downcast_ref::<HostArray>().unwrap().shape(), &[4]);
        }

        // Additional make_jaxpr-traceable functions (whose primitives don't all have AD rules yet).
        for f in [glu, softplus, log_sigmoid, selu, mish] {
            let jaxpr = make_jaxpr(
                move |args: &[CoreIrValue]| {
                    Ok(vec![f(&args[0]).map_err(crate::_src::core::CoreIrError::Source)?])
                },
                std::slice::from_ref(&aval4),
            )
            .unwrap();
            assert!(!jaxpr.eqns().read().unwrap().is_empty());
        }

        let std_g = grad(|args: &[CoreIrValue]| {
            let y = standardize(&args[0], 1e-5).map_err(crate::_src::core::CoreIrError::Source)?;
            Ok(vec![jnp::sum(&y, None, false)?])
        });
        assert_eq!(
            JaxCallable::call1(&std_g, &x)
                .unwrap()
                .downcast_ref::<HostArray>()
                .unwrap()
                .shape(),
            &[4]
        );

        let aval22 = ShapedArray::new(vec![BigInt::from(2), BigInt::from(2)], DType::Float32, false);
        let attn_jaxpr = make_jaxpr(
            |args: &[CoreIrValue]| {
                Ok(vec![dot_product_attention(&args[0], &args[1], &args[2], true, None)
                    .map_err(crate::_src::core::CoreIrError::Source)?])
            },
            &[aval22.clone(), aval22.clone(), aval22],
        )
        .unwrap();
        assert!(!attn_jaxpr.eqns().read().unwrap().is_empty());

        let i32_aval = ShapedArray::new(vec![BigInt::from(3)], DType::Int32, false);
        let oh_jaxpr = make_jaxpr(
            |args: &[CoreIrValue]| {
                Ok(vec![one_hot(&args[0], 4).map_err(crate::_src::core::CoreIrError::Source)?])
            },
            &[i32_aval],
        )
        .unwrap();
        assert!(!oh_jaxpr.eqns().read().unwrap().is_empty());
    }
}

fn softmax_body(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    softmax_core(&args[0])
        .map(|value| vec![value])
        .map_err(CoreIrError::Source)
}

/// `jax.nn.softmax`: the whole chain runs as one traced program, so StableHLO/XLA sees
/// (and fuses) it instead of evaluating each primitive eagerly.
pub fn softmax(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    crate::_src::api::fused_values("softmax", softmax_body, std::slice::from_ref(x))
        .map_err(source_error)
        .map(|mut values| values.remove(0))
}

fn log_softmax_body(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    log_softmax_core(&args[0])
        .map(|value| vec![value])
        .map_err(CoreIrError::Source)
}

/// `jax.nn.log_softmax`: the whole chain runs as one traced program, so StableHLO/XLA sees
/// (and fuses) it instead of evaluating each primitive eagerly.
pub fn log_softmax(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    crate::_src::api::fused_values("log_softmax", log_softmax_body, std::slice::from_ref(x))
        .map_err(source_error)
        .map(|mut values| values.remove(0))
}

fn log_sigmoid_body(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    log_sigmoid_core(&args[0])
        .map(|value| vec![value])
        .map_err(CoreIrError::Source)
}

/// `jax.nn.log_sigmoid`: the whole chain runs as one traced program, so StableHLO/XLA sees
/// (and fuses) it instead of evaluating each primitive eagerly.
pub fn log_sigmoid(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    crate::_src::api::fused_values("log_sigmoid", log_sigmoid_body, std::slice::from_ref(x))
        .map_err(source_error)
        .map(|mut values| values.remove(0))
}

fn logsumexp_body(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    logsumexp_core(&args[0])
        .map(|value| vec![value])
        .map_err(CoreIrError::Source)
}

/// `jax.nn.logsumexp`: the whole chain runs as one traced program, so StableHLO/XLA sees
/// (and fuses) it instead of evaluating each primitive eagerly.
pub fn logsumexp(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    crate::_src::api::fused_values("logsumexp", logsumexp_body, std::slice::from_ref(x))
        .map_err(source_error)
        .map(|mut values| values.remove(0))
}

fn logmeanexp_body(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    logmeanexp_core(&args[0])
        .map(|value| vec![value])
        .map_err(CoreIrError::Source)
}

/// `jax.nn.logmeanexp`: the whole chain runs as one traced program, so StableHLO/XLA sees
/// (and fuses) it instead of evaluating each primitive eagerly.
pub fn logmeanexp(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    crate::_src::api::fused_values("logmeanexp", logmeanexp_body, std::slice::from_ref(x))
        .map_err(source_error)
        .map(|mut values| values.remove(0))
}
