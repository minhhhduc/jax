//! Ufunc wrappers from jax/_src/numpy/ufuncs.py.

use std::sync::Arc;

use super::lax_numpy::{binary, host_array, shape_error, unary, value_dtype};
use crate::_src::abstract_arrays::dtype_config;
use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::{self, ArrayDType, DType, DTypeInput};
use crate::_src::host_array::{HostArray, HostStorage};
use crate::_src::lax::lax;

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

macro_rules! unary_op {
    ($($name:ident => $prim:ident),* $(,)?) => {
        $(
            pub fn $name(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
                unary(lax::$prim(), x)
            }
        )*
    };
}

macro_rules! binary_op {
    ($($name:ident => $prim:ident),* $(,)?) => {
        $(
            pub fn $name(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
                binary(lax::$prim(), x, y)
            }
        )*
    };
}

macro_rules! inexact_unary_op {
    ($($name:ident => $prim:ident),* $(,)?) => {
        $(
            pub fn $name(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
                let x = promote_to_inexact(x)?;
                unary(lax::$prim(), &x)
            }
        )*
    };
}

macro_rules! inexact_binary_op {
    ($($name:ident => $prim:ident),* $(,)?) => {
        $(
            pub fn $name(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
                let (x, y) = promote_pair_inexact(x, y)?;
                binary(lax::$prim(), &x, &y)
            }
        )*
    };
}

fn to_numeric_dtype(dt: DType) -> DType {
    if dt == DType::Bool {
        DType::Int32
    } else {
        dt
    }
}

fn promote_to_numeric(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dt = value_dtype(x)?;
    let target = to_numeric_dtype(dt);
    if dt == target {
        Ok(Arc::clone(x))
    } else {
        super::lax_numpy::astype(x, target)
    }
}

fn promote_pair_numeric(
    x: &CoreIrValue,
    y: &CoreIrValue,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let x_dt = value_dtype(x)?;
    let y_dt = value_dtype(y)?;
    if x_dt == DType::Bool && y_dt == DType::Bool {
        return Ok((
            super::lax_numpy::astype(x, DType::Int32)?,
            super::lax_numpy::astype(y, DType::Int32)?,
        ));
    }
    Ok((Arc::clone(x), Arc::clone(y)))
}

fn promote_to_inexact(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dt = value_dtype(x)?;
    let cfg = dtype_config();
    let target = dtypes::canonicalize_dtype(&cfg, dtypes::to_inexact_dtype(dt));
    if dt == target {
        Ok(Arc::clone(x))
    } else {
        super::lax_numpy::astype(x, target)
    }
}

fn promote_pair_inexact(
    x: &CoreIrValue,
    y: &CoreIrValue,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let x_dt = value_dtype(x)?;
    let y_dt = value_dtype(y)?;
    let cfg = dtype_config();
    let inputs = [
        DTypeInput::Array(ArrayDType::strong(x_dt)),
        DTypeInput::Array(ArrayDType::strong(y_dt)),
    ];
    let (promoted, _) = dtypes::lattice_builtin_result_type(&cfg, &inputs)
        .map_err(|e| type_error(e.to_string()))?;
    let target = dtypes::canonicalize_dtype(&cfg, dtypes::to_inexact_dtype(promoted));
    let lhs = if x_dt == target {
        Arc::clone(x)
    } else {
        super::lax_numpy::astype(x, target)?
    };
    let rhs = if y_dt == target {
        Arc::clone(y)
    } else {
        super::lax_numpy::astype(y, target)?
    };
    Ok((lhs, rhs))
}

fn to_bool(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if value_dtype(x)? == DType::Bool {
        Ok(Arc::clone(x))
    } else {
        super::lax_numpy::astype(x, DType::Bool)
    }
}

unary_op!(
    negative => neg_p,
    abs => abs_p,
    floor => floor_p,
    ceil => ceil_p,
    sign => sign_p,
    invert => bitwise_not_p,
);

inexact_unary_op!(
    sin => sin_p,
    cos => cos_p,
    tan => tan_p,
    arcsin => asin_p,
    arccos => acos_p,
    arctan => atan_p,
    sinh => sinh_p,
    cosh => cosh_p,
    tanh => tanh_p,
    exp => exp_p,
    exp2 => exp2_p,
    expm1 => expm1_p,
    log => log_p,
    log1p => log1p_p,
    log2 => log2_p,
    sqrt => sqrt_p,
    cbrt => cbrt_p,
    reciprocal => reciprocal_p,
    arcsinh => asinh_p,
    arccosh => acosh_p,
    arctanh => atanh_p,
);

pub fn logical_not(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    unary(lax::not_p(), &to_bool(x)?)
}

pub fn logical_and(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    binary(lax::and_p(), &to_bool(x)?, &to_bool(y)?)
}

pub fn logical_or(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    binary(lax::or_p(), &to_bool(x)?, &to_bool(y)?)
}

binary_op!(
    add => add_p,
    subtract => sub_p,
    multiply => mul_p,
    maximum => max_p,
    minimum => min_p,
    equal => eq_p,
    not_equal => ne_p,
    less => lt_p,
    less_equal => le_p,
    greater => gt_p,
    greater_equal => ge_p,
    bitwise_and => and_p,
    bitwise_or => or_p,
    bitwise_xor => xor_p,
    left_shift => shift_left_p,
    right_shift => shift_right_arithmetic_p,
);

pub fn power(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let (x, y) = promote_pair_numeric(x, y)?;
    binary(lax::pow_p(), &x, &y)
}

inexact_binary_op!(
    float_power => pow_p,
    arctan2 => atan2_p,
);

/// `jnp.true_divide` / `jnp.divide`: promote integer/bool inputs to inexact
/// dtype and handle mixed complex/real division component-wise
/// (upstream `jax/_src/numpy/ufuncs.py:2539-2548`).
pub fn true_divide(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let x_dt = value_dtype(x)?;
    let y_dt = value_dtype(y)?;
    let cfg = dtype_config();
    let inputs = [
        DTypeInput::Array(ArrayDType::strong(x_dt)),
        DTypeInput::Array(ArrayDType::strong(y_dt)),
    ];
    let (promoted, _) = dtypes::lattice_builtin_result_type(&cfg, &inputs)
        .map_err(|e| type_error(e.to_string()))?;
    let target = dtypes::canonicalize_dtype(&cfg, dtypes::to_inexact_dtype(promoted));
    if is_complex_dtype(x_dt) && !is_complex_dtype(y_dt) {
        let real_target = match target {
            DType::Complex64 => DType::Float32,
            DType::Complex128 => DType::Float64,
            dt => dt,
        };
        let lhs = if x_dt == target {
            Arc::clone(x)
        } else {
            super::lax_numpy::astype(x, target)?
        };
        let rhs = if y_dt == real_target {
            Arc::clone(y)
        } else {
            super::lax_numpy::astype(y, real_target)?
        };
        let re = binary(lax::div_p(), &unary(lax::real_p(), &lhs)?, &rhs)?;
        let im = binary(lax::div_p(), &unary(lax::imag_p(), &lhs)?, &rhs)?;
        return lax::complex(&re, &im);
    }
    let lhs = if x_dt == target {
        Arc::clone(x)
    } else {
        super::lax_numpy::astype(x, target)?
    };
    let rhs = if y_dt == target {
        Arc::clone(y)
    } else {
        super::lax_numpy::astype(y, target)?
    };
    binary(lax::div_p(), &lhs, &rhs)
}

pub fn divide(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    true_divide(x, y)
}

/// `jnp.remainder`: sign-adjusted remainder matching divisor sign
/// (upstream `jax/_src/numpy/ufuncs.py:3364-3375`).
pub fn remainder(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let x_dt = value_dtype(x)?;
    let y_dt = value_dtype(y)?;
    let cfg = dtype_config();
    let inputs = [
        DTypeInput::Array(ArrayDType::strong(x_dt)),
        DTypeInput::Array(ArrayDType::strong(y_dt)),
    ];
    let (target, _) = dtypes::lattice_builtin_result_type(&cfg, &inputs)
        .map_err(|e| type_error(e.to_string()))?;
    let target = dtypes::canonicalize_dtype(&cfg, to_numeric_dtype(target));
    let lhs = if x_dt == target {
        Arc::clone(x)
    } else {
        super::lax_numpy::astype(x, target)?
    };
    let rhs_raw = if y_dt == target {
        Arc::clone(y)
    } else {
        super::lax_numpy::astype(y, target)?
    };
    let zero = scalar_of_dtype(target, 0.0)?;
    let rhs = if matches!(
        target,
        DType::Int4
            | DType::Int8
            | DType::Int16
            | DType::Int32
            | DType::Int64
            | DType::Uint4
            | DType::Uint8
            | DType::Uint16
            | DType::Uint32
            | DType::Uint64
    ) {
        let is_zero = equal(&rhs_raw, &zero)?;
        let one = scalar_of_dtype(target, 1.0)?;
        super::lax_numpy::where_(&is_zero, &one, &rhs_raw)?
    } else {
        rhs_raw
    };
    let trunc_mod = binary(lax::rem_p(), &lhs, &rhs)?;
    let trunc_nz = not_equal(&trunc_mod, &zero)?;
    let trunc_neg = less(&trunc_mod, &zero)?;
    let rhs_neg = less(&rhs, &zero)?;
    let do_plus = logical_and(&not_equal(&trunc_neg, &rhs_neg)?, &trunc_nz)?;
    let shifted = add(&trunc_mod, &rhs)?;
    super::lax_numpy::where_(&do_plus, &shifted, &trunc_mod)
}

fn scalar_of_dtype(dtype: DType, val: f64) -> Result<CoreIrValue, CoreIrError> {
    let storage = match dtype {
        DType::Bool => HostStorage::Bool(vec![val != 0.0]),
        DType::Float64 => HostStorage::F64(vec![val]),
        DType::Float32 => HostStorage::F32(vec![val as f32]),
        DType::Int64 => HostStorage::I64(vec![val as i64]),
        DType::Int32 => HostStorage::I32(vec![val as i32]),
        DType::Int16 => HostStorage::I16(vec![val as i16]),
        DType::Int8 => HostStorage::I8(vec![val as i8]),
        DType::Uint64 => HostStorage::U64(vec![val as u64]),
        DType::Uint32 => HostStorage::U32(vec![val as u32]),
        DType::Uint16 => HostStorage::U16(vec![val as u16]),
        DType::Uint8 => HostStorage::U8(vec![val as u8]),
        _ => HostStorage::F32(vec![val as f32]),
    };
    let arr = HostArray::from_storage(vec![], storage).map_err(|e| shape_error(e.to_string()))?;
    Ok(Arc::new(arr) as CoreIrValue)
}

/// `jnp.logaddexp` over the host reference seam.
pub fn logaddexp(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let left = host_array(x)?;
    let right = host_array(y)?;
    let inputs = [
        DTypeInput::Array(ArrayDType::strong(left.dtype())),
        DTypeInput::Array(ArrayDType::strong(right.dtype())),
    ];
    let config = dtype_config();
    let (dtype, _) = dtypes::lattice_builtin_result_type(&config, &inputs)
        .map_err(|error| type_error(error.to_string()))?;
    let dtype = dtypes::canonicalize_dtype(&config, dtypes::to_inexact_dtype(dtype));
    let left = left
        .cast(dtype)
        .map_err(|error| shape_error(error.to_string()))?;
    let right = right
        .cast(dtype)
        .map_err(|error| shape_error(error.to_string()))?;
    let result = crate::_src::lax_reference::logaddexp(&left, &right)
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(result) as CoreIrValue)
}

pub fn square(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let x = promote_to_numeric(x)?;
    unary(lax::square_p(), &x)
}

pub fn positive(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    Ok(x.clone())
}

pub fn isfinite(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    unary(lax::is_finite_p(), x)
}

fn host_predicate(
    x: &CoreIrValue,
    op: crate::_src::host_array::UnOp,
) -> Result<CoreIrValue, CoreIrError> {
    let array = host_array(x)?
        .unary(op)
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}

/// `jnp.isnan`: traced as `x != x` when a tracer is involved (so XLA can fuse it),
/// evaluated by the fast host map otherwise.
pub fn isnan(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if !crate::_src::api::is_traced_value(x) {
        return host_predicate(x, crate::_src::host_array::UnOp::IsNan);
    }
    match value_dtype(x)? {
        DType::Complex64 | DType::Complex128 => {
            let re = unary(lax::real_p(), x)?;
            let im = unary(lax::imag_p(), x)?;
            binary(lax::or_p(), &isnan(&re)?, &isnan(&im)?)
        }
        dtype => {
            let eq = binary(lax::eq_p(), x, x)?;
            let _ = dtype;
            unary(lax::not_p(), &eq)
        }
    }
}

/// `jnp.isinf`: traced as `!finite && !nan` when a tracer is involved; host map otherwise.
pub fn isinf(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if !crate::_src::api::is_traced_value(x) {
        return host_predicate(x, crate::_src::host_array::UnOp::IsInf);
    }
    let not_finite = unary(lax::not_p(), &unary(lax::is_finite_p(), x)?)?;
    let not_nan = unary(lax::not_p(), &isnan(x)?)?;
    binary(lax::and_p(), &not_finite, &not_nan)
}

fn float_scalar_for(x: &CoreIrValue, value: f64) -> Result<CoreIrValue, CoreIrError> {
    let scalar = if super::lax_numpy::value_dtype(x)? == dtypes::DType::Float64 {
        crate::_src::host_array::HostScalar::F64(value)
    } else {
        crate::_src::host_array::HostScalar::F32(value as f32)
    };
    super::array_creation::full(&[], scalar)
}

/// `jnp.deg2rad` / `jnp.radians`: convert angles from degrees to radians.
pub fn deg2rad(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let factor = float_scalar_for(x, std::f64::consts::PI / 180.0)?;
    multiply(x, &factor)
}

pub fn radians(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    deg2rad(x)
}

/// `jnp.rad2deg` / `jnp.degrees`: convert angles from radians to degrees.
pub fn rad2deg(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let factor = float_scalar_for(x, 180.0 / std::f64::consts::PI)?;
    multiply(x, &factor)
}

pub fn degrees(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    rad2deg(x)
}

/// `jnp.hypot`: element-wise `sqrt(x^2 + y^2)`.
pub fn hypot(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let left = host_array(x)?;
    let right = host_array(y)?;
    if is_complex_dtype(left.dtype()) || is_complex_dtype(right.dtype()) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "jnp.hypot is not well defined for complex-valued inputs. Please convert to real values first, such as by using abs(x)",
        )));
    }
    let dtype = if matches!(left.dtype(), dtypes::DType::Float64)
        || matches!(right.dtype(), dtypes::DType::Float64)
    {
        dtypes::DType::Float64
    } else {
        dtypes::DType::Float32
    };
    let shape = crate::_src::host_array::broadcast_shapes(left.shape(), right.shape())
        .map_err(|error| shape_error(error.to_string()))?;
    let left = left
        .cast(dtype)
        .map_err(|error| shape_error(error.to_string()))?
        .broadcast_to(&shape)
        .map_err(|error| shape_error(error.to_string()))?;
    let right = right
        .cast(dtype)
        .map_err(|error| shape_error(error.to_string()))?
        .broadcast_to(&shape)
        .map_err(|error| shape_error(error.to_string()))?;
    let values = crate::_src::host_array::storage_to_nums(left.storage())
        .into_iter()
        .zip(crate::_src::host_array::storage_to_nums(right.storage()))
        .map(|(x, y)| crate::_src::host_array::Num::F(
            crate::_src::host_array::num_to_f64(x).hypot(crate::_src::host_array::num_to_f64(y)),
        ))
        .collect::<Vec<_>>();
    let result = crate::_src::host_array::HostArray::from_storage(
        shape,
        crate::_src::host_array::nums_to_storage(&values, dtype),
    )
    .map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(result) as CoreIrValue)
}

fn wrap_between_f32(x: f32, half_period: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    let period = 2.0 * half_period;
    let mut m = (x + half_period) % period;
    if m < 0.0 {
        m += period;
    }
    m - half_period
}

fn wrap_between_f64(x: f64, half_period: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let period = 2.0 * half_period;
    let mut m = (x + half_period) % period;
    if m < 0.0 {
        m += period;
    }
    m - half_period
}

fn complex_logaddexp2_f32(
    a: num_complex::Complex32,
    b: num_complex::Complex32,
) -> num_complex::Complex32 {
    use num_complex::Complex32;
    if a.re.is_nan() || a.im.is_nan() || b.re.is_nan() || b.im.is_nan() {
        return Complex32::new(f32::NAN, f32::NAN);
    }
    let amax = if (a.re, a.im) >= (b.re, b.im) { a } else { b };
    let delta = (a + b) - amax * Complex32::new(2.0, 0.0);
    let ln2 = std::f32::consts::LN_2;
    let exp2_delta = (delta * Complex32::new(ln2, 0.0)).exp();
    let res = amax + (Complex32::new(1.0, 0.0) + exp2_delta).ln() / ln2;
    Complex32::new(res.re, wrap_between_f32(res.im, std::f32::consts::PI / ln2))
}

fn complex_logaddexp2_f64(
    a: num_complex::Complex64,
    b: num_complex::Complex64,
) -> num_complex::Complex64 {
    use num_complex::Complex64;
    if a.re.is_nan() || a.im.is_nan() || b.re.is_nan() || b.im.is_nan() {
        return Complex64::new(f64::NAN, f64::NAN);
    }
    let amax = if (a.re, a.im) >= (b.re, b.im) { a } else { b };
    let delta = (a + b) - amax * Complex64::new(2.0, 0.0);
    let ln2 = std::f64::consts::LN_2;
    let exp2_delta = (delta * Complex64::new(ln2, 0.0)).exp();
    let res = amax + (Complex64::new(1.0, 0.0) + exp2_delta).ln() / ln2;
    Complex64::new(res.re, wrap_between_f64(res.im, std::f64::consts::PI / ln2))
}

/// `jnp.logaddexp2`: numerically stable `log2(2^x + 2^y)`.
pub fn logaddexp2(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if super::lax_numpy::is_dynamic_tracer(x) || super::lax_numpy::is_dynamic_tracer(y) {
        let m = maximum(x, y)?;
        let dx = subtract(x, &m)?;
        let dy = subtract(y, &m)?;
        let sum_exp = add(&exp2(&dx)?, &exp2(&dy)?)?;
        return add(&m, &log2(&sum_exp)?);
    }
    use crate::_src::host_array::{HostArray, Num, broadcast_shapes, num_to_f64, nums_to_storage, storage_to_nums};
    let left = host_array(x)?;
    let right = host_array(y)?;
    let inputs = [
        DTypeInput::Array(ArrayDType::strong(left.dtype())),
        DTypeInput::Array(ArrayDType::strong(right.dtype())),
    ];
    let config = dtype_config();
    let (dtype, _) = dtypes::lattice_builtin_result_type(&config, &inputs)
        .map_err(|error| type_error(error.to_string()))?;
    let dtype = dtypes::canonicalize_dtype(&config, dtypes::to_inexact_dtype(dtype));
    let shape = broadcast_shapes(left.shape(), right.shape())
        .map_err(|error| shape_error(error.to_string()))?;
    let left = left
        .cast(dtype)
        .map_err(|error| shape_error(error.to_string()))?
        .broadcast_to(&shape)
        .map_err(|error| shape_error(error.to_string()))?;
    let right = right
        .cast(dtype)
        .map_err(|error| shape_error(error.to_string()))?
        .broadcast_to(&shape)
        .map_err(|error| shape_error(error.to_string()))?;
    let storage = match (left.storage(), right.storage()) {
        (HostStorage::C64(lv), HostStorage::C64(rv)) => HostStorage::C64(
            lv.iter()
                .zip(rv.iter())
                .map(|(&a, &b)| complex_logaddexp2_f32(a, b))
                .collect(),
        ),
        (HostStorage::C128(lv), HostStorage::C128(rv)) => HostStorage::C128(
            lv.iter()
                .zip(rv.iter())
                .map(|(&a, &b)| complex_logaddexp2_f64(a, b))
                .collect(),
        ),
        _ => {
            let values: Vec<Num> = storage_to_nums(left.storage())
                .into_iter()
                .zip(storage_to_nums(right.storage()))
                .map(|(a, b)| {
                    let af = num_to_f64(a);
                    let bf = num_to_f64(b);
                    let out = if af.is_nan() || bf.is_nan() {
                        f64::NAN
                    } else if af == bf && af.is_infinite() {
                        af
                    } else {
                        let m = af.max(bf);
                        let d = af.min(bf) - m;
                        m + d.exp2().ln_1p() / std::f64::consts::LN_2
                    };
                    Num::F(out)
                })
                .collect();
            nums_to_storage(&values, dtype)
        }
    };
    let result = HostArray::from_storage(shape, storage)
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(result) as CoreIrValue)
}

/// `jnp.absolute` / `jnp.fabs`: element-wise absolute value.
pub fn absolute(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    abs(x)
}

pub fn fabs(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if is_complex_dtype(value_dtype(x)?) {
        return Err(type_error("ufunc 'fabs' does not support complex dtypes"));
    }
    abs(&promote_to_inexact(x)?)
}

/// `jnp.log10`: base-10 logarithm (`log2(x) / log2(10)`).
pub fn log10(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let denom = float_scalar_for(x, 10.0_f64.log2())?;
    divide(&log2(x)?, &denom)
}

/// `jnp.logical_xor`: element-wise boolean XOR.
pub fn logical_xor(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let or_xy = logical_or(x, y)?;
    let and_xy = logical_and(x, y)?;
    logical_and(&or_xy, &logical_not(&and_xy)?)
}

fn fminmax_host(
    x: &CoreIrValue,
    y: &CoreIrValue,
    is_max: bool,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::host_array::{HostArray, Num, broadcast_shapes, nums_to_storage, storage_to_nums};
    let left = host_array(x)?;
    let right = host_array(y)?;
    let inputs = [
        DTypeInput::Array(ArrayDType::strong(left.dtype())),
        DTypeInput::Array(ArrayDType::strong(right.dtype())),
    ];
    let config = dtype_config();
    let (dtype, _) = dtypes::lattice_builtin_result_type(&config, &inputs)
        .map_err(|error| type_error(error.to_string()))?;
    let dtype = dtypes::canonicalize_dtype(&config, dtype);
    let shape = broadcast_shapes(left.shape(), right.shape())
        .map_err(|error| shape_error(error.to_string()))?;
    let left = left
        .cast(dtype)
        .map_err(|error| shape_error(error.to_string()))?
        .broadcast_to(&shape)
        .map_err(|error| shape_error(error.to_string()))?;
    let right = right
        .cast(dtype)
        .map_err(|error| shape_error(error.to_string()))?
        .broadcast_to(&shape)
        .map_err(|error| shape_error(error.to_string()))?;
    let values: Vec<Num> = storage_to_nums(left.storage())
        .into_iter()
        .zip(storage_to_nums(right.storage()))
        .map(|(a, b)| match (a, b) {
            // Return the non-NaN operand; for equal signed zeros, return the second operand.
            (Num::F(a), Num::F(b)) => Num::F(if a.is_nan() {
                b
            } else if b.is_nan() || (a == 0.0 && b == 0.0) {
                if b.is_nan() { a } else { b }
            } else if is_max {
                if a > b { a } else { b }
            } else if a < b {
                a
            } else {
                b
            }),
            (Num::I(a), Num::I(b)) => Num::I(if is_max { a.max(b) } else { a.min(b) }),
            (Num::U(a), Num::U(b)) => Num::U(if is_max { a.max(b) } else { a.min(b) }),
            (Num::C(ar, ai), Num::C(br, bi)) => {
                let a_nan = ar.is_nan() || ai.is_nan();
                let b_nan = br.is_nan() || bi.is_nan();
                if a_nan {
                    Num::C(br, bi)
                } else if b_nan {
                    Num::C(ar, ai)
                } else if is_max {
                    if (ar, ai) >= (br, bi) {
                        Num::C(ar, ai)
                    } else {
                        Num::C(br, bi)
                    }
                } else if (ar, ai) <= (br, bi) {
                    Num::C(ar, ai)
                } else {
                    Num::C(br, bi)
                }
            }
            (a, b) => {
                let af = crate::_src::host_array::num_to_f64(a);
                let bf = crate::_src::host_array::num_to_f64(b);
                Num::F(if is_max { af.max(bf) } else { af.min(bf) })
            }
        })
        .collect();
    let result = HostArray::from_storage(shape, nums_to_storage(&values, dtype))
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(result) as CoreIrValue)
}

/// `jnp.fmax`: element-wise maximum ignoring NaNs.
pub fn fmax(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    fminmax_host(x, y, true)
}

/// `jnp.fmin`: element-wise minimum ignoring NaNs.
pub fn fmin(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    fminmax_host(x, y, false)
}

/// `jnp.isposinf`: element-wise `True` where `x == +inf`.
pub fn isposinf(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if is_complex_dtype(value_dtype(x)?) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "isposinf/isneginf are not well defined for complex types",
        )));
    }
    let zero = float_scalar_for(x, 0.0)?;
    logical_and(&isinf(x)?, &greater(x, &zero)?)
}

/// `jnp.isneginf`: element-wise `True` where `x == -inf`.
pub fn isneginf(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if is_complex_dtype(value_dtype(x)?) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "isposinf/isneginf are not well defined for complex types",
        )));
    }
    let zero = float_scalar_for(x, 0.0)?;
    logical_and(&isinf(x)?, &less(x, &zero)?)
}

/// `jnp.nan_to_num`: replace NaN with `nan`, +inf with `posinf`, -inf with `neginf`.
pub fn nan_to_num(
    x: &CoreIrValue,
    nan: f32,
    posinf: f32,
    neginf: f32,
) -> Result<CoreIrValue, CoreIrError> {
    if is_complex_dtype(value_dtype(x)?) {
        let re = nan_to_num(&unary(lax::real_p(), x)?, nan, posinf, neginf)?;
        let im = nan_to_num(&unary(lax::imag_p(), x)?, nan, posinf, neginf)?;
        return lax::complex(&re, &im);
    }
    let nan_v = float_scalar_for(x, f64::from(nan))?;
    let pos_v = float_scalar_for(x, f64::from(posinf))?;
    let neg_v = float_scalar_for(x, f64::from(neginf))?;
    let r = super::lax_numpy::where_(&isnan(x)?, &nan_v, x)?;
    let r = super::lax_numpy::where_(&isposinf(&r)?, &pos_v, &r)?;
    super::lax_numpy::where_(&isneginf(&r)?, &neg_v, &r)
}

/// `jnp.mod`: alias for `remainder`.
pub fn mod_(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    remainder(x, y)
}

/// `jnp.floor_divide`: largest integer less than or equal to the division of the inputs.
pub fn floor_divide(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if is_complex_dtype(value_dtype(x)?) || is_complex_dtype(value_dtype(y)?) {
        return Err(type_error(
            "floor_divide does not support complex-valued inputs",
        ));
    }
    if !super::lax_numpy::is_dynamic_tracer(x) && !super::lax_numpy::is_dynamic_tracer(y) {
        let left = host_array(x)?;
        let right = host_array(y)?;
        let is_signed_int = |dt: dtypes::DType| {
            matches!(
                dt,
                dtypes::DType::Int8 | dtypes::DType::Int16 | dtypes::DType::Int32 | dtypes::DType::Int64
            )
        };
        let is_unsigned_int = |dt: dtypes::DType| {
            matches!(
                dt,
                dtypes::DType::Uint8
                    | dtypes::DType::Uint16
                    | dtypes::DType::Uint32
                    | dtypes::DType::Uint64
            )
        };
        if (is_signed_int(left.dtype()) && is_signed_int(right.dtype()))
            || (is_unsigned_int(left.dtype()) && is_unsigned_int(right.dtype()))
        {
            use crate::_src::host_array::{HostArray, Num, broadcast_shapes, nums_to_storage, storage_to_nums};
            let inputs = [
                DTypeInput::Array(ArrayDType::strong(left.dtype())),
                DTypeInput::Array(ArrayDType::strong(right.dtype())),
            ];
            let config = dtype_config();
            let (dtype, _) = dtypes::lattice_builtin_result_type(&config, &inputs)
                .map_err(|error| type_error(error.to_string()))?;
            let dtype = dtypes::canonicalize_dtype(&config, dtype);
            let shape = broadcast_shapes(left.shape(), right.shape())
                .map_err(|error| shape_error(error.to_string()))?;
            let left = left
                .cast(dtype)
                .map_err(|error| shape_error(error.to_string()))?
                .broadcast_to(&shape)
                .map_err(|error| shape_error(error.to_string()))?;
            let right = right
                .cast(dtype)
                .map_err(|error| shape_error(error.to_string()))?
                .broadcast_to(&shape)
                .map_err(|error| shape_error(error.to_string()))?;
            let values: Vec<Num> = storage_to_nums(left.storage())
                .into_iter()
                .zip(storage_to_nums(right.storage()))
                .map(|(a, b)| match (a, b) {
                    (Num::I(a), Num::I(b)) => {
                        if b == 0 {
                            Num::I(0)
                        } else {
                            let q = a.wrapping_div(b);
                            let r = a.wrapping_rem(b);
                            Num::I(if r != 0 && (r < 0) != (b < 0) {
                                q.wrapping_sub(1)
                            } else {
                                q
                            })
                        }
                    }
                    (Num::U(a), Num::U(b)) => {
                        if b == 0 {
                            Num::U(0)
                        } else {
                            Num::U(a.wrapping_div(b))
                        }
                    }
                    _ => unreachable!("integer dtype"),
                })
                .collect();
            let out = HostArray::from_storage(shape, nums_to_storage(&values, dtype))
                .map_err(|error| shape_error(error.to_string()))?;
            return Ok(std::sync::Arc::new(out) as CoreIrValue);
        }
    }
    floor(&divide(x, y)?)
}

/// `jnp.fmod`: element-wise C-style remainder of division (sign of dividend),
/// preserving integer dtype (upstream `jax/_src/numpy/ufuncs.py:3420-3425`).
pub fn fmod(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let x_dt = value_dtype(x)?;
    let y_dt = value_dtype(y)?;
    let cfg = dtype_config();
    let inputs = [
        DTypeInput::Array(ArrayDType::strong(x_dt)),
        DTypeInput::Array(ArrayDType::strong(y_dt)),
    ];
    let (raw_target, _) = dtypes::lattice_builtin_result_type(&cfg, &inputs)
        .map_err(|e| type_error(e.to_string()))?;
    let is_bool_pair = raw_target == DType::Bool;
    let target = dtypes::canonicalize_dtype(&cfg, to_numeric_dtype(raw_target));
    let lhs = if x_dt == target {
        Arc::clone(x)
    } else {
        super::lax_numpy::astype(x, target)?
    };
    let rhs_raw = if y_dt == target {
        Arc::clone(y)
    } else {
        super::lax_numpy::astype(y, target)?
    };
    if is_bool_pair {
        // Upstream JAX `fmod` checks `issubdtype(result_type(x1, x2), integer)`
        // before `promote_args_numeric`, so bool pairs bypass the `x2 == 0 -> 1`
        // guard and evaluate XLA `srem(lhs, 0) == lhs` on promoted `int32`.
        let zero = scalar_of_dtype(target, 0.0)?;
        let one = scalar_of_dtype(target, 1.0)?;
        let is_zero = equal(&rhs_raw, &zero)?;
        let safe_rhs = super::lax_numpy::where_(&is_zero, &one, &rhs_raw)?;
        let rem = binary(lax::rem_p(), &lhs, &safe_rhs)?;
        return super::lax_numpy::where_(&is_zero, &lhs, &rem);
    }
    let rhs = if matches!(
        target.kind(),
        dtypes::DTypeKind::SignedInteger | dtypes::DTypeKind::UnsignedInteger
    ) {
        let zero = scalar_of_dtype(target, 0.0)?;
        let one = scalar_of_dtype(target, 1.0)?;
        let is_zero = equal(&rhs_raw, &zero)?;
        super::lax_numpy::where_(&is_zero, &one, &rhs_raw)?
    } else {
        rhs_raw
    };
    binary(lax::rem_p(), &lhs, &rhs)
}

/// `jnp.divmod`: element-wise quotient and remainder simultaneously.
pub fn divmod(
    x: &CoreIrValue,
    y: &CoreIrValue,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    Ok((floor_divide(x, y)?, mod_(x, y)?))
}

fn f64_ldexp(mut x: f64, exp: f64) -> f64 {
    if exp.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    if exp.is_infinite() {
        return if exp.is_sign_positive() {
            f64::INFINITY.copysign(x)
        } else {
            0.0_f64.copysign(x)
        };
    }
    let mut rem = exp;
    while rem > 512.0 {
        x *= 2.0_f64.powi(512);
        rem -= 512.0;
    }
    while rem < -512.0 {
        x *= 2.0_f64.powi(-512);
        rem += 512.0;
    }
    x * rem.exp2()
}

/// `jnp.ldexp`: return `x1 * 2**x2`, element-wise.
pub fn ldexp(x1: &CoreIrValue, x2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if super::lax_numpy::is_dynamic_tracer(x1) || super::lax_numpy::is_dynamic_tracer(x2) {
        return multiply(x1, &exp2(x2)?);
    }
    use crate::_src::host_array::{HostArray, Num, broadcast_shapes, num_to_f64, nums_to_storage, storage_to_nums};
    let left = host_array(x1)?;
    let right = host_array(x2)?;
    let is_int_or_bool = |dt: DType| {
        matches!(
            dt.kind(),
            dtypes::DTypeKind::Bool
                | dtypes::DTypeKind::SignedInteger
                | dtypes::DTypeKind::UnsignedInteger
        )
    };
    if is_complex_dtype(left.dtype()) || !is_int_or_bool(right.dtype()) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "ldexp not supported for input types (dtype('{}'), dtype('{}'))",
                left.dtype(),
                right.dtype()
            ),
        )));
    }
    let dtype = if left.dtype() == dtypes::DType::Float64 || right.dtype() == dtypes::DType::Float64 {
        dtypes::DType::Float64
    } else {
        dtypes::DType::Float32
    };
    let shape = broadcast_shapes(left.shape(), right.shape())
        .map_err(|error| shape_error(error.to_string()))?;
    let left = left
        .broadcast_to(&shape)
        .map_err(|error| shape_error(error.to_string()))?;
    let right = right
        .broadcast_to(&shape)
        .map_err(|error| shape_error(error.to_string()))?;
    let values: Vec<Num> = storage_to_nums(left.storage())
        .into_iter()
        .zip(storage_to_nums(right.storage()))
        .map(|(a, b)| Num::F(f64_ldexp(num_to_f64(a), num_to_f64(b))))
        .collect();
    let out = HostArray::from_storage(shape, nums_to_storage(&values, dtype))
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(out) as CoreIrValue)
}

/// `jnp.rint`: round elements of the array to the nearest integer (ties to even).
pub fn rint(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::host_array::{HostArray, HostStorage};
    use num_complex::{Complex32, Complex64};
    let promoted = promote_to_inexact(x)?;
    let arr = host_array(&promoted)?;
    let shape = arr.shape().to_vec();
    let storage = match arr.storage() {
        HostStorage::F32(v) => HostStorage::F32(v.iter().map(|a| a.round_ties_even()).collect()),
        HostStorage::F64(v) => HostStorage::F64(v.iter().map(|a| a.round_ties_even()).collect()),
        HostStorage::C64(v) => HostStorage::C64(
            v.iter()
                .map(|c| Complex32::new(c.re.round_ties_even(), c.im.round_ties_even()))
                .collect(),
        ),
        HostStorage::C128(v) => HostStorage::C128(
            v.iter()
                .map(|c| Complex64::new(c.re.round_ties_even(), c.im.round_ties_even()))
                .collect(),
        ),
        other => other.clone(),
    };
    let out = HostArray::from_storage(shape, storage)
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(out) as CoreIrValue)
}

/// `jnp.bitwise_not` / `jnp.bitwise_invert`: aliases for `invert`.
pub fn bitwise_not(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    invert(x)
}

pub fn bitwise_invert(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    invert(x)
}

fn is_complex_dtype(dtype: crate::_src::dtypes::DType) -> bool {
    matches!(
        dtype,
        crate::_src::dtypes::DType::Complex64 | crate::_src::dtypes::DType::Complex128
    )
}

/// `jnp.real`: return the real part of the complex argument (identity for real dtypes).
pub fn real(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if is_complex_dtype(super::lax_numpy::value_dtype(x)?) {
        unary(lax::real_p(), x)
    } else {
        Ok(x.clone())
    }
}

/// `jnp.imag`: return the imaginary part of the complex argument (zeros for real dtypes).
pub fn imag(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dtype = super::lax_numpy::value_dtype(x)?;
    if is_complex_dtype(dtype) {
        unary(lax::imag_p(), x)
    } else {
        super::array_creation::zeros_like(x, Some(dtype))
    }
}

/// `jnp.conj` / `jnp.conjugate`: complex conjugate (identity for real dtypes).
pub fn conj(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if is_complex_dtype(super::lax_numpy::value_dtype(x)?) {
        unary(lax::conj_p(), x)
    } else {
        Ok(x.clone())
    }
}

pub fn conjugate(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    conj(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::_src::host_array::{HostArray, HostStorage};

    #[test]
    fn fmax_fmin_floor_divide_ldexp_and_f64_precision() {
        let a = std::sync::Arc::new(HostArray::from_vec_f32(vec![f32::NAN, 1.0, f32::NAN])) as CoreIrValue;
        let b = std::sync::Arc::new(HostArray::from_vec_f32(vec![1.0, f32::NAN, f32::NAN])) as CoreIrValue;
        let mx_out = fmax(&a, &b).unwrap();
        let mx_h = host_array(&mx_out).unwrap();
        let HostStorage::F32(mx) = mx_h.storage() else { panic!() };
        let mn_out = fmin(&a, &b).unwrap();
        let mn_h = host_array(&mn_out).unwrap();
        let HostStorage::F32(mn) = mn_h.storage() else { panic!() };
        assert_eq!(mx[0], 1.0);
        assert_eq!(mx[1], 1.0);
        assert!(mx[2].is_nan());
        assert_eq!(mn[0], 1.0);
        assert_eq!(mn[1], 1.0);
        assert!(mn[2].is_nan());

        let i1 = std::sync::Arc::new(HostArray::from_vec_i32(vec![-3, 3, -4])) as CoreIrValue;
        let i2 = std::sync::Arc::new(HostArray::from_vec_i32(vec![2, -2, 2])) as CoreIrValue;
        let fd_out = floor_divide(&i1, &i2).unwrap();
        let fd_h = host_array(&fd_out).unwrap();
        let HostStorage::I32(fd) = fd_h.storage() else { panic!() };
        assert_eq!(fd, &[-2, -2, -2]);

        let lx = std::sync::Arc::new(HostArray::from_vec_f64(vec![0.0, 1e-300])) as CoreIrValue;
        let le = std::sync::Arc::new(HostArray::from_vec_i32(vec![1000, 1000])) as CoreIrValue;
        let ld_out = ldexp(&lx, &le).unwrap();
        let ld_h = host_array(&ld_out).unwrap();
        let HostStorage::F64(ld) = ld_h.storage() else { panic!() };
        assert_eq!(ld[0], 0.0);
        assert!((ld[1] - 1e-300 * 2.0_f64.powi(512) * 2.0_f64.powi(488)).abs() < 1e-12);

        let deg = std::sync::Arc::new(HostArray::from_vec_f64(vec![180.0])) as CoreIrValue;
        let rad_out = deg2rad(&deg).unwrap();
        let rad_h = host_array(&rad_out).unwrap();
        let HostStorage::F64(rad) = rad_h.storage() else { panic!() };
        assert!((rad[0] - std::f64::consts::PI).abs() < 1e-15);
    }

    #[test]
    fn bool_numeric_promotion_and_complex_logaddexp2() {
        let a = Arc::new(HostArray::from_vec_bool(vec![false, true, false, true])) as CoreIrValue;
        let b = Arc::new(HostArray::from_vec_bool(vec![false, false, true, true])) as CoreIrValue;

        let sq_out = square(&a).unwrap();
        let sq_h = host_array(&sq_out).unwrap();
        assert_eq!(sq_h.storage(), &HostStorage::I32(vec![0, 1, 0, 1]));

        let pow_out = power(&a, &b).unwrap();
        let pow_h = host_array(&pow_out).unwrap();
        assert_eq!(pow_h.storage(), &HostStorage::I32(vec![1, 1, 0, 1]));

        let rem_out = remainder(&a, &b).unwrap();
        let rem_h = host_array(&rem_out).unwrap();
        assert_eq!(rem_h.storage(), &HostStorage::I32(vec![0, 0, 0, 0]));

        let fmod_out = fmod(&a, &b).unwrap();
        let fmod_h = host_array(&fmod_out).unwrap();
        assert_eq!(fmod_h.storage(), &HostStorage::I32(vec![0, 1, 0, 0]));

        let c1 = Arc::new(HostArray::from_vec_c64(vec![num_complex::Complex32::new(
            -0.5882836, -0.11578881,
        )])) as CoreIrValue;
        let c2 = Arc::new(HostArray::from_vec_c64(vec![num_complex::Complex32::new(
            -0.7944583, 0.35446978,
        )])) as CoreIrValue;
        let lae2_out = logaddexp2(&c1, &c2).unwrap();
        let lae2_h = host_array(&lae2_out).unwrap();
        let HostStorage::C64(lae2) = lae2_h.storage() else {
            panic!("expected c64")
        };
        assert!((lae2[0].re - 0.2931621).abs() < 1e-5, "re={}", lae2[0].re);
        assert!((lae2[0].im - 0.10241842).abs() < 1e-5, "im={}", lae2[0].im);
    }
}
