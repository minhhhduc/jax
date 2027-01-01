//! Ufunc wrappers from jax/_src/numpy/ufuncs.py.

use crate::_src::core::type_error;
use std::sync::Arc;

use super::lax_numpy::{
    binary, promotion_dtype_and_weak, scalar_const, scalar_f32, scalar_f64,
    scalar_i32_val, scalar_i64, shape, unary, value_dtype,
};
use crate::_src::abstract_arrays::dtype_config;
use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::{self, ArrayDType, DType, DTypeInput};
use crate::_src::lax::lax;
use crate::_src::literals::TypedInt;
use num_bigint::BigInt;

fn is_complex_dtype(dtype: DType) -> bool {
    dtype.kind() == dtypes::DTypeKind::ComplexFloating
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
    let (promotion_dtype, _) = promotion_dtype_and_weak(x)?;
    let target = dtypes::to_inexact_dtype(promotion_dtype);
    materialize_promotion(x, promotion_dtype, target)
}

/// `lax._convert_element_type(x, target)` at the jax.numpy promotion boundary.
///
/// `promote_dtypes*` builds `target` from the `dtype()` metadata of each
/// argument, while `_convert_element_type` receives the original operand
/// (`jax/_src/numpy/util.py:129-145`, `jax/_src/lax/lax.py:1908-1970`); both
/// dtypes must already equal `target` for the conversion to be skipped.
fn materialize_promotion(
    value: &CoreIrValue,
    promotion_dtype: DType,
    target: DType,
) -> Result<CoreIrValue, CoreIrError> {
    if promotion_dtype == target && value_dtype(value)? == target {
        Ok(Arc::clone(value))
    } else {
        super::lax_numpy::astype(value, target)
    }
}

/// `dtypes.lattice_result_type(x, y)` over both operands' promotion metadata.
fn promote_pair_dtypes(
    x: &CoreIrValue,
    y: &CoreIrValue,
) -> Result<(DType, DType, DType), CoreIrError> {
    let (x_dtype, x_weak) = promotion_dtype_and_weak(x)?;
    let (y_dtype, y_weak) = promotion_dtype_and_weak(y)?;
    let inputs = [
        DTypeInput::Array(ArrayDType {
            dtype: x_dtype,
            weak_type: x_weak,
        }),
        DTypeInput::Array(ArrayDType {
            dtype: y_dtype,
            weak_type: y_weak,
        }),
    ];
    let (promoted, _) = dtypes::lattice_builtin_result_type(&dtype_config(), &inputs)
        .map_err(|error| type_error(error.to_string()))?;
    Ok((x_dtype, y_dtype, promoted))
}

pub(super) fn promote_pair_inexact(
    x: &CoreIrValue,
    y: &CoreIrValue,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let (x_dtype, y_dtype, promoted) = promote_pair_dtypes(x, y)?;
    let target = dtypes::to_inexact_dtype(promoted);
    Ok((
        materialize_promotion(x, x_dtype, target)?,
        materialize_promotion(y, y_dtype, target)?,
    ))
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
    bitwise_and => and_p,
    bitwise_or => or_p,
    bitwise_xor => xor_p,
    left_shift => shift_left_p,
    right_shift => shift_right_arithmetic_p,
);

fn complex_ordering(
    x: &CoreIrValue,
    y: &CoreIrValue,
    real_op: &'static crate::_src::core::PrimitiveRef,
    imag_op: &'static crate::_src::core::PrimitiveRef,
) -> Result<CoreIrValue, CoreIrError> {
    let xr = real(x)?;
    let yr = real(y)?;
    let xi = imag(x)?;
    let yi = imag(y)?;
    let real_eq = binary(lax::eq_p(), &xr, &yr)?;
    let imag_cmp = binary(imag_op, &xi, &yi)?;
    let real_cmp = binary(real_op, &xr, &yr)?;
    super::lax_numpy::where_(&real_eq, &imag_cmp, &real_cmp)
}

macro_rules! comparison_op {
    ($($name:ident, $prim:ident, $real:ident, $imag:ident),* $(,)?) => {
        $(
            pub fn $name(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
                if is_complex_dtype(value_dtype(x)?) || is_complex_dtype(value_dtype(y)?) {
                    complex_ordering(x, y, lax::$real(), lax::$imag())
                } else {
                    binary(lax::$prim(), x, y)
                }
            }
        )*
    };
}

comparison_op!(
    less, lt_p, lt_p, lt_p,
    less_equal, le_p, le_p, le_p,
    greater, gt_p, gt_p, gt_p,
    greater_equal, ge_p, ge_p, ge_p,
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
    let (x_dt, y_dt, promoted) = promote_pair_dtypes(x, y)?;
    // `promote_dtypes_inexact` uses the lattice result directly; canonicalizing
    // it would downcast pre-existing float64 arrays under `jax_enable_x64=False`.
    let target = dtypes::to_inexact_dtype(promoted);
    if is_complex_dtype(x_dt) && !is_complex_dtype(y_dt) {
        let real_target = match target {
            DType::Complex64 => DType::Float32,
            DType::Complex128 => DType::Float64,
            dt => dt,
        };
        let lhs = materialize_promotion(x, x_dt, target)?;
        let rhs = materialize_promotion(y, y_dt, real_target)?;
        let re = binary(lax::div_p(), &unary(lax::real_p(), &lhs)?, &rhs)?;
        let im = binary(lax::div_p(), &unary(lax::imag_p(), &lhs)?, &rhs)?;
        return lax::complex(&re, &im);
    }
    let lhs = materialize_promotion(x, x_dt, target)?;
    let rhs = materialize_promotion(y, y_dt, target)?;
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
    match dtype {
        DType::Bool => scalar_const(val != 0.0, || Arc::new(val != 0.0) as CoreIrValue),
        DType::Float64 => scalar_f64(val),
        DType::Float32 => scalar_f32(val as f32),
        DType::Float16 | DType::Bfloat16 => super::lax_numpy::astype(&scalar_f32(val as f32)?, dtype),
        DType::Int64 => scalar_i64(val as i64),
        DType::Int32 => scalar_i32_val(val as i32),
        DType::Int16 => {
            let v = val as i16;
            scalar_const(v, || {
                Arc::new(TypedInt::new(BigInt::from(v), DType::Int16)) as CoreIrValue
            })
        }
        DType::Int8 => {
            let v = val as i8;
            scalar_const(v, || {
                Arc::new(TypedInt::new(BigInt::from(v), DType::Int8)) as CoreIrValue
            })
        }
        // Unsigned scalars wrap like numpy (`-1` -> 255 for uint8), so negative literals keep
        // their two's-complement pattern instead of saturating to zero.
        DType::Uint64 => {
            let v = (val as i128).rem_euclid(1i128 << 64) as u64;
            scalar_const(v, || {
                Arc::new(TypedInt::new(BigInt::from(v), DType::Uint64)) as CoreIrValue
            })
        }
        DType::Uint32 => {
            let v = (val as i128).rem_euclid(1i128 << 32) as u32;
            scalar_const(v, || {
                Arc::new(TypedInt::new(BigInt::from(v), DType::Uint32)) as CoreIrValue
            })
        }
        DType::Uint16 => {
            let v = (val as i128).rem_euclid(1i128 << 16) as u16;
            scalar_const(v, || {
                Arc::new(TypedInt::new(BigInt::from(v), DType::Uint16)) as CoreIrValue
            })
        }
        DType::Uint8 => {
            let v = (val as i128).rem_euclid(1i128 << 8) as u8;
            scalar_const(v, || {
                Arc::new(TypedInt::new(BigInt::from(v), DType::Uint8)) as CoreIrValue
            })
        }
        _ => scalar_f32(val as f32),
    }
}

fn broadcast_pair(
    x: &CoreIrValue,
    y: &CoreIrValue,
) -> Result<(CoreIrValue, CoreIrValue, Vec<usize>), CoreIrError> {
    let sx = shape(x)?;
    let sy = shape(y)?;
    let target = super::lax_numpy::broadcast_shapes(&[&sx, &sy])?;
    let bcast = |v: &CoreIrValue, s: &[usize]| -> Result<CoreIrValue, CoreIrError> {
        if s == target {
            Ok(Arc::clone(v))
        } else {
            let dims: Vec<usize> = (target.len() - s.len()..target.len()).collect();
            lax::broadcast_in_dim(v, &target, &dims)
        }
    };
    Ok((bcast(x, &sx)?, bcast(y, &sy)?, target))
}

fn scalar_bcast_ufunc(
    dt: DType,
    shape: &[usize],
    value: f64,
) -> Result<CoreIrValue, CoreIrError> {
    let s = if dt == DType::Float64 {
        scalar_f64(value)?
    } else {
        scalar_f32(value as f32)?
    };
    if shape.is_empty() {
        Ok(s)
    } else {
        lax::broadcast_in_dim(&s, shape, &[])
    }
}

/// `jnp.logaddexp`: `jax/_src/numpy/ufuncs.py:2827-2828` (`lax_other.logaddexp`).
pub fn logaddexp(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let (lhs, rhs) = promote_pair_inexact(x, y)?;
    let (lhs, rhs, _) = broadcast_pair(&lhs, &rhs)?;
    crate::_src::lax::other::logaddexp(&lhs, &rhs)
}

pub fn square(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let x = promote_to_numeric(x)?;
    unary(lax::square_p(), &x)
}

pub fn positive(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    Ok(x.clone())
}

/// `jnp.isfinite`: `jax/_src/numpy/ufuncs.py:3731-3738`. Real floating inputs use
/// `lax.is_finite`; complex inputs combine the real/imag checks with `lax.bitwise_and`;
/// every other dtype returns `lax.full_like(x, True, dtype=bool)` without touching
/// `stablehlo.is_finite`, which has no integer/bool representation.
pub fn isfinite(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dtype = value_dtype(x)?;
    if dtypes::issubdtype(dtype, dtypes::DTypeKind::RealFloating) {
        unary(lax::is_finite_p(), x)
    } else if dtypes::issubdtype(dtype, dtypes::DTypeKind::ComplexFloating) {
        let re_finite = unary(lax::is_finite_p(), &unary(lax::real_p(), x)?)?;
        let im_finite = unary(lax::is_finite_p(), &unary(lax::imag_p(), x)?)?;
        binary(lax::and_p(), &re_finite, &im_finite)
    } else {
        // `lax.full_like(x, True, dtype=bool)`: broadcast the bool scalar to x's shape.
        lax::broadcast_in_dim(&super::lax_numpy::asarray(true)?, &shape(x)?, &[])
    }
}

/// `jnp.isnan`: `lax.ne(x, x)` matching `jax/_src/numpy/ufuncs.py:3909`.
pub fn isnan(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    super::lax_numpy::binary(lax::ne_p(), x, x)
}

/// `jnp.isinf`: matches `jax/_src/numpy/ufuncs.py:3772-3786`.
pub fn isinf(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dtype = super::lax_numpy::value_dtype(x)?;
    if matches!(dtype, dtypes::DType::Float32 | dtypes::DType::Float64) {
        let inf = float_scalar_for(x, f64::INFINITY)?;
        super::lax_numpy::binary(lax::eq_p(), &abs(x)?, &inf)
    } else if is_complex_dtype(dtype) {
        let re = unary(lax::real_p(), x)?;
        let im = unary(lax::imag_p(), x)?;
        let inf = float_scalar_for(&re, f64::INFINITY)?;
        let re_inf = super::lax_numpy::binary(lax::eq_p(), &abs(&re)?, &inf)?;
        let im_inf = super::lax_numpy::binary(lax::eq_p(), &abs(&im)?, &inf)?;
        super::lax_numpy::binary(lax::or_p(), &re_inf, &im_inf)
    } else {
        let shape = super::lax_numpy::shape(x)?;
        super::array_creation::full(&shape, false)
    }
}

fn float_scalar_for(x: &CoreIrValue, value: f64) -> Result<CoreIrValue, CoreIrError> {
    if super::lax_numpy::value_dtype(x)? == dtypes::DType::Float64 {
        scalar_f64(value)
    } else {
        scalar_f32(value as f32)
    }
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

/// `jnp.hypot`: element-wise `sqrt(x^2 + y^2)` (`jax/_src/lax/lax.py:5474-5513`).
pub fn hypot(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dt_x = value_dtype(x)?;
    let dt_y = value_dtype(y)?;
    if is_complex_dtype(dt_x) || is_complex_dtype(dt_y) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "jnp.hypot is not well defined for complex-valued inputs. Please convert to real values first, such as by using abs(x)",
        )));
    }
    // `hypot` promotes with `to_inexact_dtype`, so int64/uint64 widen to float64.
    let dtype = dtypes::to_inexact_dtype(dt_x.max(dt_y));
    let x1 = if dt_x == dtype { Arc::clone(x) } else { super::lax_numpy::astype(x, dtype)? };
    let x2 = if dt_y == dtype { Arc::clone(y) } else { super::lax_numpy::astype(y, dtype)? };
    let (x1, x2, shape) = broadcast_pair(&x1, &x2)?;
    let a1 = lax::abs(&x1)?;
    let a2 = lax::abs(&x2)?;
    let m = lax::max(&a1, &a2)?;
    let (k, e_hi) = if dtype == DType::Float64 {
        (537_i32, 511_i32)
    } else {
        (75_i32, 63_i32)
    };
    let hi = lax::ge(&m, &scalar_bcast_ufunc(dtype, &shape, 2.0_f64.powi(e_hi))?)?;
    let lo = lax::le(&m, &scalar_bcast_ufunc(dtype, &shape, 2.0_f64.powi(e_hi - k))?)?;
    let s_down = scalar_bcast_ufunc(dtype, &shape, 2.0_f64.powi(-k))?;
    let s_up = scalar_bcast_ufunc(dtype, &shape, 2.0_f64.powi(k))?;
    let one = scalar_bcast_ufunc(dtype, &shape, 1.0)?;
    let inv_scale = lax::select(&hi, &s_up, &lax::select(&lo, &s_down, &one)?)?;
    let scale = lax::select(&hi, &s_down, &lax::select(&lo, &s_up, &one)?)?;
    let y1 = lax::mul(&x1, &scale)?;
    let y2 = lax::mul(&x2, &scale)?;
    let r_scaled = lax::sqrt(&lax::add(&lax::square(&y1)?, &lax::square(&y2)?)?)?;
    let r = lax::mul(&r_scaled, &inv_scale)?;
    let inf = scalar_bcast_ufunc(dtype, &shape, f64::INFINITY)?;
    let any_inf = lax::bitwise_or(&lax::eq(&a1, &inf)?, &lax::eq(&a2, &inf)?)?;
    lax::select(&any_inf, &inf, &r)
}

/// `jnp.logaddexp2`: `jax/_src/numpy/ufuncs.py:2858-2859` (`lax_other.logaddexp2`).
pub fn logaddexp2(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let (lhs, rhs) = promote_pair_inexact(x, y)?;
    let (lhs, rhs, _) = broadcast_pair(&lhs, &rhs)?;
    crate::_src::lax::other::logaddexp2(&lhs, &rhs)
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

/// `jnp.fmax`: element-wise maximum ignoring NaNs (`jax/_src/numpy/lax_numpy.py:320-321`).
pub fn fmax(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let mask = logical_or(&greater(x, y)?, &isnan(y)?)?;
    super::lax_numpy::where_(&mask, x, y)
}

/// `jnp.fmin`: element-wise minimum ignoring NaNs (`jax/_src/numpy/lax_numpy.py`).
pub fn fmin(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let mask = logical_or(&less(x, y)?, &isnan(y)?)?;
    super::lax_numpy::where_(&mask, x, y)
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
    // Python's `floor_divide`: promote_args_numeric (bool becomes the default int), then
    // `lax.div` (truncating, all-ones on a zero divisor) adjusted down by one when the signs
    // differ and a remainder exists. Unsigned integers skip the adjustment.
    if is_complex_dtype(value_dtype(x)?) || is_complex_dtype(value_dtype(y)?) {
        return Err(type_error(
            "floor_divide does not support complex-valued inputs",
        ));
    }
    let _cfg = dtype_config();
    let bool_pair = value_dtype(x)? == dtypes::DType::Bool && value_dtype(y)? == dtypes::DType::Bool;
    let (lhs, rhs) = if bool_pair {
        // `promote_args_numeric` turns a bool pair into int32 (not the x64 default int).
        let int_dtype = dtypes::to_numeric_dtype(dtypes::DType::Bool);
        (
            super::lax_numpy::astype(x, int_dtype)?,
            super::lax_numpy::astype(y, int_dtype)?,
        )
    } else {
        (
            CoreIrValue::clone(x),
            CoreIrValue::clone(y),
        )
    };
    let dtype = value_dtype(&lhs)?;
    match dtype.kind() {
        dtypes::DTypeKind::UnsignedInteger => {
            binary(crate::_src::lax::lax::div_p(), &lhs, &rhs)
        }
        dtypes::DTypeKind::SignedInteger => {
            let quotient = binary(crate::_src::lax::lax::div_p(), &lhs, &rhs)?;
            let signs_differ = binary(
                crate::_src::lax::lax::ne_p(),
                &unary(crate::_src::lax::lax::sign_p(), &lhs)?,
                &unary(crate::_src::lax::lax::sign_p(), &rhs)?,
            )?;
            let remainder = binary(crate::_src::lax::lax::rem_p(), &lhs, &rhs)?;
            let zero = scalar_of_dtype(dtype, 0.0)?;
            let has_remainder =
                binary(crate::_src::lax::lax::ne_p(), &remainder, &zero)?;
            let adjust = logical_and(&signs_differ, &has_remainder)?;
            let one = scalar_of_dtype(dtype, 1.0)?;
            let lowered = binary(crate::_src::lax::lax::sub_p(), &quotient, &one)?;
            super::lax_numpy::where_(&adjust, &lowered, &quotient)
        }
        _ => floor(&divide(&lhs, &rhs)?),
    }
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
    let (raw_target, _weak) = dtypes::lattice_builtin_result_type(&cfg, &inputs)
        .map_err(|e| type_error(e.to_string()))?;
    let is_bool_pair = raw_target == DType::Bool;
    // Upstream `promote_args_numeric` converts to the lattice result dtype and
    // never canonicalizes a pre-existing array dtype, so an explicit float64
    // operand stays float64 even when x64 promotion is disabled.
    let target = to_numeric_dtype(raw_target);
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

/// `jnp.ldexp`: return `x1 * 2**x2`, element-wise (`jax/_src/numpy/ufuncs.py:3046-3204`).
pub fn ldexp(x1: &CoreIrValue, x2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dt1 = value_dtype(x1)?;
    let dt2 = value_dtype(x2)?;
    let is_int_or_bool = |dt: DType| {
        matches!(
            dt.kind(),
            dtypes::DTypeKind::Bool
                | dtypes::DTypeKind::SignedInteger
                | dtypes::DTypeKind::UnsignedInteger
        )
    };
    if is_complex_dtype(dt1) || !is_int_or_bool(dt2) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "ldexp not supported for input types (dtype('{}'), dtype('{}'))",
                dt1, dt2
            ),
        )));
    }
    let dtype = if dt1 == DType::Float64 || dt2 == DType::Float64 {
        DType::Float64
    } else {
        DType::Float32
    };
    let x1_c = if dt1 == dtype {
        Arc::clone(x1)
    } else {
        super::lax_numpy::astype(x1, dtype)?
    };
    let x2_c = if dt2 == DType::Bool {
        super::lax_numpy::astype(x2, DType::Int32)?
    } else {
        Arc::clone(x2)
    };
    let (x1_b, x2_b, shape) = broadcast_pair(&x1_c, &x2_c)?;

    let (uint_dt, nexp, nmant, bits): (DType, u32, u32, u32) = if dtype == DType::Float64 {
        (DType::Uint64, 11, 52, 64)
    } else {
        (DType::Uint32, 8, 23, 32)
    };
    let uconst = |v: u64| -> Result<CoreIrValue, CoreIrError> {
        let s = match uint_dt {
            DType::Uint64 => scalar_const(v, || {
                Arc::new(TypedInt::new(BigInt::from(v), DType::Uint64)) as CoreIrValue
            })?,
            _ => {
                let u = v as u32;
                scalar_const(u, || {
                    Arc::new(TypedInt::new(BigInt::from(u), DType::Uint32)) as CoreIrValue
                })?
            }
        };
        if shape.is_empty() {
            Ok(s)
        } else {
            lax::broadcast_in_dim(&s, &shape, &[])
        }
    };
    let i32const = |v: i32| -> Result<CoreIrValue, CoreIrError> {
        let s = scalar_i32_val(v)?;
        if shape.is_empty() {
            Ok(s)
        } else {
            lax::broadcast_in_dim(&s, &shape, &[])
        }
    };
    let bitcast = |v: &CoreIrValue, target: DType| -> Result<CoreIrValue, CoreIrError> {
        super::lax_numpy::apply(
            lax::bitcast_convert_type_p(),
            std::slice::from_ref(v),
            lax::host_params(vec![("new_dtype", Arc::new(target) as CoreIrValue)]),
        )
    };

    let u = bitcast(&x1_b, uint_dt)?;
    let exp_mask_val: u64 = (1_u64 << nexp) - 1;
    let mant_mask_val: u64 = (1_u64 << nmant) - 1;
    let sign_mask_val: u64 = 1_u64 << (bits - 1);
    let exp_mask = uconst(exp_mask_val)?;
    let mant_mask = uconst(mant_mask_val)?;
    let sign_mask = uconst(sign_mask_val)?;
    let nmant_u = uconst(nmant as u64)?;

    let sign = lax::bitwise_and(&u, &sign_mask)?;
    let exp = lax::bitwise_and(&lax::shift_right_logical(&u, &nmant_u)?, &exp_mask)?;
    let mant = lax::bitwise_and(&u, &mant_mask)?;

    let is_zero_or_sub = lax::eq(&exp, &uconst(0)?)?;
    let is_inf_or_nan = lax::eq(&exp, &exp_mask)?;

    let max_shift: i64 = 1_i64 << (nexp + 1);
    let n_dt = value_dtype(&x2_b)?;
    let is_signed = matches!(n_dt.kind(), dtypes::DTypeKind::SignedInteger);
    let n_widen = match n_dt {
        DType::Int8 | DType::Int16 => super::lax_numpy::astype(&x2_b, DType::Int32)?,
        DType::Uint8 | DType::Uint16 => super::lax_numpy::astype(&x2_b, DType::Uint32)?,
        _ => x2_b,
    };
    let nw_dt = value_dtype(&n_widen)?;
    let n_const = |val: i64| -> Result<CoreIrValue, CoreIrError> {
        let s = match nw_dt {
            DType::Int64 => scalar_i64(val)?,
            DType::Uint64 => {
                let u = val as u64;
                scalar_const(u, || {
                    Arc::new(TypedInt::new(BigInt::from(u), DType::Uint64)) as CoreIrValue
                })?
            }
            DType::Uint32 => {
                let u = val as u32;
                scalar_const(u, || {
                    Arc::new(TypedInt::new(BigInt::from(u), DType::Uint32)) as CoreIrValue
                })?
            }
            _ => scalar_i32_val(val as i32)?,
        };
        if shape.is_empty() {
            Ok(s)
        } else {
            lax::broadcast_in_dim(&s, &shape, &[])
        }
    };
    let low = n_const(if is_signed { -max_shift } else { 0 })?;
    let high = n_const(max_shift)?;
    let n_i32 = lax::convert_element_type(&lax::clamp(&low, &n_widen, &high)?, DType::Int32)?;
    let new_exp = lax::add(&lax::convert_element_type(&exp, DType::Int32)?, &n_i32)?;

    let inf_bits = lax::bitwise_or(&sign, &lax::shift_left(&exp_mask, &nmant_u)?)?;
    let norm_exp_bits = lax::shift_left(&lax::convert_element_type(&new_exp, uint_dt)?, &nmant_u)?;
    let norm_bits = lax::bitwise_or(&lax::bitwise_or(&sign, &norm_exp_bits)?, &mant)?;

    let res_bits = lax::select(
        &lax::le(&new_exp, &i32const(0)?)?,
        &sign,
        &lax::select(&lax::ge(&new_exp, &i32const(exp_mask_val as i32)?)?, &inf_bits, &norm_bits)?,
    )?;
    let out_bits = lax::select(&is_inf_or_nan, &u, &lax::select(&is_zero_or_sub, &sign, &res_bits)?)?;
    bitcast(&out_bits, dtype)
}

/// `jnp.rint`: round elements to nearest even integer (`jax/_src/numpy/ufuncs.py:2455-2461`).
pub fn rint(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dt = value_dtype(x)?;
    if matches!(
        dt.kind(),
        dtypes::DTypeKind::Bool
            | dtypes::DTypeKind::SignedInteger
            | dtypes::DTypeKind::UnsignedInteger
    ) {
        return promote_to_inexact(x);
    }
    if is_complex_dtype(dt) {
        let re = rint(&real(x)?)?;
        let im = rint(&imag(x)?)?;
        return lax::complex(&re, &im);
    }
    lax::round_with_method(x, lax::RoundingMethod::ToNearestEven)
}

/// `jnp.bitwise_not` / `jnp.bitwise_invert`: aliases for `invert`.
pub fn bitwise_not(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    invert(x)
}

pub fn bitwise_invert(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    invert(x)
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
    use super::super::lax_numpy::{device_put_core, device_to_ndarray};
    use super::*;
    use ndarray::ArrayView1;

    #[test]
    fn fmax_fmin_floor_divide_ldexp_and_f64_precision() {
        let a = device_put_core(ArrayView1::from(&[f32::NAN, 1.0, f32::NAN][..]).into_dyn()).unwrap();
        let b = device_put_core(ArrayView1::from(&[1.0, f32::NAN, f32::NAN][..]).into_dyn()).unwrap();
        let mx_out = fmax(&a, &b).unwrap();
        let mx: Vec<f32> = device_to_ndarray::<f32>(&mx_out)
            .unwrap()
            .iter()
            .copied()
            .collect();
        let mn_out = fmin(&a, &b).unwrap();
        let mn: Vec<f32> = device_to_ndarray::<f32>(&mn_out)
            .unwrap()
            .iter()
            .copied()
            .collect();
        assert_eq!(mx[0], 1.0);
        assert_eq!(mx[1], 1.0);
        assert!(mx[2].is_nan());
        assert_eq!(mn[0], 1.0);
        assert_eq!(mn[1], 1.0);
        assert!(mn[2].is_nan());

        let i1 = device_put_core(ArrayView1::from(&[-3_i32, 3, -4][..]).into_dyn()).unwrap();
        let i2 = device_put_core(ArrayView1::from(&[2_i32, -2, 2][..]).into_dyn()).unwrap();
        let fd_out = floor_divide(&i1, &i2).unwrap();
        let fd: Vec<i32> = device_to_ndarray::<i32>(&fd_out)
            .unwrap()
            .iter()
            .copied()
            .collect();
        assert_eq!(fd, vec![-2, -2, -2]);

        let lx = device_put_core(ArrayView1::from(&[0.0_f64, 1e-300][..]).into_dyn()).unwrap();
        let le = device_put_core(ArrayView1::from(&[1000_i32, 1000][..]).into_dyn()).unwrap();
        let ld_out = ldexp(&lx, &le).unwrap();
        let ld: Vec<f64> = device_to_ndarray::<f64>(&ld_out)
            .unwrap()
            .iter()
            .copied()
            .collect();
        assert_eq!(ld[0], 0.0);
        assert!((ld[1] - 1e-300 * 2.0_f64.powi(512) * 2.0_f64.powi(488)).abs() < 1e-12);

        let deg = device_put_core(ArrayView1::from(&[180.0_f64][..]).into_dyn()).unwrap();
        let rad_out = deg2rad(&deg).unwrap();
        let rad: Vec<f64> = device_to_ndarray::<f64>(&rad_out)
            .unwrap()
            .iter()
            .copied()
            .collect();
        assert!((rad[0] - std::f64::consts::PI).abs() < 1e-15);
    }

    #[test]
    fn bool_numeric_promotion_and_complex_logaddexp2() {
        let a = device_put_core(ArrayView1::from(&[false, true, false, true][..]).into_dyn()).unwrap();
        let b = device_put_core(ArrayView1::from(&[false, false, true, true][..]).into_dyn()).unwrap();

        let sq_out = square(&a).unwrap();
        let sq: Vec<i32> = device_to_ndarray::<i32>(&sq_out)
            .unwrap()
            .iter()
            .copied()
            .collect();
        assert_eq!(sq, vec![0, 1, 0, 1]);

        let pow_out = power(&a, &b).unwrap();
        let pw: Vec<i32> = device_to_ndarray::<i32>(&pow_out)
            .unwrap()
            .iter()
            .copied()
            .collect();
        assert_eq!(pw, vec![1, 1, 0, 1]);

        let rem_out = remainder(&a, &b).unwrap();
        let rm: Vec<i32> = device_to_ndarray::<i32>(&rem_out)
            .unwrap()
            .iter()
            .copied()
            .collect();
        assert_eq!(rm, vec![0, 0, 0, 0]);

        let fmod_out = fmod(&a, &b).unwrap();
        let fm: Vec<i32> = device_to_ndarray::<i32>(&fmod_out)
            .unwrap()
            .iter()
            .copied()
            .collect();
        assert_eq!(fm, vec![0, 1, 0, 0]);

        let c1_data = [num_complex::Complex32::new(-0.5882836, -0.11578881)];
        let c1 = device_put_core(ArrayView1::from(&c1_data[..]).into_dyn()).unwrap();
        let c2_data = [num_complex::Complex32::new(-0.7944583, 0.35446978)];
        let c2 = device_put_core(ArrayView1::from(&c2_data[..]).into_dyn()).unwrap();
        let lae2_out = logaddexp2(&c1, &c2).unwrap();
        let lae2: Vec<num_complex::Complex32> = device_to_ndarray::<num_complex::Complex32>(&lae2_out)
            .unwrap()
            .iter()
            .copied()
            .collect();
        assert!((lae2[0].re - 0.2931621).abs() < 1e-5, "re={}", lae2[0].re);
        assert!((lae2[0].im - 0.10241842).abs() < 1e-5, "im={}", lae2[0].im);
    }
}
