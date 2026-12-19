//! Ufunc wrappers from jax/_src/numpy/ufuncs.py.

use super::lax_numpy::{binary, host_array, shape_error, unary};
use crate::_src::abstract_arrays::dtype_config;
use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::{self, ArrayDType, DTypeInput};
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

unary_op!(
    negative => neg_p,
    abs => abs_p,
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
    floor => floor_p,
    ceil => ceil_p,
    sign => sign_p,
    reciprocal => reciprocal_p,
    logical_not => not_p,
);

binary_op!(
    add => add_p,
    subtract => sub_p,
    multiply => mul_p,
    divide => div_p,
    remainder => rem_p,
    true_divide => div_p,
    power => pow_p,
    maximum => max_p,
    minimum => min_p,
    equal => eq_p,
    not_equal => ne_p,
    less => lt_p,
    less_equal => le_p,
    greater => gt_p,
    greater_equal => ge_p,
    logical_and => and_p,
    logical_or => or_p,
);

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
    unary(lax::square_p(), x)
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

pub fn isnan(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    host_predicate(x, crate::_src::host_array::UnOp::IsNan)
}

pub fn isinf(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    host_predicate(x, crate::_src::host_array::UnOp::IsInf)
}

/// `jnp.deg2rad` / `jnp.radians`: convert angles from degrees to radians.
pub fn deg2rad(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let factor = super::array_creation::full(
        &[],
        crate::_src::host_array::HostScalar::F32(std::f32::consts::PI / 180.0),
    )?;
    multiply(x, &factor)
}

pub fn radians(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    deg2rad(x)
}

/// `jnp.rad2deg` / `jnp.degrees`: convert angles from radians to degrees.
pub fn rad2deg(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let factor = super::array_creation::full(
        &[],
        crate::_src::host_array::HostScalar::F32(180.0 / std::f32::consts::PI),
    )?;
    multiply(x, &factor)
}

pub fn degrees(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    rad2deg(x)
}

/// `jnp.hypot`: element-wise `sqrt(x^2 + y^2)`.
pub fn hypot(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let x2 = square(x)?;
    let y2 = square(y)?;
    let s = add(&x2, &y2)?;
    sqrt(&s)
}

/// `jnp.logaddexp2`: numerically stable `log2(2^x + 2^y)`.
pub fn logaddexp2(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let m = maximum(x, y)?;
    let dx = subtract(x, &m)?;
    let dy = subtract(y, &m)?;
    let sum_exp = add(&exp2(&dx)?, &exp2(&dy)?)?;
    add(&m, &log2(&sum_exp)?)
}

/// `jnp.absolute` / `jnp.fabs`: element-wise absolute value.
pub fn absolute(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    abs(x)
}

pub fn fabs(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    abs(x)
}

/// `jnp.log10`: base-10 logarithm (`log2(x) / log2(10)`).
pub fn log10(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let denom = super::array_creation::full(
        &[],
        crate::_src::host_array::HostScalar::F32(10.0_f32.log2()),
    )?;
    divide(&log2(x)?, &denom)
}

/// `jnp.logical_xor`: element-wise boolean XOR.
pub fn logical_xor(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let or_xy = logical_or(x, y)?;
    let and_xy = logical_and(x, y)?;
    logical_and(&or_xy, &logical_not(&and_xy)?)
}

/// `jnp.fmax` / `jnp.fmin` aliases delegating to `maximum` / `minimum`.
pub fn fmax(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    maximum(x, y)
}

pub fn fmin(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    minimum(x, y)
}

/// `jnp.isposinf`: element-wise `True` where `x == +inf`.
pub fn isposinf(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let zero = super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(0.0))?;
    logical_and(&isinf(x)?, &greater(x, &zero)?)
}

/// `jnp.isneginf`: element-wise `True` where `x == -inf`.
pub fn isneginf(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let zero = super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(0.0))?;
    logical_and(&isinf(x)?, &less(x, &zero)?)
}

/// `jnp.nan_to_num`: replace NaN with `nan`, +inf with `posinf`, -inf with `neginf`.
pub fn nan_to_num(
    x: &CoreIrValue,
    nan: f32,
    posinf: f32,
    neginf: f32,
) -> Result<CoreIrValue, CoreIrError> {
    let nan_v = super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(nan))?;
    let pos_v = super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(posinf))?;
    let neg_v = super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(neginf))?;
    let r = super::lax_numpy::where_(&isnan(x)?, &nan_v, x)?;
    let r = super::lax_numpy::where_(&isposinf(&r)?, &pos_v, &r)?;
    super::lax_numpy::where_(&isneginf(&r)?, &neg_v, &r)
}
