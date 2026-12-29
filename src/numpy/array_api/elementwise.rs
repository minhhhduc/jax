use std::borrow::Borrow;
use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::dtypes::DType;
use crate::_src::numpy::{array_creation, lax_numpy as core, tensor_contractions, ufuncs};
use crate::Array;
use crate::array::or_panic;

use super::operands::{NumpyOperand, binary_result};

macro_rules! try_binary {
    ($try_name:ident, $op:path) => {
        pub fn $try_name(
            a: impl Borrow<Array>,
            b: impl Borrow<Array>,
        ) -> Result<Array, CoreIrError> {
            a.borrow().try_binary(b.borrow(), $op)
        }
    };
}

macro_rules! borrowed_binary {
    ($name:ident, $try_name:ident) => {
        borrowed_binary!($name, $try_name, ufuncs);
    };
    ($name:ident, $try_name:ident, $module:ident) => {
        pub fn $name<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
            a: &A,
            b: &B,
        ) -> A::Output {
            A::finish(binary_result(a, b, $module::$name, false))
        }
        try_binary!($try_name, $module::$name);
    };
}
borrowed_binary!(add, try_add);
borrowed_binary!(subtract, try_subtract);
borrowed_binary!(multiply, try_multiply);
borrowed_binary!(mod_, try_mod_);
borrowed_binary!(bitwise_and, try_bitwise_and);
borrowed_binary!(bitwise_or, try_bitwise_or);
borrowed_binary!(bitwise_xor, try_bitwise_xor);
borrowed_binary!(left_shift, try_left_shift);
borrowed_binary!(right_shift, try_right_shift);
borrowed_binary!(vdot, try_vdot, tensor_contractions);
borrowed_binary!(inner, try_inner, tensor_contractions);
borrowed_binary!(outer, try_outer, tensor_contractions);
pub fn divide<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(a: &A, b: &B) -> A::Output {
    A::finish(binary_result(a, b, ufuncs::divide, true))
}
pub fn try_divide(a: impl Borrow<Array>, b: impl Borrow<Array>) -> Result<Array, CoreIrError> {
    a.borrow().try_div(b.borrow())
}

macro_rules! binary {
    ($name:ident, $try_name:ident, $module:ident) => {
        pub fn $name<A: NumpyOperand, B: NumpyOperand>(a: A, b: B) -> A::Output {
            A::finish(binary_result(&a, &b, $module::$name, false))
        }
        try_binary!($try_name, $module::$name);
    };
}
binary!(maximum, try_maximum, ufuncs);
binary!(minimum, try_minimum, ufuncs);
binary!(matmul, try_matmul, tensor_contractions);
binary!(dot, try_dot, tensor_contractions);
binary!(power, try_power, ufuncs);
binary!(equal, try_equal, ufuncs);
binary!(not_equal, try_not_equal, ufuncs);
binary!(less, try_less, ufuncs);
binary!(less_equal, try_less_equal, ufuncs);
binary!(greater, try_greater, ufuncs);
binary!(greater_equal, try_greater_equal, ufuncs);
binary!(logical_and, try_logical_and, ufuncs);
binary!(logical_or, try_logical_or, ufuncs);
binary!(logical_xor, try_logical_xor, ufuncs);
binary!(fmax, try_fmax, ufuncs);
binary!(fmin, try_fmin, ufuncs);
binary!(floor_divide, try_floor_divide, ufuncs);
binary!(remainder, try_remainder, ufuncs);
binary!(fmod, try_fmod, ufuncs);
binary!(logaddexp, try_logaddexp, ufuncs);
binary!(logaddexp2, try_logaddexp2, ufuncs);
binary!(hypot, try_hypot, ufuncs);
binary!(arctan2, try_arctan2, ufuncs);

fn unary_result(
    a: &Array,
    operation: fn(&CoreIrValue) -> Result<CoreIrValue, CoreIrError>,
    inexact: bool,
) -> Result<Array, CoreIrError> {
    // Python promotes per operand dtype (`to_inexact_dtype`: int8/16/32 -> f32,
    // int64/uint64 -> f64), not to the default float dtype; using the latter made
    // `exp(int8)` return f64 once x64 was enabled.
    let a = if inexact && !crate::_src::dtypes::is_inexact(a.dtype()) {
        let cfg = crate::_src::abstract_arrays::dtype_config();
        a.cast(crate::_src::dtypes::canonicalize_dtype(
            &cfg,
            crate::_src::dtypes::to_inexact_dtype(a.dtype()),
        ))?
    } else {
        a.clone()
    };
    Array::from_core(operation(&a.to_core()?)?)
}

macro_rules! unary {
    ($name:ident, $try_name:ident, $inexact:expr) => {
        pub fn $name<A: NumpyOperand>(a: A) -> A::Output {
            A::finish((|| {
                let value = a.core_value()?;
                if A::PUBLIC {
                    unary_result(&Array::from_core(value)?, ufuncs::$name, $inexact)?.to_core()
                } else {
                    ufuncs::$name(&value)
                }
            })())
        }
        pub fn $try_name(a: impl Borrow<Array>) -> Result<Array, CoreIrError> {
            unary_result(a.borrow(), ufuncs::$name, $inexact)
        }
    };
}
macro_rules! borrowed_unary {
    ($name:ident, $try_name:ident, $inexact:expr) => {
        pub fn $name<A: NumpyOperand + ?Sized>(a: &A) -> A::Output {
            A::finish((|| {
                let value = a.core_value()?;
                if A::PUBLIC {
                    unary_result(&Array::from_core(value)?, ufuncs::$name, $inexact)?.to_core()
                } else {
                    ufuncs::$name(&value)
                }
            })())
        }
        pub fn $try_name(a: impl Borrow<Array>) -> Result<Array, CoreIrError> {
            unary_result(a.borrow(), ufuncs::$name, $inexact)
        }
    };
}
borrowed_unary!(log10, try_log10, true);
borrowed_unary!(invert, try_invert, false);
borrowed_unary!(rint, try_rint, true);
borrowed_unary!(isnan, try_isnan, false);
borrowed_unary!(isinf, try_isinf, false);
borrowed_unary!(isfinite, try_isfinite, false);

pub fn negative<A: NumpyOperand + ?Sized>(a: &A) -> A::Output {
    A::finish(a.core_value().and_then(|a| ufuncs::negative(&a)))
}
pub fn try_negative(a: impl Borrow<Array>) -> Result<Array, CoreIrError> {
    a.borrow().try_neg()
}
unary!(exp, try_exp, true);
unary!(log, try_log, true);
unary!(sin, try_sin, true);
unary!(cos, try_cos, true);
unary!(sqrt, try_sqrt, true);
unary!(abs, try_abs, false);
unary!(tan, try_tan, true);
unary!(arcsin, try_arcsin, true);
unary!(arccos, try_arccos, true);
unary!(arctan, try_arctan, true);
unary!(sinh, try_sinh, true);
unary!(cosh, try_cosh, true);
unary!(tanh, try_tanh, true);
unary!(exp2, try_exp2, true);
unary!(expm1, try_expm1, true);
unary!(log1p, try_log1p, true);
unary!(log2, try_log2, true);
unary!(cbrt, try_cbrt, true);
unary!(reciprocal, try_reciprocal, true);
unary!(arcsinh, try_arcsinh, true);
unary!(arccosh, try_arccosh, true);
unary!(arctanh, try_arctanh, true);
unary!(floor, try_floor, false);
unary!(ceil, try_ceil, false);
unary!(sign, try_sign, false);
unary!(square, try_square, false);
unary!(logical_not, try_logical_not, false);

pub fn try_sum(a: impl Borrow<Array>) -> Result<Array, CoreIrError> {
    let a = a.borrow();
    let axes: Vec<_> = (0..a.ndim()).collect();
    let dtype = match a.dtype() {
        DType::Bool | DType::Int1 | DType::Int2 | DType::Int4 | DType::Int8 | DType::Int16 => {
            crate::_src::dtypes::default_int_dtype(&crate::_src::abstract_arrays::dtype_config())
        }
        DType::Uint1 | DType::Uint2 | DType::Uint4 | DType::Uint8 | DType::Uint16 => {
            if crate::_src::abstract_arrays::dtype_config().enable_x64 {
                DType::Uint64
            } else {
                DType::Uint32
            }
        }
        dtype => dtype,
    };
    let input = a.to_core()?;
    let input = if dtype == a.dtype() {
        input
    } else {
        core::astype(&input, dtype)?
    };
    Array::from_core(crate::_src::lax::lax::reduce_sum(&input, &axes)?)
}
pub fn sum(a: impl Borrow<Array>) -> Array {
    or_panic(try_sum(a))
}
pub fn try_mean(a: impl Borrow<Array>) -> Result<Array, CoreIrError> {
    let a = a.borrow();
    let input = if matches!(
        a.dtype().kind(),
        crate::_src::dtypes::DTypeKind::SignedInteger
            | crate::_src::dtypes::DTypeKind::UnsignedInteger
            | crate::_src::dtypes::DTypeKind::Bool
    ) {
        Array::from_core(core::astype(
            &a.to_core()?,
            crate::_src::dtypes::default_float_dtype(&crate::_src::abstract_arrays::dtype_config()),
        )?)?
    } else {
        a.clone()
    };
    let total = try_sum(&input)?;
    let count = core::astype(&core::asarray(a.size() as f64)?, total.dtype())?;
    Array::from_core(ufuncs::divide(&total.to_core()?, &count)?)
}
pub fn mean(a: impl Borrow<Array>) -> Array {
    or_panic(try_mean(a))
}

pub fn try_reshape(a: impl Borrow<Array>, shape: &[isize]) -> Result<Array, CoreIrError> {
    let a = a.borrow();
    let mut shape = shape.to_vec();
    let mut inferred = None;
    let mut known = 1usize;
    for (index, &dim) in shape.iter().enumerate() {
        if dim == -1 {
            if inferred.replace(index).is_some() {
                return Err(core::shape_error("can only specify one unknown dimension"));
            }
        } else if dim < 0 {
            return Err(core::shape_error(format!(
                "negative dimensions are not allowed: {shape:?}"
            )));
        } else {
            known = known
                .checked_mul(dim as usize)
                .ok_or_else(|| core::shape_error("array size overflow"))?;
        }
    }
    if let Some(index) = inferred {
        if known == 0 || !a.size().is_multiple_of(known) {
            return Err(core::shape_error(format!(
                "cannot reshape array of size {} into shape {shape:?}",
                a.size()
            )));
        }
        shape[index] = isize::try_from(a.size() / known)
            .map_err(|_| core::shape_error("array size overflow"))?;
    } else if known != a.size() {
        return Err(core::shape_error(format!(
            "cannot reshape array of size {} into shape {shape:?}",
            a.size()
        )));
    }
    Array::from_core(core::reshape(&a.to_core()?, &shape)?)
}
pub fn reshape<A: NumpyOperand>(a: A, shape: &[isize]) -> A::Output {
    A::finish((|| {
        let value = a.core_value()?;
        if A::PUBLIC {
            try_reshape(Array::from_core(value)?, shape)?.to_core()
        } else {
            core::reshape(&value, shape)
        }
    })())
}
pub fn try_transpose(a: impl Borrow<Array>, axes: Option<&[isize]>) -> Result<Array, CoreIrError> {
    Array::from_core(core::transpose(&a.borrow().to_core()?, axes)?)
}
pub fn transpose<A: NumpyOperand>(a: A, axes: Option<&[isize]>) -> A::Output {
    A::finish(a.core_value().and_then(|a| core::transpose(&a, axes)))
}
pub fn try_where_(
    condition: impl Borrow<Array>,
    x: impl Borrow<Array>,
    y: impl Borrow<Array>,
) -> Result<Array, CoreIrError> {
    let dtype = x.borrow().binary_dtype(y.borrow())?;
    let condition = condition.borrow().cast(DType::Bool)?;
    let x = x.borrow().cast(dtype)?;
    let y = y.borrow().cast(dtype)?;
    let shape = core::broadcast_shapes(&[condition.shape(), x.shape(), y.shape()])?;
    Array::from_core(core::where_(
        &core::broadcast_to(&condition.to_core()?, &shape)?,
        &core::broadcast_to(&x.to_core()?, &shape)?,
        &core::broadcast_to(&y.to_core()?, &shape)?,
    )?)
}
pub fn where_(
    condition: impl Borrow<Array>,
    x: impl Borrow<Array>,
    y: impl Borrow<Array>,
) -> Array {
    or_panic(try_where_(condition, x, y))
}

macro_rules! creation {
    ($name:ident, $try_name:ident, ($($arg:ident: $ty:ty),*)) => {
        pub fn $try_name($($arg: $ty),*) -> Result<Array, CoreIrError> {
            Array::from_core(array_creation::$name($($arg),*)?)
        }
        pub fn $name($($arg: $ty),*) -> Array { or_panic($try_name($($arg),*)) }
    };
}
creation!(zeros, try_zeros, (shape: &[usize], dtype: DType));
creation!(ones, try_ones, (shape: &[usize], dtype: DType));
creation!(arange, try_arange, (start: f32, stop: f32, step: f32));
creation!(linspace, try_linspace, (start: f64, stop: f64, num: usize, endpoint: bool, dtype: DType));

