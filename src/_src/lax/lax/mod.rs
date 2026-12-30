//! Port of the primitive-definition core of `jax/_src/lax/lax.py`.
//!
//! Scope: the dtype-class tables, the standard unary/n-ary primitive
//! constructors with their abstract-evaluation rules, and the elementwise
//! arithmetic/comparison/logical primitives used across lax and jax.numpy.
//!
//! Provider boundaries: lowering to MLIR (and therefore `def_impl` execution),
//! sharding/manual-axis rules and batching registration need the unported
//! native/interpreters layers; the abstract-evaluation rules here are the
//! source-defined shape/dtype contract.

use std::any::Any;
use std::sync::{Arc, LazyLock, RwLock};

use num_bigint::BigInt;

use crate::_src::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, Primitive, PrimitiveRef, SourceError,
};
use crate::_src::dtypes::{DType, DTypeKind};
use crate::_src::lax::utils;
use crate::_src::tree_util::{RustTreeList, RustTreeNone, RustTreeTuple};

/// Source `_int` (`np.integer`).
pub const INT: &[DTypeKind] = &[DTypeKind::SignedInteger, DTypeKind::UnsignedInteger];
/// Source `_float` (`np.floating`).
pub const FLOAT: &[DTypeKind] = &[DTypeKind::RealFloating];
/// Source `_complex` (`np.complexfloating`).
pub const COMPLEX: &[DTypeKind] = &[DTypeKind::ComplexFloating];
/// Source `_bool` (`np.bool_`).
pub const BOOL: &[DTypeKind] = &[DTypeKind::Bool];
/// Source `_num = _int | _float | _complex`.
pub const NUM: &[DTypeKind] = &[
    DTypeKind::SignedInteger,
    DTypeKind::UnsignedInteger,
    DTypeKind::RealFloating,
    DTypeKind::ComplexFloating,
];
/// Source `_any = _int | _float | _complex | _bool`.
pub const ANY: &[DTypeKind] = &[
    DTypeKind::SignedInteger,
    DTypeKind::UnsignedInteger,
    DTypeKind::RealFloating,
    DTypeKind::ComplexFloating,
    DTypeKind::Bool,
];
/// Source `_bool_or_int = _int | _bool`.
pub const BOOL_OR_INT: &[DTypeKind] = &[
    DTypeKind::SignedInteger,
    DTypeKind::UnsignedInteger,
    DTypeKind::Bool,
];
/// Source `_ordered = _int | _float | _bool`.
pub const ORDERED: &[DTypeKind] = &[
    DTypeKind::SignedInteger,
    DTypeKind::UnsignedInteger,
    DTypeKind::RealFloating,
    DTypeKind::Bool,
];
/// Source `_num | _bool` for `jnp` binary ufuncs that accept boolean values.
pub const NUM_OR_BOOL: &[DTypeKind] = &[
    DTypeKind::SignedInteger,
    DTypeKind::UnsignedInteger,
    DTypeKind::RealFloating,
    DTypeKind::ComplexFloating,
    DTypeKind::Bool,
];
/// Source `_float | _complex` (`standard_unop` input for `logistic`).
pub const FLOAT_OR_COMPLEX: &[DTypeKind] =
    &[DTypeKind::RealFloating, DTypeKind::ComplexFloating];

pub const BINARY_NUM: &[&[DTypeKind]] = &[NUM, NUM];
pub const BINARY_NUM_OR_BOOL: &[&[DTypeKind]] = &[NUM_OR_BOOL, NUM_OR_BOOL];
pub const BINARY_ANY: &[&[DTypeKind]] = &[ANY, ANY];
pub const BINARY_ORDERED: &[&[DTypeKind]] = &[ORDERED, ORDERED];
pub const BINARY_BOOL_OR_INT: &[&[DTypeKind]] = &[BOOL_OR_INT, BOOL_OR_INT];
pub const BINARY_ATAN2: &[&[DTypeKind]] = &[NUM, NUM];

/// How a primitive computes its result dtype from its operand avals.
#[derive(Clone, Copy, Debug)]
pub enum ResultKind {
    /// `input_dtype`: the first operand's dtype.
    Input,
    /// `_fixed_dtype(np.bool_)`.
    Bool,
    /// `_complex_basetype`: the real dtype of a complex operand.
    ComplexBase,
    /// `_complex_dtype`: complex64 for real inputs, otherwise the operand dtype.
    ComplexDtype,
    /// A fixed dtype.
    Fixed(DType),
}

/// Source `input_dtype`.
fn input_dtype(avals: &[&AbstractValueRef]) -> Result<DType, SourceError> {
    let first = avals.first().ok_or_else(|| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            "a primitive requires at least one operand",
        )
    })?;
    first
        .comparison()
        .map(|comparison| comparison.dtype)
        .ok_or_else(|| {
            SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
                "expected a shaped aval",
            )
        })
}

fn resolve_result_kind(kind: ResultKind, avals: &[&AbstractValueRef]) -> DType {
    let dtype = input_dtype(avals).unwrap_or(DType::Float32);
    match kind {
        ResultKind::Input => dtype,
        ResultKind::Bool => DType::Bool,
        ResultKind::ComplexBase => match dtype {
            DType::Complex64 => DType::Float32,
            DType::Complex128 => DType::Float64,
            other => other,
        },
        ResultKind::ComplexDtype => match dtype {
            DType::Complex64 | DType::Complex128 => dtype,
            // Source `_complex_dtype`: `(zeros(dtype) + zeros(complex64)).dtype`.
            DType::Float64 => DType::Complex128,
            _ => DType::Complex64,
        },
        ResultKind::Fixed(dtype) => dtype,
    }
}

fn make_op(
    name: &'static str,
    accepted: &'static [&'static [DTypeKind]],
    kind: ResultKind,
    require_same: bool,
) -> PrimitiveRef {
    let primitive = Primitive::new(name);
    utils::register_standard_abstract_eval(
        &primitive,
        name,
        |avals| utils::broadcasting_shape_rule(name, avals),
        move |avals| {
            let result_dtype =
                |avals: &[&AbstractValueRef]| -> DType { resolve_result_kind(kind, avals) };
            utils::naryop_dtype_rule(result_dtype, accepted, name, avals, require_same, None)
        },
    );
    PrimitiveRef::new(primitive)
}

macro_rules! make_getter {
    ($getter:ident, $static:ident, $name:literal, $accepted:expr, $kind:expr, $same:literal) => {
        static $static: LazyLock<PrimitiveRef> =
            LazyLock::new(|| make_op($name, $accepted, $kind, $same));

        /// Source primitive binding.
        pub fn $getter() -> &'static PrimitiveRef {
            &$static
        }
    };
}

make_getter!(add_p, ADD_P, "add", BINARY_NUM_OR_BOOL, ResultKind::Input, true);
make_getter!(
    sub_p,
    SUB_P,
    "subtract",
    BINARY_NUM,
    ResultKind::Input,
    true
);
make_getter!(mul_p, MUL_P, "mul", BINARY_NUM_OR_BOOL, ResultKind::Input, true);
make_getter!(rem_p, REM_P, "rem", BINARY_NUM, ResultKind::Input, true);
make_getter!(div_p, DIV_P, "div", BINARY_NUM, ResultKind::Input, true);
make_getter!(max_p, MAX_P, "max", BINARY_NUM_OR_BOOL, ResultKind::Input, true);
make_getter!(min_p, MIN_P, "min", BINARY_NUM_OR_BOOL, ResultKind::Input, true);
make_getter!(eq_p, EQ_P, "eq", BINARY_ANY, ResultKind::Bool, true);
make_getter!(ne_p, NE_P, "ne", BINARY_ANY, ResultKind::Bool, true);
make_getter!(ge_p, GE_P, "ge", BINARY_ORDERED, ResultKind::Bool, true);
make_getter!(gt_p, GT_P, "gt", BINARY_ORDERED, ResultKind::Bool, true);
make_getter!(le_p, LE_P, "le", BINARY_ORDERED, ResultKind::Bool, true);
make_getter!(lt_p, LT_P, "lt", BINARY_ORDERED, ResultKind::Bool, true);
make_getter!(
    and_p,
    AND_P,
    "and",
    BINARY_BOOL_OR_INT,
    ResultKind::Input,
    true
);
make_getter!(
    or_p,
    OR_P,
    "or",
    BINARY_BOOL_OR_INT,
    ResultKind::Input,
    true
);
make_getter!(
    xor_p,
    XOR_P,
    "xor",
    BINARY_BOOL_OR_INT,
    ResultKind::Input,
    true
);
make_getter!(
    shift_left_p,
    SHIFT_LEFT_P,
    "shift_left",
    &[INT, INT],
    ResultKind::Input,
    true
);
make_getter!(
    shift_right_arithmetic_p,
    SHIFT_RIGHT_ARITHMETIC_P,
    "shift_right_arithmetic",
    &[INT, INT],
    ResultKind::Input,
    true
);
make_getter!(
    shift_right_logical_p,
    SHIFT_RIGHT_LOGICAL_P,
    "shift_right_logical",
    &[INT, INT],
    ResultKind::Input,
    true
);
make_getter!(
    atan2_p,
    ATAN2_P,
    "atan2",
    BINARY_ATAN2,
    ResultKind::Input,
    true
);
make_getter!(abs_p, ABS_P, "abs", &[ANY], ResultKind::ComplexBase, true);
make_getter!(relu_p, RELU_P, "relu", &[NUM], ResultKind::Input, true);
make_getter!(neg_p, NEG_P, "neg", &[NUM], ResultKind::Input, true);
make_getter!(sign_p, SIGN_P, "sign", &[NUM], ResultKind::Input, true);
make_getter!(
    square_p,
    SQUARE_P,
    "square",
    &[NUM],
    ResultKind::Input,
    true
);
make_getter!(
    reciprocal_p,
    RECIPROCAL_P,
    "reciprocal",
    &[NUM],
    ResultKind::Input,
    true
);
make_getter!(exp_p, EXP_P, "exp", &[NUM], ResultKind::Input, true);
make_getter!(exp2_p, EXP2_P, "exp2", &[NUM], ResultKind::Input, true);
make_getter!(expm1_p, EXPM1_P, "expm1", &[NUM], ResultKind::Input, true);
make_getter!(log_p, LOG_P, "log", &[NUM], ResultKind::Input, true);
make_getter!(log1p_p, LOG1P_P, "log1p", &[NUM], ResultKind::Input, true);
make_getter!(log2_p, LOG2_P, "log2", &[NUM], ResultKind::Input, true);
make_getter!(sqrt_p, SQRT_P, "sqrt", &[NUM], ResultKind::Input, true);
make_getter!(cbrt_p, CBRT_P, "cbrt", &[NUM], ResultKind::Input, true);
make_getter!(floor_p, FLOOR_P, "floor", &[NUM_OR_BOOL], ResultKind::Input, true);
make_getter!(ceil_p, CEIL_P, "ceil", &[NUM_OR_BOOL], ResultKind::Input, true);
make_getter!(round_p, ROUND_P, "round", &[NUM_OR_BOOL], ResultKind::Input, true);
make_getter!(
    is_finite_p,
    IS_FINITE_P,
    "is_finite",
    &[NUM],
    ResultKind::Bool,
    true
);
make_getter!(tanh_p, TANH_P, "tanh", &[NUM], ResultKind::Input, true);
make_getter!(sin_p, SIN_P, "sin", &[NUM], ResultKind::Input, true);
make_getter!(cos_p, COS_P, "cos", &[NUM], ResultKind::Input, true);
make_getter!(tan_p, TAN_P, "tan", &[NUM], ResultKind::Input, true);
make_getter!(asin_p, ASIN_P, "asin", &[NUM], ResultKind::Input, true);
make_getter!(acos_p, ACOS_P, "acos", &[NUM], ResultKind::Input, true);
make_getter!(atan_p, ATAN_P, "atan", &[NUM], ResultKind::Input, true);
make_getter!(sinh_p, SINH_P, "sinh", &[NUM], ResultKind::Input, true);
make_getter!(cosh_p, COSH_P, "cosh", &[NUM], ResultKind::Input, true);
make_getter!(asinh_p, ASINH_P, "asinh", &[NUM], ResultKind::Input, true);
make_getter!(acosh_p, ACOSH_P, "acosh", &[NUM], ResultKind::Input, true);
make_getter!(atanh_p, ATANH_P, "atanh", &[NUM], ResultKind::Input, true);
make_getter!(
    conj_p,
    CONJ_P,
    "conj",
    &[NUM],
    ResultKind::ComplexDtype,
    true
);
make_getter!(
    real_p,
    REAL_P,
    "real",
    &[COMPLEX],
    ResultKind::ComplexBase,
    true
);
make_getter!(
    imag_p,
    IMAG_P,
    "imag",
    &[COMPLEX],
    ResultKind::ComplexBase,
    true
);
make_getter!(
    bitwise_not_p,
    BITWISE_NOT_P,
    "bitwise_not",
    &[BOOL_OR_INT],
    ResultKind::Input,
    true
);
make_getter!(
    population_count_p,
    POPULATION_COUNT_P,
    "population_count",
    &[INT],
    ResultKind::Input,
    true
);
make_getter!(clz_p, CLZ_P, "clz", &[INT], ResultKind::Input, true);
make_getter!(not_p, NOT_P, "not", &[BOOL_OR_INT], ResultKind::Input, true);
make_getter!(
    logistic_p,
    LOGISTIC_P,
    "logistic",
    &[FLOAT_OR_COMPLEX],
    ResultKind::Input,
    true
);
make_getter!(erf_p, ERF_P, "erf", &[FLOAT], ResultKind::Input, true);
make_getter!(erfc_p, ERFC_P, "erfc", &[FLOAT], ResultKind::Input, true);
make_getter!(
    erf_inv_p,
    ERF_INV_P,
    "erf_inv",
    &[FLOAT],
    ResultKind::Input,
    true
);
make_getter!(lgamma_p, LGAMMA_P, "lgamma", &[FLOAT], ResultKind::Input, true);
make_getter!(
    digamma_p,
    DIGAMMA_P,
    "digamma",
    &[FLOAT],
    ResultKind::Input,
    true
);
make_getter!(
    bessel_i1e_p,
    BESSEL_I1E_P,
    "bessel_i1e",
    &[FLOAT],
    ResultKind::Input,
    true
);
make_getter!(
    nextafter_p,
    NEXTAFTER_P,
    "nextafter",
    &[FLOAT, FLOAT],
    ResultKind::Input,
    false
);

/// Source `_pow_dtype_rule`.
pub fn pow_dtype_rule(avals: &[&AbstractValueRef]) -> Result<DType, SourceError> {
    let x = input_dtype(&avals[..1])?;
    let y = avals
        .get(1)
        .and_then(|aval| aval.comparison())
        .map(|comparison| comparison.dtype)
        .ok_or_else(|| {
            SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
                "the first argument to pow must have an inexact dtype",
            )
        })?;
    if is_inexact_dtype(x) && is_integer_like(y) {
        return Ok(x);
    }
    if x == y {
        return Ok(x);
    }
    Err(SourceError::new(
        crate::_src::core::SourceErrorClass::TypeError,
        format!(
            "the first argument to pow must have an inexact dtype (float or complex), and the \
             second argument must have an inexact or integer dtype, and two inexact dtypes must \
             match, but got {x} and {y} respectively."
        ),
    ))
}

fn is_inexact_dtype(dtype: DType) -> bool {
    matches!(
        dtype.kind(),
        DTypeKind::RealFloating | DTypeKind::ComplexFloating
    )
}

fn is_integer_like(dtype: DType) -> bool {
    matches!(
        dtype.kind(),
        DTypeKind::SignedInteger | DTypeKind::UnsignedInteger
    )
}

/// Source `pow_p`.
pub fn pow_p() -> &'static PrimitiveRef {
    static POW_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("pow");
        utils::register_standard_abstract_eval(
            &primitive,
            "pow",
            |avals| utils::broadcasting_shape_rule("pow", avals),
            |avals| {
                utils::naryop_dtype_rule(
                    |avals: &[&AbstractValueRef]| pow_dtype_rule(avals).unwrap_or(DType::Float32),
                    &[NUM, NUM],
                    "pow",
                    avals,
                    false,
                    None,
                )
            },
        );
        PrimitiveRef::new(primitive)
    });
    &POW_P
}

/// Source `select_p`: predicate plus cases (no broadcasting).
pub fn select_abstract_eval(avals: &[&AbstractValueRef]) -> Result<AbstractValueRef, SourceError> {
    if avals.len() < 2 {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            "select must have at least one case",
        ));
    }
    let comparisons: Vec<crate::_src::core::AvalComparison> = avals
        .iter()
        .map(|aval| {
            aval.comparison().ok_or_else(|| {
                SourceError::new(
                    crate::_src::core::SourceErrorClass::TypeError,
                    "select requires shaped avals",
                )
            })
        })
        .collect::<Result<_, _>>()?;
    let pred = &comparisons[0];
    let first_case = &comparisons[1];
    for case in &comparisons[2..] {
        if case.shape != first_case.shape {
            let rendered = comparisons[1..]
                .iter()
                .map(|case| python_shape_tuple(&case.shape))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
                format!("select cases must have the same shapes, got [{rendered}]."),
            ));
        }
    }
    if !pred.shape.is_empty() && pred.shape != first_case.shape {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            format!(
                "select `which` must be scalar or have the same shape as cases, got `which` \
                 shape {} but case shape {}.",
                python_shape_tuple(&pred.shape),
                python_shape_tuple(&first_case.shape)
            ),
        ));
    }
    let pred_kind = pred.dtype.kind();
    let pred_is_bool = pred_kind == DTypeKind::Bool;
    let pred_is_int = matches!(
        pred_kind,
        DTypeKind::SignedInteger | DTypeKind::UnsignedInteger
    );
    if !pred_is_bool && !pred_is_int {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            format!(
                "select `which` must be boolean or integer type, got {}.",
                pred.dtype
            ),
        ));
    }
    if pred_is_bool && comparisons.len() > 3 {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            "select with boolean `which` cannot have > 2 cases.",
        ));
    }
    utils::check_same_dtypes("select", &avals[1..])?;
    let weak = comparisons[1..].iter().all(|case| case.weak_type);
    let memory_space = utils::default_memory_space_rule("select", avals)?;
    let sharding = pred
        .sharding
        .clone()
        .or_else(|| first_case.sharding.clone());
    Ok(AbstractValueRef::new(
        crate::_src::core::ShapedArray::new_with(
            first_case.shape.clone(),
            first_case.dtype,
            weak,
            sharding,
            first_case.manual_axis_type.clone(),
            memory_space,
            first_case.layout.clone(),
        ),
    ))
}

fn python_shape_tuple(shape: &[BigInt]) -> String {
    match shape {
        [] => "()".to_owned(),
        [single] => format!("({single},)"),
        values => format!(
            "({})",
            values
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

pub fn select_p() -> &'static PrimitiveRef {
    static SELECT_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("select_n");
        utils::register_standard_abstract_eval(
            &primitive,
            "select_n",
            // `select(pred, x, y)` broadcasts like `where`: the result shape is the broadcast
            // of the predicate and the cases, not the shape of the first case.
            |avals| utils::broadcasting_shape_rule("select_n", avals),
            |avals| {
                // The cases promote like `np.where`; a weak literal 0 does not narrow the result.
                let mut dtype: Option<crate::_src::dtypes::DType> = None;
                for aval in &avals[1..] {
                    let comparison = aval.comparison().ok_or_else(|| {
                        SourceError::new(
                            crate::_src::core::SourceErrorClass::TypeError,
                            "select requires shaped avals",
                        )
                    })?;
                    dtype = Some(match dtype {
                        None => comparison.dtype,
                        Some(previous) => previous.max(comparison.dtype),
                    });
                }
                Ok(dtype.expect("select has at least one case"))
            },
        );
        PrimitiveRef::new(primitive)
    });
    &SELECT_P
}

/// Abstract evaluate a primitive's operands directly (test/provider hook).
pub fn naryop_abstract_eval(
    name: &'static str,
    accepted: &'static [&'static [DTypeKind]],
    kind: ResultKind,
    avals: &[&AbstractValueRef],
) -> Result<AbstractValueRef, SourceError> {
    let result_dtype = |avals: &[&AbstractValueRef]| -> DType { resolve_result_kind(kind, avals) };
    utils::standard_abstract_eval(
        name,
        |avals| utils::broadcasting_shape_rule(name, avals),
        |avals| utils::naryop_dtype_rule(result_dtype, accepted, name, avals, true, None),
        avals,
    )
}

/// Abstract evaluate binary operands with a custom result-kind rule.
pub fn binary_abstract_eval(
    name: &'static str,
    accepted: &'static [&'static [DTypeKind]],
    bool_result: bool,
    avals: &[&AbstractValueRef],
) -> Result<AbstractValueRef, SourceError> {
    let kind = if bool_result {
        ResultKind::Bool
    } else {
        ResultKind::Input
    };
    naryop_abstract_eval(name, accepted, kind, avals)
}

/// Source `abs_p` abstract evaluation (complex operands yield their real dtype).
pub fn abs_abstract_eval(avals: &[&AbstractValueRef]) -> Result<AbstractValueRef, SourceError> {
    naryop_abstract_eval("abs", &[ANY], ResultKind::ComplexBase, avals)
}

/// Broadcast `avals` through the source rule (used by callers/tests).
pub fn broadcasted_shape(
    name: &str,
    avals: &[&AbstractValueRef],
) -> Result<Vec<BigInt>, SourceError> {
    utils::broadcasting_shape_rule(name, avals)
}

/// Convert an erased value handle into an aval reference.
pub fn value_as_aval(value: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
    (&**value as &dyn std::any::Any)
        .downcast_ref::<AbstractValueRef>()
        .cloned()
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
                "expected an aval handle",
            ))
        })
}


mod params_shapes;
mod ops;
mod indexing_conv;

use self::ops::{read_ints, tuple_items};
use self::params_shapes::{
    operand_comparison, python_tuple, read_param, register_single_param_primitive, shaped_with,
};
pub use self::params_shapes::*;
pub use self::ops::*;
pub use self::indexing_conv::*;
