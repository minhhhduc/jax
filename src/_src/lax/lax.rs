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

use super::super::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, Primitive, PrimitiveRef, SourceError,
};
use super::super::dtypes::{DType, DTypeKind};
use super::utils;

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
            super::super::core::SourceErrorClass::TypeError,
            "a primitive requires at least one operand",
        )
    })?;
    first
        .comparison()
        .map(|comparison| comparison.dtype)
        .ok_or_else(|| {
            SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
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

/// Source `_pow_dtype_rule`.
pub fn pow_dtype_rule(avals: &[&AbstractValueRef]) -> Result<DType, SourceError> {
    let x = input_dtype(&avals[..1])?;
    let y = avals
        .get(1)
        .and_then(|aval| aval.comparison())
        .map(|comparison| comparison.dtype)
        .ok_or_else(|| {
            SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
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
        super::super::core::SourceErrorClass::TypeError,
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
            super::super::core::SourceErrorClass::TypeError,
            "select must have at least one case",
        ));
    }
    let comparisons: Vec<super::super::core::AvalComparison> = avals
        .iter()
        .map(|aval| {
            aval.comparison().ok_or_else(|| {
                SourceError::new(
                    super::super::core::SourceErrorClass::TypeError,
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
                super::super::core::SourceErrorClass::TypeError,
                format!("select cases must have the same shapes, got [{rendered}]."),
            ));
        }
    }
    if !pred.shape.is_empty() && pred.shape != first_case.shape {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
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
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "select `which` must be boolean or integer type, got {}.",
                pred.dtype
            ),
        ));
    }
    if pred_is_bool && comparisons.len() > 3 {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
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
        super::super::core::ShapedArray::new_with(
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
                let mut dtype: Option<super::super::dtypes::DType> = None;
                for aval in &avals[1..] {
                    let comparison = aval.comparison().ok_or_else(|| {
                        SourceError::new(
                            super::super::core::SourceErrorClass::TypeError,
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
                super::super::core::SourceErrorClass::TypeError,
                "expected an aval handle",
            ))
        })
}

// ---------------------------------------------------------------------------
// Parameter-driven primitives (convert/bitcast/reshape/broadcast/transpose/rev)
// ---------------------------------------------------------------------------

use super::super::tree_util::{RustTreeList, RustTreeNone, RustTreeTuple};

/// Read one primitive parameter handle.
fn read_param(params: &super::super::core::JaxprParams, key: &str) -> Option<CoreIrValue> {
    params
        .read()
        .ok()
        .and_then(|values| values.get(key).cloned())
}

/// Read a dtype-valued parameter.
pub fn param_dtype(
    params: &super::super::core::JaxprParams,
    key: &str,
) -> Result<Option<DType>, SourceError> {
    let Some(value) = read_param(params, key) else {
        return Ok(None);
    };
    let any = &*value as &dyn std::any::Any;
    if let Some(dtype) = any.downcast_ref::<DType>() {
        return Ok(Some(*dtype));
    }
    Err(SourceError::new(
        super::super::core::SourceErrorClass::TypeError,
        format!("parameter {key} must be a dtype"),
    ))
}

/// Read a bool-valued parameter.
pub fn param_bool(
    params: &super::super::core::JaxprParams,
    key: &str,
) -> Result<Option<bool>, SourceError> {
    let Some(value) = read_param(params, key) else {
        return Ok(None);
    };
    let any = &*value as &dyn std::any::Any;
    if let Some(flag) = any.downcast_ref::<bool>() {
        return Ok(Some(*flag));
    }
    Err(SourceError::new(
        super::super::core::SourceErrorClass::TypeError,
        format!("parameter {key} must be a bool"),
    ))
}

/// Read a tuple-of-integers parameter; `None` models `None`/absent values.
pub fn param_ints(
    params: &super::super::core::JaxprParams,
    key: &str,
) -> Result<Option<Vec<BigInt>>, SourceError> {
    let Some(value) = read_param(params, key) else {
        return Ok(None);
    };
    let any = &*value as &dyn std::any::Any;
    if any.is::<RustTreeNone>() {
        return Ok(None);
    }
    let items: Option<Vec<CoreIrValue>> = any
        .downcast_ref::<RustTreeTuple>()
        .map(|tuple| tuple.0.clone())
        .or_else(|| any.downcast_ref::<RustTreeList>().map(|list| list.0.clone()));
    let Some(items) = items else {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!("parameter {key} must be a tuple of integers"),
        ));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let item_any = &*item as &dyn std::any::Any;
        let value = item_any.downcast_ref::<BigInt>().cloned().or_else(|| {
            item_any
                .downcast_ref::<i64>()
                .map(|value| BigInt::from(*value))
        });
        let Some(value) = value else {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
                format!("parameter {key} must contain integers"),
            ));
        };
        out.push(value);
    }
    Ok(Some(out))
}

fn operand_comparison(
    aval: &AbstractValueRef,
) -> Result<super::super::core::AvalComparison, SourceError> {
    aval.comparison().ok_or_else(|| {
        SourceError::new(
            super::super::core::SourceErrorClass::ValueError,
            format!(
                "Attempting to pass an unexpected type {} to a primitive",
                aval.source_repr().unwrap_or_default()
            ),
        )
    })
}

fn python_tuple(values: &[BigInt]) -> String {
    match values {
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

fn shaped_with(
    comparison: &super::super::core::AvalComparison,
    shape: Vec<BigInt>,
    dtype: DType,
    weak_type: bool,
) -> AbstractValueRef {
    AbstractValueRef::new(super::super::core::ShapedArray::new_with(
        shape,
        dtype,
        weak_type,
        comparison.sharding.clone(),
        comparison.manual_axis_type.clone(),
        comparison.memory_space,
        comparison.layout.clone(),
    ))
}

/// Source `_reshape_shape_rule`.
pub fn reshape_shape_rule(
    comparison: &super::super::core::AvalComparison,
    new_sizes: &[BigInt],
    dimensions: Option<&[BigInt]>,
) -> Result<Vec<BigInt>, SourceError> {
    if new_sizes.iter().any(|dim| *dim < BigInt::from(0)) {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "reshape new_sizes must all be positive, got {}.",
                python_tuple(new_sizes)
            ),
        ));
    }
    if let Some(dimensions) = dimensions {
        let mut sorted: Vec<BigInt> = dimensions.to_vec();
        sorted.sort();
        let expected: Vec<BigInt> = (0..comparison.shape.len()).map(BigInt::from).collect();
        if sorted != expected {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
                format!(
                    "reshape dimensions must be a permutation of operand dimensions, got \
                     dimensions {} for shape {}.",
                    python_tuple(dimensions),
                    python_tuple(&comparison.shape)
                ),
            ));
        }
    }
    Ok(new_sizes.to_vec())
}

/// Source `_broadcast_in_dim_shape_rule`.
pub fn broadcast_in_dim_shape_rule(
    comparison: &super::super::core::AvalComparison,
    shape: &[BigInt],
    broadcast_dimensions: &[BigInt],
) -> Result<Vec<BigInt>, SourceError> {
    let operand_ndim = comparison.shape.len();
    if operand_ndim != broadcast_dimensions.len() {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "broadcast_in_dim broadcast_dimensions must have length equal to operand ndim; \
                 got broadcast_dimensions {} for operand ndim {operand_ndim}.",
                python_tuple(broadcast_dimensions)
            ),
        ));
    }
    if shape.len() < operand_ndim {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "broadcast_in_dim target broadcast shape must have equal or higher rank to the \
                 operand shape; got operand ndim {operand_ndim} and target broadcast ndim {}.",
                shape.len()
            ),
        ));
    }
    let mut seen = Vec::new();
    for dim in broadcast_dimensions {
        let index = usize::try_from(dim.clone()).map_err(|_| {
            SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
                format!(
                    "broadcast_in_dim broadcast_dimensions must be a subset of output \
                     dimensions, got {} for operand ndim {operand_ndim} and shape {}.",
                    python_tuple(broadcast_dimensions),
                    python_tuple(shape)
                ),
            )
        })?;
        if index >= shape.len() {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
                format!(
                    "broadcast_in_dim broadcast_dimensions must be a subset of output \
                     dimensions, got {} for operand ndim {operand_ndim} and shape {}.",
                    python_tuple(broadcast_dimensions),
                    python_tuple(shape)
                ),
            ));
        }
        if seen.contains(dim) {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
                format!(
                    "broadcast_in_dim broadcast_dimensions must not contain duplicates, got \
                     broadcast_dimensions {}",
                    python_tuple(broadcast_dimensions)
                ),
            ));
        }
        seen.push(dim.clone());
        let operand_size = &comparison.shape[seen.len() - 1];
        let target = &shape[index];
        if *operand_size != BigInt::from(1) && operand_size != target {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
                format!(
                    "broadcast_in_dim operand dimension sizes must either be 1, or be equal to \
                     their corresponding dimensions in the target broadcast shape; got operand \
                     of shape {}, target broadcast shape {}, broadcast_dimensions {} ",
                    python_tuple(&comparison.shape),
                    python_tuple(shape),
                    python_tuple(broadcast_dimensions)
                ),
            ));
        }
    }
    Ok(shape.to_vec())
}

/// Source `_transpose_shape_rule`.
pub fn transpose_shape_rule(
    comparison: &super::super::core::AvalComparison,
    permutation: &[BigInt],
) -> Result<Vec<BigInt>, SourceError> {
    let mut sorted: Vec<BigInt> = permutation.to_vec();
    sorted.sort();
    let expected: Vec<BigInt> = (0..comparison.shape.len()).map(BigInt::from).collect();
    if sorted != expected {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "transpose permutation isn't a permutation of operand dimensions, got \
                 permutation {} for operand shape {}.",
                python_tuple(permutation),
                python_tuple(&comparison.shape)
            ),
        ));
    }
    Ok(permutation
        .iter()
        .map(|dim| comparison.shape[usize::try_from(dim.clone()).unwrap_or(0)].clone())
        .collect())
}

/// Source `_rev_shape_rule`.
pub fn rev_shape_rule(
    comparison: &super::super::core::AvalComparison,
    dimensions: &[BigInt],
) -> Result<Vec<BigInt>, SourceError> {
    let mut unique = Vec::new();
    for dim in dimensions {
        if unique.contains(dim) {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
                format!(
                    "rev dimensions must be unique, got {}.",
                    python_tuple(dimensions)
                ),
            ));
        }
        unique.push(dim.clone());
    }
    if let Some(largest) = dimensions.iter().max()
        && usize::try_from(largest.clone()).unwrap_or(usize::MAX) >= comparison.shape.len()
    {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "rev dimensions must all be less than operand ndim, got dimensions {} for \
                 operand ndim {}.",
                python_tuple(dimensions),
                comparison.shape.len()
            ),
        ));
    }
    Ok(comparison.shape.clone())
}

/// Source `_convert_element_type_shape_rule`/`dtype`/`weak_type` rules.
pub fn convert_element_type_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &super::super::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let comparison = operand_comparison(avals[0])?;
    let new_dtype = param_dtype(params, "new_dtype")?.ok_or_else(|| {
        SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "convert_element_type requires a new_dtype parameter",
        )
    })?;
    let weak_type = param_bool(params, "weak_type")?.unwrap_or(false);
    Ok(shaped_with(
        &comparison,
        comparison.shape.clone(),
        new_dtype,
        weak_type,
    ))
}

/// Source `_bitcast_convert_type_shape_rule`/`_bitcast_convert_type_dtype_rule`.
pub fn bitcast_convert_type_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &super::super::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let comparison = operand_comparison(avals[0])?;
    let new_dtype = param_dtype(params, "new_dtype")?.ok_or_else(|| {
        SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "bitcast_convert_type requires a new_dtype parameter",
        )
    })?;
    let old_dtype = comparison.dtype;
    let old_bits = super::super::dtypes::itemsize_bits(old_dtype).map_err(|error| {
        SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            error.to_string(),
        )
    })? as usize;
    let new_bits = super::super::dtypes::itemsize_bits(new_dtype).map_err(|error| {
        SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            error.to_string(),
        )
    })? as usize;
    let bool_or_complex = |dtype: DType| {
        matches!(
            dtype,
            DType::Bool
                | DType::Complex64
                | DType::Complex128
                | DType::Bcomplex32
                | DType::Complex32
        )
    };
    if (bool_or_complex(old_dtype) || bool_or_complex(new_dtype)) && old_dtype != new_dtype {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "lax.bitcast_convert_type does not support bool or complex values unless the \
                 operand and destination types match. Got operand dtype={old_dtype}, \
                 new_dtype={new_dtype}. Consider using the arr.view() method instead."
            ),
        ));
    }
    let shape = if old_bits == new_bits {
        comparison.shape.clone()
    } else if old_bits > new_bits && new_bits != 0 {
        let mut shape = comparison.shape.clone();
        shape.push(BigInt::from(old_bits / new_bits));
        shape
    } else {
        let dim_size = comparison
            .shape
            .last()
            .cloned()
            .unwrap_or_else(|| BigInt::from(1));
        if dim_size.clone() * BigInt::from(old_bits) != BigInt::from(new_bits) {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::ValueError,
                format!(
                    "Attempting to convert array of shape {} from {old_dtype} of size {old_bits} \
                     bits to {new_dtype} of size {new_bits}, bits but {dim_size} * {old_bits} != \
                     {new_bits}",
                    python_tuple(&comparison.shape)
                ),
            ));
        }
        comparison.shape[..comparison.shape.len().saturating_sub(1)].to_vec()
    };
    Ok(shaped_with(&comparison, shape, new_dtype, false))
}

/// Source `_reshape_shape_rule` applied through a primitive.
pub fn reshape_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &super::super::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let comparison = operand_comparison(avals[0])?;
    let new_sizes = param_ints(params, "new_sizes")?.ok_or_else(|| {
        SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "reshape requires a new_sizes parameter",
        )
    })?;
    let dimensions = param_ints(params, "dimensions")?;
    let shape = reshape_shape_rule(&comparison, &new_sizes, dimensions.as_deref())?;
    Ok(shaped_with(
        &comparison,
        shape,
        comparison.dtype,
        comparison.weak_type,
    ))
}

/// Source `_broadcast_in_dim_shape_rule` applied through a primitive.
pub fn broadcast_in_dim_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &super::super::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let comparison = operand_comparison(avals[0])?;
    let shape = param_ints(params, "shape")?.ok_or_else(|| {
        SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "broadcast_in_dim requires a shape parameter",
        )
    })?;
    let broadcast_dimensions = param_ints(params, "broadcast_dimensions")?.unwrap_or_default();
    let shape = broadcast_in_dim_shape_rule(&comparison, &shape, &broadcast_dimensions)?;
    Ok(shaped_with(
        &comparison,
        shape,
        comparison.dtype,
        comparison.weak_type,
    ))
}

/// Source `_transpose_shape_rule` applied through a primitive.
pub fn transpose_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &super::super::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let comparison = operand_comparison(avals[0])?;
    let permutation = param_ints(params, "permutation")?.ok_or_else(|| {
        SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "transpose requires a permutation parameter",
        )
    })?;
    let shape = transpose_shape_rule(&comparison, &permutation)?;
    Ok(shaped_with(
        &comparison,
        shape,
        comparison.dtype,
        comparison.weak_type,
    ))
}

/// Source `_rev_shape_rule` applied through a primitive.
pub fn rev_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &super::super::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let comparison = operand_comparison(avals[0])?;
    let dimensions = param_ints(params, "dimensions")?.unwrap_or_default();
    let shape = rev_shape_rule(&comparison, &dimensions)?;
    Ok(shaped_with(
        &comparison,
        shape,
        comparison.dtype,
        comparison.weak_type,
    ))
}

pub(crate) fn register_param_abstract_eval(
    primitive: &Primitive,
    rule: impl Fn(
        &[&AbstractValueRef],
        &super::super::core::JaxprParams,
    ) -> Result<AbstractValueRef, SourceError>
    + Send
    + Sync
    + 'static,
) {
    let rule = std::sync::Arc::new(rule);
    primitive.def_abstract_eval(std::sync::Arc::new(
        move |args: &[super::super::core::CoreIrValue],
              params: &super::super::core::JaxprParams| {
            let mut avals = Vec::with_capacity(args.len());
            for arg in args {
                let aval = value_as_aval(arg)?;
                avals.push(aval);
            }
            let refs: Vec<&AbstractValueRef> = avals.iter().collect();
            let out = rule(&refs, params).map_err(CoreIrError::Source)?;
            Ok(std::sync::Arc::new(out) as super::super::core::CoreIrValue)
        },
    ));
}

macro_rules! param_primitive {
    ($getter:ident, $static:ident, $name:literal, $rule:path) => {
        static $static: LazyLock<PrimitiveRef> = LazyLock::new(|| {
            let primitive = Primitive::new($name);
            register_param_abstract_eval(&primitive, $rule);
            PrimitiveRef::new(primitive)
        });

        /// Source primitive binding.
        pub fn $getter() -> &'static PrimitiveRef {
            &$static
        }
    };
}

param_primitive!(
    convert_element_type_p,
    CONVERT_ELEMENT_TYPE_P,
    "convert_element_type",
    convert_element_type_abstract_eval
);
param_primitive!(
    bitcast_convert_type_p,
    BITCAST_CONVERT_TYPE_P,
    "bitcast_convert_type",
    bitcast_convert_type_abstract_eval
);
param_primitive!(reshape_p, RESHAPE_P, "reshape", reshape_abstract_eval);
param_primitive!(
    broadcast_in_dim_p,
    BROADCAST_IN_DIM_P,
    "broadcast_in_dim",
    broadcast_in_dim_abstract_eval
);
param_primitive!(
    transpose_p,
    TRANSPOSE_P,
    "transpose",
    transpose_abstract_eval
);
param_primitive!(rev_p, REV_P, "rev", rev_abstract_eval);

// ---------------------------------------------------------------------------
// Slicing, padding, concatenation, squeeze and reduction rules
// ---------------------------------------------------------------------------

/// Read an integer-valued parameter.
pub fn param_int(
    params: &super::super::core::JaxprParams,
    key: &str,
) -> Result<Option<BigInt>, SourceError> {
    let Some(value) = read_param(params, key) else {
        return Ok(None);
    };
    let any = &*value as &dyn std::any::Any;
    if let Some(bigint) = any.downcast_ref::<BigInt>() {
        return Ok(Some(bigint.clone()));
    }
    if let Some(small) = any.downcast_ref::<i64>() {
        return Ok(Some(BigInt::from(*small)));
    }
    if let Some(small) = any.downcast_ref::<usize>() {
        return Ok(Some(BigInt::from(*small)));
    }
    Err(SourceError::new(
        super::super::core::SourceErrorClass::TypeError,
        format!("parameter {key} must be an integer"),
    ))
}

fn check_same_rank(name: &str, shapes: &[Vec<BigInt>]) -> Result<(), SourceError> {
    let ranks = shapes.iter().map(|shape| shape.len()).collect::<Vec<_>>();
    if ranks.windows(2).any(|pair| pair[0] != pair[1]) {
        let rendered = shapes
            .iter()
            .map(|shape| python_tuple(shape))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "Cannot concatenate arrays with different numbers of dimensions: got {rendered}."
            ),
        ));
    }
    let _ = name;
    Ok(())
}

/// Source `_concatenate_shape_rule`.
pub fn concatenate_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &super::super::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    if avals.is_empty() {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "concatenate expects at least one operand, got 0.",
        ));
    }
    let comparisons = avals
        .iter()
        .map(|aval| operand_comparison(aval))
        .collect::<Result<Vec<_>, _>>()?;
    let shapes: Vec<Vec<BigInt>> = comparisons
        .iter()
        .map(|comparison| comparison.shape.clone())
        .collect();
    check_same_rank("concatenate", &shapes)?;
    let dimension = param_int(params, "dimension")?.ok_or_else(|| {
        SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "concatenate requires a dimension parameter",
        )
    })?;
    let ndim = shapes[0].len();
    let dimension_index = usize::try_from(dimension.clone()).unwrap_or(usize::MAX);
    if dimension_index >= ndim {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "concatenate dimension out of bounds: dimension {dimension} for shapes {}.",
                shapes
                    .iter()
                    .map(|shape| python_tuple(shape))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        ));
    }
    let mut out_shape = shapes[0].clone();
    out_shape[dimension_index] = BigInt::from(0);
    for shape in &shapes {
        for dim in 0..ndim {
            if dim != dimension_index && shape[dim] != shapes[0][dim] {
                return Err(SourceError::new(
                    super::super::core::SourceErrorClass::TypeError,
                    format!(
                        "Cannot concatenate arrays with shapes that differ in dimensions other \
                         than the one being concatenated: concatenating along dimension \
                         {dimension} for shapes {}.",
                        shapes
                            .iter()
                            .map(|shape| python_tuple(shape))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                ));
            }
        }
        out_shape[dimension_index] += shape[dimension_index].clone();
    }
    let weak = comparisons.iter().all(|comparison| comparison.weak_type);
    Ok(shaped_with(
        &comparisons[0],
        out_shape,
        comparisons[0].dtype,
        weak,
    ))
}

/// Source `_pad_shape_rule`/`_pad_dtype_rule`.
pub fn pad_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &super::super::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    if avals.len() != 2 {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "pad requires an operand and a padding value",
        ));
    }
    let operand = operand_comparison(avals[0])?;
    let padding_value = operand_comparison(avals[1])?;
    if !padding_value.shape.is_empty() {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::ValueError,
            format!(
                "padding_value must be a scalar; got np.shape(padding_value)={}",
                python_tuple(&padding_value.shape)
            ),
        ));
    }
    if operand.dtype != padding_value.dtype {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "pad operand and padding_value must be same dtype: got {} and {}.",
                operand.dtype, padding_value.dtype
            ),
        ));
    }
    let config = param_padding_config(params, "padding_config")?.ok_or_else(|| {
        SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "pad requires a padding_config parameter",
        )
    })?;
    if config.len() != operand.shape.len() {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::ValueError,
            format!(
                "length of padding_config must equal the number of axes of operand, got \
                 padding_config {} for operand shape {}",
                render_padding_config(&config),
                python_tuple(&operand.shape)
            ),
        ));
    }
    if config
        .iter()
        .any(|(_, _, interior)| *interior < BigInt::from(0))
    {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::ValueError,
            format!(
                "interior padding in padding_config must be nonnegative, got padding_config {}",
                render_padding_config(&config)
            ),
        ));
    }
    let mut out_shape = Vec::with_capacity(operand.shape.len());
    for ((low, high, interior), dim) in config.iter().zip(operand.shape.iter()) {
        // core.dilate_dim(d, i + 1) = (d - 1) * (i + 1) + 1 for d >= 1.
        let dilated = if *dim == BigInt::from(0) {
            BigInt::from(0)
        } else {
            (dim - BigInt::from(1)) * (interior + BigInt::from(1)) + BigInt::from(1)
        };
        out_shape.push(low + high + dilated);
    }
    if out_shape.iter().any(|dim| *dim < BigInt::from(0)) {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::ValueError,
            format!(
                "Dimension size after padding is not at least 0, got result shape {}, for \
                 padding_config {} and operand shape {}",
                python_tuple(&out_shape),
                render_padding_config(&config),
                python_tuple(&operand.shape)
            ),
        ));
    }
    Ok(shaped_with(
        &operand,
        out_shape,
        operand.dtype,
        operand.weak_type,
    ))
}

/// A padding config entry: `(low, high, interior)`.
pub type PaddingConfig = Vec<(BigInt, BigInt, BigInt)>;

pub fn param_padding_config(
    params: &super::super::core::JaxprParams,
    key: &str,
) -> Result<Option<PaddingConfig>, SourceError> {
    let Some(value) = read_param(params, key) else {
        return Ok(None);
    };
    let any = &*value as &dyn std::any::Any;
    if any.is::<RustTreeNone>() {
        return Ok(None);
    }
    let items = any
        .downcast_ref::<RustTreeTuple>()
        .map(|tuple| tuple.0.clone())
        .or_else(|| any.downcast_ref::<RustTreeList>().map(|list| list.0.clone()));
    let Some(items) = items else {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!("parameter {key} must be a sequence of triples"),
        ));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let item_any = &*item as &dyn std::any::Any;
        let triple = item_any
            .downcast_ref::<RustTreeTuple>()
            .map(|tuple| tuple.0.clone())
            .or_else(|| {
                item_any
                    .downcast_ref::<RustTreeList>()
                    .map(|list| list.0.clone())
            })
            .ok_or_else(|| {
                SourceError::new(
                    super::super::core::SourceErrorClass::TypeError,
                    format!("parameter {key} must contain (low, high, interior) triples"),
                )
            })?;
        if triple.len() != 3 {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
                format!("parameter {key} must contain (low, high, interior) triples"),
            ));
        }
        let mut values = Vec::with_capacity(3);
        for entry in triple {
            let entry_any = &*entry as &dyn std::any::Any;
            let value = entry_any.downcast_ref::<BigInt>().cloned().or_else(|| {
                entry_any
                    .downcast_ref::<i64>()
                    .map(|value| BigInt::from(*value))
            });
            values.push(value.ok_or_else(|| {
                SourceError::new(
                    super::super::core::SourceErrorClass::TypeError,
                    format!("parameter {key} must contain integers"),
                )
            })?);
        }
        out.push((values[0].clone(), values[1].clone(), values[2].clone()));
    }
    Ok(Some(out))
}

fn render_padding_config(config: &[(BigInt, BigInt, BigInt)]) -> String {
    format!(
        "[{}]",
        config
            .iter()
            .map(|(low, high, interior)| format!("({low}, {high}, {interior})"))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Source `_compute_squeeze_shape`.
pub fn squeeze_shape_rule(
    shape: &[BigInt],
    dimensions: &[BigInt],
) -> Result<Vec<BigInt>, SourceError> {
    let mut unique: Vec<BigInt> = Vec::new();
    for dim in dimensions {
        if unique.contains(dim) {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::ValueError,
                format!("dimensions are not unique: {}", python_tuple(dimensions)),
            ));
        }
        unique.push(dim.clone());
    }
    let mut indices = Vec::new();
    for dim in dimensions {
        let index = usize::try_from(dim.clone()).unwrap_or(usize::MAX);
        if index >= shape.len() {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::ValueError,
                format!(
                    "dimensions outside range [0, ndim): {}",
                    python_tuple(dimensions)
                ),
            ));
        }
        if shape[index] != BigInt::from(1) {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::ValueError,
                format!(
                    "cannot select an axis to squeeze out which has size not equal to one, got \
                     shape={} and dimensions={}",
                    python_tuple(shape),
                    python_tuple(dimensions)
                ),
            ));
        }
        indices.push(index);
    }
    Ok(shape
        .iter()
        .enumerate()
        .filter(|(index, _)| !indices.contains(index))
        .map(|(_, dim)| dim.clone())
        .collect())
}

/// Source `_squeeze_shape_rule`.
pub fn squeeze_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &super::super::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let comparison = operand_comparison(avals[0])?;
    let dimensions = param_ints(params, "dimensions")?.unwrap_or_default();
    let shape = squeeze_shape_rule(&comparison.shape, &dimensions)?;
    Ok(shaped_with(
        &comparison,
        shape,
        comparison.dtype,
        comparison.weak_type,
    ))
}

/// Source `_slice_shape_rule` (strides default to 1).
pub fn slice_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &super::super::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let comparison = operand_comparison(avals[0])?;
    let start_indices = param_ints(params, "start_indices")?.ok_or_else(|| {
        SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "slice requires a start_indices parameter",
        )
    })?;
    let limit_indices = param_ints(params, "limit_indices")?.ok_or_else(|| {
        SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "slice requires a limit_indices parameter",
        )
    })?;
    let strides = param_ints(params, "strides")?;
    if comparison.shape.len() != start_indices.len() {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "slice start_indices must have length equal to the number of dimensions of the \
                 operand, got indices {} for operand shape {}.",
                python_tuple(&start_indices),
                python_tuple(&comparison.shape)
            ),
        ));
    }
    if start_indices.len() != limit_indices.len() {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "slice limit_indices must have the same length as start_indices, got \
                 start_indices {} and limit_indices {}.",
                python_tuple(&start_indices),
                python_tuple(&limit_indices)
            ),
        ));
    }
    for (dim, limit) in comparison.shape.iter().zip(limit_indices.iter()) {
        if limit > dim {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
                format!(
                    "slice limit_indices must be less than or equal to operand shape, got \
                     limit_indices {} for operand shape {}.",
                    python_tuple(&limit_indices),
                    python_tuple(&comparison.shape)
                ),
            ));
        }
    }
    if start_indices.iter().any(|start| *start < BigInt::from(0)) {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "slice start_indices must be greater than or equal to zero, got start_indices \
                 of {}.",
                python_tuple(&start_indices)
            ),
        ));
    }
    for (start, limit) in start_indices.iter().zip(limit_indices.iter()) {
        if limit < start {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
                format!(
                    "slice limit_indices must be greater than or equal to start_indices, got \
                     start_indices {} and limit_indices {}.",
                    python_tuple(&start_indices),
                    python_tuple(&limit_indices)
                ),
            ));
        }
    }
    let diff: Vec<BigInt> = limit_indices
        .iter()
        .zip(start_indices.iter())
        .map(|(limit, start)| limit - start)
        .collect();
    let shape = match strides {
        None => diff,
        Some(strides) => {
            if strides.len() != comparison.shape.len() {
                return Err(SourceError::new(
                    super::super::core::SourceErrorClass::TypeError,
                    format!(
                        "slice strides must have length equal to the number of dimensions of \
                         the operand, got strides {} for operand shape {}.",
                        python_tuple(&strides),
                        python_tuple(&comparison.shape)
                    ),
                ));
            }
            if strides.iter().any(|stride| *stride < BigInt::from(0)) {
                return Err(SourceError::new(
                    super::super::core::SourceErrorClass::TypeError,
                    format!(
                        "slice strides must be positive, got {}",
                        python_tuple(&strides)
                    ),
                ));
            }
            diff.iter()
                .zip(strides.iter())
                .map(|(dim, stride)| {
                    if *stride == BigInt::from(1) {
                        dim.clone()
                    } else {
                        (dim + stride - BigInt::from(1)) / stride
                    }
                })
                .collect()
        }
    };
    Ok(shaped_with(
        &comparison,
        shape,
        comparison.dtype,
        comparison.weak_type,
    ))
}

/// Source `_dynamic_slice_shape_rule`/`_dynamic_slice_dtype_rule`.
pub fn dynamic_slice_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &super::super::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let comparison = operand_comparison(avals[0])?;
    let slice_sizes = param_ints(params, "slice_sizes")?.ok_or_else(|| {
        SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "dynamic_slice requires a slice_sizes parameter",
        )
    })?;
    for (dim, size) in comparison.shape.iter().zip(slice_sizes.iter()) {
        if size > dim {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
                format!(
                    "slice slice_sizes must be less than or equal to operand shape, got \
                     slice_sizes {} for operand shape {}.",
                    python_tuple(&slice_sizes),
                    python_tuple(&comparison.shape)
                ),
            ));
        }
    }
    if slice_sizes.iter().any(|size| *size < BigInt::from(0)) {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "slice slice_sizes must be greater than or equal to zero, got slice_sizes of {}.",
                python_tuple(&slice_sizes)
            ),
        ));
    }
    for index_aval in &avals[1..] {
        let index = operand_comparison(index_aval)?;
        if !index.shape.is_empty() {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
                "start_indices arguments to dynamic_slice must be scalars, got indices \
                 [non-scalar]",
            ));
        }
    }
    Ok(shaped_with(
        &comparison,
        slice_sizes,
        comparison.dtype,
        comparison.weak_type,
    ))
}

/// Source `_dynamic_update_slice_shape_rule`.
pub fn dynamic_update_slice_abstract_eval(
    avals: &[&AbstractValueRef],
    _params: &super::super::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let operand = operand_comparison(avals[0])?;
    let update = operand_comparison(avals[1])?;
    if operand.shape.len() != update.shape.len() {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "dynamic_update_slice update must have the same rank as operand, got update \
                 shape {} for operand shape {}.",
                python_tuple(&update.shape),
                python_tuple(&operand.shape)
            ),
        ));
    }
    if operand.shape.len() != avals.len() - 2 {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "dynamic_update_slice start_indices must have length equal to the rank of \
                 operand, got indices {} for operand shape {}.",
                avals.len() - 2,
                python_tuple(&operand.shape)
            ),
        ));
    }
    for (dim, update_dim) in operand.shape.iter().zip(update.shape.iter()) {
        if update_dim > dim {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
                format!(
                    "dynamic_update_slice update shape must be smaller than operand shape, got \
                     update shape {} for operand shape {}.",
                    python_tuple(&update.shape),
                    python_tuple(&operand.shape)
                ),
            ));
        }
    }
    Ok(shaped_with(
        &operand,
        operand.shape.clone(),
        operand.dtype,
        operand.weak_type,
    ))
}

/// Source `_reduce_shape_rule`/`_reduce_dtype_rule`/`_reduce_weak_type_rule`.
pub fn reduce_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &super::super::core::JaxprParams,
) -> Result<Vec<AbstractValueRef>, SourceError> {
    if avals.is_empty() || !avals.len().is_multiple_of(2) {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "reduce expects operands followed by initial values",
        ));
    }
    let half = avals.len() / 2;
    let mut operand_comparisons = Vec::with_capacity(half);
    let mut init_comparisons = Vec::with_capacity(half);
    for aval in &avals[..half] {
        operand_comparisons.push(operand_comparison(aval)?);
    }
    for aval in &avals[half..] {
        init_comparisons.push(operand_comparison(aval)?);
    }
    if init_comparisons.iter().any(|init| !init.shape.is_empty()) {
        let rendered = init_comparisons
            .iter()
            .map(|init| python_tuple(&init.shape))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::ValueError,
            format!("reduce found non-scalar initial value: [{rendered}]"),
        ));
    }
    for (operand, init) in operand_comparisons.iter().zip(init_comparisons.iter()) {
        if operand.dtype != init.dtype {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
                "reduce operand dtypes should match corresponding initial value dtypes, got \
                 operands and initial values with different dtypes",
            ));
        }
    }
    let dimensions = param_ints(params, "dimensions")?.unwrap_or_default();
    let mut out = Vec::with_capacity(half);
    for (operand, init) in operand_comparisons.iter().zip(init_comparisons.iter()) {
        let shape: Vec<BigInt> = operand
            .shape
            .iter()
            .enumerate()
            .filter(|(dim, _)| {
                !dimensions
                    .iter()
                    .any(|reduced| usize::try_from(reduced.clone()).ok() == Some(*dim))
            })
            .map(|(_, size)| size.clone())
            .collect();
        out.push(shaped_with(
            operand,
            shape,
            operand.dtype,
            operand.weak_type && init.weak_type,
        ));
    }
    Ok(out)
}

fn register_single_param_primitive(
    primitive: &Primitive,
    rule: impl Fn(
        &[&AbstractValueRef],
        &super::super::core::JaxprParams,
    ) -> Result<AbstractValueRef, SourceError>
    + Send
    + Sync
    + 'static,
) {
    register_param_abstract_eval(primitive, rule);
}

macro_rules! single_param_primitive {
    ($getter:ident, $static:ident, $name:literal, $rule:path) => {
        static $static: LazyLock<PrimitiveRef> = LazyLock::new(|| {
            let primitive = Primitive::new($name);
            register_single_param_primitive(&primitive, $rule);
            PrimitiveRef::new(primitive)
        });

        /// Source primitive binding.
        pub fn $getter() -> &'static PrimitiveRef {
            &$static
        }
    };
}

single_param_primitive!(
    concatenate_p,
    CONCATENATE_P,
    "concatenate",
    concatenate_abstract_eval
);
single_param_primitive!(pad_p, PAD_P, "pad", pad_abstract_eval);
single_param_primitive!(squeeze_p, SQUEEZE_P, "squeeze", squeeze_abstract_eval);
single_param_primitive!(slice_p, SLICE_P, "slice", slice_abstract_eval);
single_param_primitive!(
    dynamic_slice_p,
    DYNAMIC_SLICE_P,
    "dynamic_slice",
    dynamic_slice_abstract_eval
);
single_param_primitive!(
    dynamic_update_slice_p,
    DYNAMIC_UPDATE_SLICE_P,
    "dynamic_update_slice",
    dynamic_update_slice_abstract_eval
);

/// Source `reduce_p`.
pub fn reduce_p() -> &'static PrimitiveRef {
    static REDUCE_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("reduce");
        primitive.set_multiple_results(true);
        primitive.def_abstract_eval(std::sync::Arc::new(
            |args: &[CoreIrValue], params: &super::super::core::JaxprParams| {
                let mut avals = Vec::with_capacity(args.len());
                for arg in args {
                    avals.push(value_as_aval(arg)?);
                }
                let refs: Vec<&AbstractValueRef> = avals.iter().collect();
                let outs = reduce_abstract_eval(&refs, params).map_err(CoreIrError::Source)?;
                let items: Vec<super::super::tree_util::RustTreeValue> = outs
                    .into_iter()
                    .map(|aval| std::sync::Arc::new(aval) as super::super::tree_util::RustTreeValue)
                    .collect();
                Ok(std::sync::Arc::new(RustTreeTuple(items)) as CoreIrValue)
            },
        ));
        PrimitiveRef::new(primitive)
    });
    &REDUCE_P
}

/// Source `_reduce_op_shape_rule` validation: unique, in-range axes.
pub fn check_reduction_axes(
    shape: &[BigInt],
    dtype: DType,
    axes: &[BigInt],
) -> Result<(), SourceError> {
    let mut seen = std::collections::HashSet::new();
    if !axes.iter().all(|axis| seen.insert(axis.clone())) {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::ValueError,
            format!(
                "duplicate value in 'axes' of reduction: {}",
                python_tuple(axes)
            ),
        ));
    }
    let ndim = BigInt::from(shape.len());
    let out_of_bounds = axes
        .iter()
        .any(|axis| axis < &BigInt::from(0) || axis >= &ndim);
    if out_of_bounds {
        let operand = format!(
            "{}[{}]",
            utils::dtype_to_string(dtype),
            shape
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",")
        );
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::ValueError,
            format!(
                "reduction axes {} contains out-of-bounds indices for {}.",
                python_tuple(axes),
                operand
            ),
        ));
    }
    Ok(())
}

/// Source `_reduce_op_shape_rule`: unique in-range axes, ones removed.
pub fn reduce_op_shape_rule(
    comparison: &super::super::core::AvalComparison,
    axes: &[BigInt],
) -> Result<Vec<BigInt>, SourceError> {
    check_reduction_axes(&comparison.shape, comparison.dtype, axes)?;
    Ok(comparison
        .shape
        .iter()
        .enumerate()
        .filter(|(index, _)| !axes.iter().any(|axis| axis == &BigInt::from(*index)))
        .map(|(_, dim)| dim.clone())
        .collect())
}

macro_rules! reduce_op_primitive {
    ($getter:ident, $static:ident, $name:literal) => {
        /// Source reduction primitive binding.
        pub fn $getter() -> &'static PrimitiveRef {
            static $static: LazyLock<PrimitiveRef> = LazyLock::new(|| {
                let primitive = Primitive::new($name);
                register_single_param_primitive(&primitive, |avals, params| {
                    let comparison = operand_comparison(avals[0])?;
                    let axes = param_ints(params, "axes")?.unwrap_or_default();
                    let shape = reduce_op_shape_rule(&comparison, &axes)?;
                    Ok(shaped_with(
                        &comparison,
                        shape,
                        comparison.dtype,
                        comparison.weak_type,
                    ))
                });
                PrimitiveRef::new(primitive)
            });
            &$static
        }
    };
}

reduce_op_primitive!(reduce_sum_p, REDUCE_SUM_P, "reduce_sum");
reduce_op_primitive!(reduce_max_p, REDUCE_MAX_P, "reduce_max");
reduce_op_primitive!(reduce_min_p, REDUCE_MIN_P, "reduce_min");
reduce_op_primitive!(reduce_prod_p, REDUCE_PROD_P, "reduce_prod");
reduce_op_primitive!(reduce_and_p, REDUCE_AND_P, "reduce_and");
reduce_op_primitive!(reduce_or_p, REDUCE_OR_P, "reduce_or");

fn bind_reduce_op(
    primitive: &'static PrimitiveRef,
    operand: &super::super::core::CoreIrValue,
    axes: &[usize],
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        primitive,
        std::slice::from_ref(operand),
        host_params(vec![("axes", usizes(axes))]),
    )
}

/// `lax.reduce_sum`.
pub fn reduce_sum(
    operand: &super::super::core::CoreIrValue,
    axes: &[usize],
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    bind_reduce_op(reduce_sum_p(), operand, axes)
}

/// `lax.reduce_or`.
pub fn reduce_or(
    operand: &super::super::core::CoreIrValue,
    axes: &[usize],
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    bind_reduce_op(reduce_or_p(), operand, axes)
}

/// `lax.reduce_and`.
pub fn reduce_and(
    operand: &super::super::core::CoreIrValue,
    axes: &[usize],
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    bind_reduce_op(reduce_and_p(), operand, axes)
}

/// `lax.reduce_max`.
pub fn reduce_max(
    operand: &super::super::core::CoreIrValue,
    axes: &[usize],
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    bind_reduce_op(reduce_max_p(), operand, axes)
}

/// `lax.reduce_min`.
pub fn reduce_min(
    operand: &super::super::core::CoreIrValue,
    axes: &[usize],
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    bind_reduce_op(reduce_min_p(), operand, axes)
}

/// `lax.reduce_prod`.
pub fn reduce_prod(
    operand: &super::super::core::CoreIrValue,
    axes: &[usize],
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    bind_reduce_op(reduce_prod_p(), operand, axes)
}

// ---------------------------------------------------------------------------
// empty
// ---------------------------------------------------------------------------

/// Source `empty_p`.
pub fn empty_p() -> &'static PrimitiveRef {
    static EMPTY_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("empty");
        register_single_param_primitive(&primitive, |_avals, params| {
            let shape = param_ints(params, "shape")?
                .ok_or_else(|| {
                    SourceError::new(
                        super::super::core::SourceErrorClass::TypeError,
                        "empty requires a shape",
                    )
                })?;
            let dtype = param_dtype(params, "dtype")?.ok_or_else(|| {
                SourceError::new(
                    super::super::core::SourceErrorClass::TypeError,
                    "empty requires a dtype",
                )
            })?;
            let major_to_minor: Vec<usize> = (0..shape.len()).collect();
            let layout = super::super::layout::Layout::new(major_to_minor, None, 0);
            Ok(AbstractValueRef::new(
                super::super::core::ShapedArray::new_with(
                    shape,
                    dtype,
                    false,
                    None,
                    None,
                    super::super::core::MemorySpace::Device,
                    Some(Arc::new(layout) as CoreIrValue),
                ),
            ))
        });
        PrimitiveRef::new(primitive)
    });
    &EMPTY_P
}

/// `lax.empty`: an array of possibly uninitialized values.
///
/// The host provider initializes the storage to zeros; the source leaves the
/// initialization backend-defined, so shape/dtype/layout are the contract.
pub fn empty(
    shape: &[usize],
    dtype: DType,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        empty_p(),
        &[],
        host_params(vec![
            ("shape", usizes(shape)),
            (
                "dtype",
                Arc::new(dtype) as super::super::core::CoreIrValue,
            ),
        ]),
    )
}

// ---------------------------------------------------------------------------
// Clamp, split and iota
// ---------------------------------------------------------------------------

/// Source `_clamp_shape_rule`/`_clamp_dtype_rule`.
pub fn clamp_abstract_eval(avals: &[&AbstractValueRef]) -> Result<AbstractValueRef, SourceError> {
    if avals.len() != 3 {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "clamp requires min, operand and max",
        ));
    }
    let minimum = operand_comparison(avals[0])?;
    let operand = operand_comparison(avals[1])?;
    let maximum = operand_comparison(avals[2])?;
    if minimum.dtype != operand.dtype || maximum.dtype != operand.dtype {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "lax.clamp requires arguments to have the same dtypes, got {}, {}, {}.",
                utils::dtype_to_string(minimum.dtype),
                utils::dtype_to_string(operand.dtype),
                utils::dtype_to_string(maximum.dtype)
            ),
        ));
    }
    if !minimum.shape.is_empty() && minimum.shape != operand.shape {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "clamp requires min.shape == operand.shape or min.shape == (), got \
                 min.shape={}, operand.shape={}.",
                python_tuple(&minimum.shape),
                python_tuple(&operand.shape)
            ),
        ));
    }
    if !maximum.shape.is_empty() && maximum.shape != operand.shape {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "clamp requires max.shape == operand.shape or max.shape == (), got \
                 max.shape={}, operand.shape={}.",
                python_tuple(&maximum.shape),
                python_tuple(&operand.shape)
            ),
        ));
    }
    let weak = minimum.weak_type && operand.weak_type && maximum.weak_type;
    Ok(shaped_with(
        &operand,
        operand.shape.clone(),
        operand.dtype,
        weak,
    ))
}

/// Source `clamp_p`.
pub fn clamp_p() -> &'static PrimitiveRef {
    static CLAMP_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("clamp");
        utils::register_standard_abstract_eval(
            &primitive,
            "clamp",
            |avals| {
                clamp_abstract_eval(avals).and_then(|_| {
                    let operand = avals[1].comparison().ok_or_else(|| {
                        SourceError::new(
                            super::super::core::SourceErrorClass::TypeError,
                            "clamp requires shaped avals",
                        )
                    })?;
                    Ok(operand.shape)
                })
            },
            |avals| {
                let operand = avals[1].comparison().ok_or_else(|| {
                    SourceError::new(
                        super::super::core::SourceErrorClass::TypeError,
                        "clamp requires shaped avals",
                    )
                })?;
                Ok(operand.dtype)
            },
        );
        PrimitiveRef::new(primitive)
    });
    &CLAMP_P
}

/// Source `_split_shape_rule`.
pub fn split_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &super::super::core::JaxprParams,
) -> Result<Vec<AbstractValueRef>, SourceError> {
    let operand = operand_comparison(avals[0])?;
    let sizes = param_ints(params, "sizes")?.ok_or_else(|| {
        SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "split requires a sizes parameter",
        )
    })?;
    let axis = param_int(params, "axis")?.unwrap_or_else(|| BigInt::from(0));
    if sizes.iter().any(|size| *size < BigInt::from(0)) {
        let rendered = format!(
            "[{}]",
            sizes
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        );
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::ValueError,
            format!("Sizes passed to split must be nonnegative, got {rendered}"),
        ));
    }
    let axis = usize::try_from(axis.clone()).unwrap_or(usize::MAX);
    if axis >= operand.shape.len() {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::ValueError,
            format!(
                "split axis {axis} is out of bounds for operand shape {}",
                python_tuple(&operand.shape)
            ),
        ));
    }
    let total: BigInt = sizes.iter().sum();
    if operand.shape[axis] != total {
        let rendered_shape = format!(
            "[{}]",
            operand
                .shape
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        );
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::ValueError,
            format!(
                "Sum of sizes {total} must be equal to dimension {axis} of the operand shape \
                 {rendered_shape}"
            ),
        ));
    }
    let mut out = Vec::with_capacity(sizes.len());
    for size in &sizes {
        let mut shape = operand.shape.clone();
        shape[axis] = size.clone();
        out.push(shaped_with(
            &operand,
            shape,
            operand.dtype,
            operand.weak_type,
        ));
    }
    Ok(out)
}

/// Source `split_p` (multiple results).
pub fn split_p() -> &'static PrimitiveRef {
    static SPLIT_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("split");
        primitive.set_multiple_results(true);
        primitive.def_abstract_eval(std::sync::Arc::new(
            |args: &[CoreIrValue], params: &super::super::core::JaxprParams| {
                let mut avals = Vec::with_capacity(args.len());
                for arg in args {
                    avals.push(value_as_aval(arg)?);
                }
                let refs: Vec<&AbstractValueRef> = avals.iter().collect();
                let outs = split_abstract_eval(&refs, params).map_err(CoreIrError::Source)?;
                let items: Vec<super::super::tree_util::RustTreeValue> = outs
                    .into_iter()
                    .map(|aval| std::sync::Arc::new(aval) as super::super::tree_util::RustTreeValue)
                    .collect();
                Ok(std::sync::Arc::new(RustTreeTuple(items)) as CoreIrValue)
            },
        ));
        PrimitiveRef::new(primitive)
    });
    &SPLIT_P
}

/// Source `_iota_abstract_eval`.
pub fn iota_abstract_eval(
    params: &super::super::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let shape = param_ints(params, "shape")?.ok_or_else(|| {
        SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "iota requires a shape parameter",
        )
    })?;
    let dtype = param_dtype(params, "dtype")?.ok_or_else(|| {
        SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "iota requires a dtype parameter",
        )
    })?;
    if !matches!(
        dtype.kind(),
        DTypeKind::SignedInteger
            | DTypeKind::UnsignedInteger
            | DTypeKind::RealFloating
            | DTypeKind::ComplexFloating
    ) {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "iota does not accept dtype {dtype}. Accepted dtypes are subtypes of \
                 signedinteger, unsignedinteger, floating, complexfloating."
            ),
        ));
    }
    let dimension = param_int(params, "dimension")?.unwrap_or_else(|| BigInt::from(0));
    let dimension_index = usize::try_from(dimension.clone()).unwrap_or(usize::MAX);
    if dimension_index >= shape.len() {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::ValueError,
            format!(
                "iota dimension must be between 0 and len(shape), got dimension={dimension} for \
                 shape={}",
                python_tuple(&shape)
            ),
        ));
    }
    Ok(AbstractValueRef::new(super::super::core::ShapedArray::new(
        shape, dtype, false,
    )))
}

/// Source `iota_p`.
pub fn iota_p() -> &'static PrimitiveRef {
    static IOTA_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("iota");
        primitive.def_abstract_eval(std::sync::Arc::new(
            |_args: &[CoreIrValue], params: &super::super::core::JaxprParams| {
                let out = iota_abstract_eval(params).map_err(CoreIrError::Source)?;
                Ok(std::sync::Arc::new(out) as CoreIrValue)
            },
        ));
        PrimitiveRef::new(primitive)
    });
    &IOTA_P
}

// ---------------------------------------------------------------------------
// Public primitive bindings (`lax.abs`, `lax.add`, `lax.reshape`, ...)
//
// The source functions dispatch to the current trace. Until trace-context
// dispatch exists in this port, these bindings execute through the host-array
// evaluation seam, which keeps one implementation of each primitive's
// parameters and result packing.
// ---------------------------------------------------------------------------

pub(crate) fn host_params(
    entries: Vec<(&str, super::super::core::CoreIrValue)>,
) -> super::super::core::JaxprParams {
    Arc::new(RwLock::new(
        entries
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect(),
    ))
}

pub(crate) fn usizes(values: &[usize]) -> super::super::core::CoreIrValue {
    Arc::new(super::super::tree_util::RustTreeTuple(
        values
            .iter()
            .map(|value| {
                Arc::new(num_bigint::BigInt::from(*value)) as super::super::core::CoreIrValue
            })
            .collect(),
    )) as super::super::core::CoreIrValue
}

fn signed(values: &[isize]) -> super::super::core::CoreIrValue {
    Arc::new(super::super::tree_util::RustTreeTuple(
        values
            .iter()
            .map(|value| {
                Arc::new(num_bigint::BigInt::from(*value)) as super::super::core::CoreIrValue
            })
            .collect(),
    )) as super::super::core::CoreIrValue
}


macro_rules! lax_unary {
    ($($name:ident => $prim:ident),* $(,)?) => {
        $(
            pub fn $name(operand: &super::super::core::CoreIrValue) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
                crate::_src::numpy::lax_numpy::apply($prim(), std::slice::from_ref(operand), super::super::core::JaxprParams::default())
            }
        )*
    };
}

macro_rules! lax_binary {
    ($($name:ident => $prim:ident),* $(,)?) => {
        $(
            pub fn $name(lhs: &super::super::core::CoreIrValue, rhs: &super::super::core::CoreIrValue) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
                crate::_src::numpy::lax_numpy::apply($prim(), &[lhs.clone(), rhs.clone()], super::super::core::JaxprParams::default())
            }
        )*
    };
}

lax_unary!(
    abs => abs_p,
    neg => neg_p,
    sign => sign_p,
    square => square_p,
    reciprocal => reciprocal_p,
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
    round => round_p,
    sin => sin_p,
    cos => cos_p,
    tan => tan_p,
    asin => asin_p,
    acos => acos_p,
    atan => atan_p,
    sinh => sinh_p,
    cosh => cosh_p,
    tanh => tanh_p,
    not => not_p,
    bitwise_not => bitwise_not_p,
    is_finite => is_finite_p,
    conj => conj_p,
    real => real_p,
    imag => imag_p,
    logistic => logistic_p,
);

lax_binary!(
    add => add_p,
    sub => sub_p,
    mul => mul_p,
    div => div_p,
    rem => rem_p,
    max => max_p,
    min => min_p,
    pow => pow_p,
    eq => eq_p,
    ne => ne_p,
    ge => ge_p,
    gt => gt_p,
    le => le_p,
    lt => lt_p,
    bitwise_and => and_p,
    bitwise_or => or_p,
    bitwise_xor => xor_p,
    atan2 => atan2_p,
);

/// Source `_complex_dtype`: `(zeros(dtype) + zeros(complex64)).dtype`.
fn complex_dtype_rule(avals: &[&AbstractValueRef]) -> Result<DType, SourceError> {
    // `_complex_elem_types = {np.float32, np.float64}`.
    for (index, aval) in avals.iter().enumerate() {
        let dtype = aval
            .comparison()
            .map(|comparison| comparison.dtype)
            .ok_or_else(|| {
                SourceError::new(
                    super::super::core::SourceErrorClass::TypeError,
                    "Attempting to pass an unexpected type to primitive complex",
                )
            })?;
        if !matches!(dtype, DType::Float32 | DType::Float64) {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
                format!(
                    "complex does not accept dtype {} at position {index}. Accepted dtypes at \
                     position {index} are subtypes of float32, float64.",
                    utils::dtype_to_string(dtype)
                ),
            ));
        }
    }
    utils::check_same_dtypes("complex", avals)?;
    Ok(match input_dtype(&avals[..1])? {
        DType::Float64 => DType::Complex128,
        _ => DType::Complex64,
    })
}

/// Source `complex_p`.
pub fn complex_p() -> &'static PrimitiveRef {
    static COMPLEX_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("complex");
        utils::register_standard_abstract_eval(
            &primitive,
            "complex",
            |avals| utils::broadcasting_shape_rule("complex", avals),
            complex_dtype_rule,
        );
        PrimitiveRef::new(primitive)
    });
    &COMPLEX_P
}

/// `lax.complex`: elementwise `x + jy`.
pub fn complex(
    x: &super::super::core::CoreIrValue,
    y: &super::super::core::CoreIrValue,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        complex_p(),
        &[x.clone(), y.clone()],
        super::super::core::JaxprParams::default(),
    )
}

/// `lax.convert_element_type`.
pub fn convert_element_type(
    operand: &super::super::core::CoreIrValue,
    new_dtype: DType,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        convert_element_type_p(),
        std::slice::from_ref(operand),
        host_params(vec![(
            "new_dtype",
            Arc::new(new_dtype) as super::super::core::CoreIrValue,
        )]),
    )
}

/// `lax.reshape`.
pub fn reshape(
    operand: &super::super::core::CoreIrValue,
    new_sizes: &[isize],
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        reshape_p(),
        std::slice::from_ref(operand),
        host_params(vec![("new_sizes", signed(new_sizes))]),
    )
}

/// `lax.transpose`.
pub fn transpose(
    operand: &super::super::core::CoreIrValue,
    permutation: &[usize],
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        transpose_p(),
        std::slice::from_ref(operand),
        host_params(vec![("permutation", usizes(permutation))]),
    )
}

/// `lax.broadcast_in_dim`.
pub fn broadcast_in_dim(
    operand: &super::super::core::CoreIrValue,
    shape: &[usize],
    broadcast_dimensions: &[usize],
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        broadcast_in_dim_p(),
        std::slice::from_ref(operand),
        host_params(vec![
            ("shape", usizes(shape)),
            ("broadcast_dimensions", usizes(broadcast_dimensions)),
        ]),
    )
}

/// `lax.concatenate`.
pub fn concatenate(
    operands: &[super::super::core::CoreIrValue],
    dimension: usize,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        concatenate_p(),
        operands,
        host_params(vec![(
            "dimension",
            Arc::new(num_bigint::BigInt::from(dimension)) as super::super::core::CoreIrValue,
        )]),
    )
}

/// `lax.squeeze`.
pub fn squeeze(
    operand: &super::super::core::CoreIrValue,
    dimensions: &[usize],
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        squeeze_p(),
        std::slice::from_ref(operand),
        host_params(vec![("dimensions", usizes(dimensions))]),
    )
}

/// `lax.clamp` (source argument order is `min, x, max`).
pub fn clamp(
    min: &super::super::core::CoreIrValue,
    operand: &super::super::core::CoreIrValue,
    max: &super::super::core::CoreIrValue,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    // Source `lax.clamp` binds `clamp_p` directly; the primitive's dtype rule
    // requires all three arguments to have the same dtype.
    crate::_src::numpy::lax_numpy::apply(
        clamp_p(),
        &[min.clone(), operand.clone(), max.clone()],
        super::super::core::JaxprParams::default(),
    )
}

/// `lax.select` (two-case form).
pub fn select(
    pred: &super::super::core::CoreIrValue,
    on_true: &super::super::core::CoreIrValue,
    on_false: &super::super::core::CoreIrValue,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        select_p(),
        &[pred.clone(), on_false.clone(), on_true.clone()],
        super::super::core::JaxprParams::default(),
    )
}

/// `lax.slice`.
pub fn slice(
    operand: &super::super::core::CoreIrValue,
    start_indices: &[usize],
    limit_indices: &[usize],
    strides: Option<&[usize]>,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    let mut entries = vec![
        ("start_indices", usizes(start_indices)),
        ("limit_indices", usizes(limit_indices)),
    ];
    if let Some(strides) = strides {
        entries.push(("strides", usizes(strides)));
    }
    crate::_src::numpy::lax_numpy::apply(
        slice_p(),
        std::slice::from_ref(operand),
        host_params(entries),
    )
}

/// `lax.rev`.
pub fn rev(
    operand: &super::super::core::CoreIrValue,
    dimensions: &[usize],
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        rev_p(),
        std::slice::from_ref(operand),
        host_params(vec![("dimensions", usizes(dimensions))]),
    )
}

// ---------------------------------------------------------------------------
// dot_general
// ---------------------------------------------------------------------------

/// Dimension numbers shared with `lax_reference::dot_general`.
pub type DotDimensionNumbers = ((Vec<usize>, Vec<usize>), (Vec<usize>, Vec<usize>));

fn tuple_items(
    value: &super::super::core::CoreIrValue,
) -> Option<Vec<super::super::core::CoreIrValue>> {
    let any = &**value as &dyn Any;
    any.downcast_ref::<super::super::tree_util::RustTreeTuple>()
        .map(|tuple| tuple.0.clone())
        .or_else(|| {
            any.downcast_ref::<super::super::tree_util::RustTreeList>()
                .map(|list| list.0.clone())
        })
}

fn read_ints(value: &super::super::core::CoreIrValue) -> Option<Vec<usize>> {
    let items = tuple_items(value)?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let any = &*item as &dyn Any;
        let value = any
            .downcast_ref::<BigInt>()
            .cloned()
            .or_else(|| any.downcast_ref::<i64>().map(|value| BigInt::from(*value)))?;
        out.push(usize::try_from(value).ok()?);
    }
    Some(out)
}

fn read_dim_pair(value: &super::super::core::CoreIrValue) -> Option<(Vec<usize>, Vec<usize>)> {
    let items = tuple_items(value)?;
    if items.len() != 2 {
        return None;
    }
    Some((read_ints(&items[0])?, read_ints(&items[1])?))
}

/// Decode the `dimension_numbers` primitive parameter.
pub fn param_dimension_numbers(
    params: &super::super::core::JaxprParams,
) -> Result<DotDimensionNumbers, super::super::core::SourceError> {
    let bad = || {
        super::super::core::SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "dot_general requires dimension_numbers as ((lhs_contracting, rhs_contracting), \
             (lhs_batch, rhs_batch))",
        )
    };
    let value = read_param(params, "dimension_numbers").ok_or_else(bad)?;
    let outer = tuple_items(&value).ok_or_else(bad)?;
    if outer.len() != 2 {
        return Err(bad());
    }
    Ok((
        read_dim_pair(&outer[0]).ok_or_else(bad)?,
        read_dim_pair(&outer[1]).ok_or_else(bad)?,
    ))
}

fn dot_general_result_dtype(
    lhs: DType,
    rhs: DType,
) -> Result<DType, super::super::core::SourceError> {
    // XLA ordering: complex, max exponent, mantissa bits, bit width, signedness.
    fn properties(dtype: DType) -> (bool, i32, i32, u16, bool) {
        let bits = super::super::dtypes::itemsize_bits(dtype).unwrap_or(0);
        match dtype {
            DType::Float16 => (false, 15, 10, bits, true),
            DType::Bfloat16 => (false, 127, 7, bits, true),
            DType::Float32 => (false, 127, 23, bits, true),
            DType::Float64 => (false, 1023, 52, bits, true),
            DType::Complex64 => (true, 127, 23, bits, true),
            DType::Complex128 => (true, 1023, 52, bits, true),
            other => (
                false,
                -1,
                -1,
                bits,
                !matches!(
                    other,
                    DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64 | DType::Bool
                ),
            ),
        }
    }
    let lhs_props = properties(lhs);
    let rhs_props = properties(rhs);
    if lhs_props > rhs_props {
        Ok(lhs)
    } else if rhs_props > lhs_props {
        Ok(rhs)
    } else if lhs != rhs {
        Err(super::super::core::SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!("dot_general argument type error: {lhs}, {rhs}"),
        ))
    } else {
        Ok(lhs)
    }
}

/// Source `_dot_general_shape_rule` and `_dot_general_dtype_rule`.
pub fn dot_general_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &super::super::core::JaxprParams,
) -> Result<AbstractValueRef, super::super::core::SourceError> {
    if avals.len() != 2 {
        return Err(super::super::core::SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "dot_general requires two operands",
        ));
    }
    let ((lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch)) =
        param_dimension_numbers(params)?;
    let lhs_cmp = operand_comparison(avals[0])?;
    let rhs_cmp = operand_comparison(avals[1])?;
    let lhs_shape: Vec<usize> = lhs_cmp
        .shape
        .iter()
        .map(|dim| usize::try_from(dim.clone()).unwrap_or(usize::MAX))
        .collect();
    let rhs_shape: Vec<usize> = rhs_cmp
        .shape
        .iter()
        .map(|dim| usize::try_from(dim.clone()).unwrap_or(usize::MAX))
        .collect();
    let ndim_error = |name: &str, batch: &[usize], contracting: &[usize], rank: usize| {
        super::super::core::SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "dot_general requires {name} dimension numbers to be nonnegative and less \
                 than the number of axes of the {name} value, got {name}_batch of {batch:?} \
                 and {name}_contracting of {contracting:?} for {name} of rank {rank}"
            ),
        )
    };
    for &dim in lhs_contracting.iter().chain(lhs_batch.iter()) {
        if dim >= lhs_shape.len() {
            return Err(ndim_error(
                "lhs",
                &lhs_batch,
                &lhs_contracting,
                lhs_shape.len(),
            ));
        }
    }
    for &dim in rhs_contracting.iter().chain(rhs_batch.iter()) {
        if dim >= rhs_shape.len() {
            return Err(ndim_error(
                "rhs",
                &rhs_batch,
                &rhs_contracting,
                rhs_shape.len(),
            ));
        }
    }
    if lhs_batch.len() != rhs_batch.len() {
        return Err(super::super::core::SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "dot_general requires equal numbers of lhs_batch and rhs_batch dimensions, \
                 got lhs_batch {lhs_batch:?} and rhs_batch {rhs_batch:?}."
            ),
        ));
    }
    let distinct = |values: &[usize]| {
        let mut set = std::collections::HashSet::new();
        values.iter().all(|value| set.insert(*value))
    };
    for (name, values) in [
        ("lhs batch", &lhs_batch),
        ("rhs batch", &rhs_batch),
        ("lhs contracting", &lhs_contracting),
        ("rhs contracting", &rhs_contracting),
    ] {
        if !distinct(values) {
            return Err(super::super::core::SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
                format!("dot_general requires {name} dimensions to be distinct, got {values:?}."),
            ));
        }
    }
    if lhs_batch.iter().any(|dim| lhs_contracting.contains(dim)) {
        return Err(super::super::core::SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "dot_general requires lhs batch dimensions to be disjoint from contracting \
                 dimensions, got lhs_batch {lhs_batch:?} and lhs_contracting {lhs_contracting:?}."
            ),
        ));
    }
    if rhs_batch.iter().any(|dim| rhs_contracting.contains(dim)) {
        return Err(super::super::core::SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "dot_general requires rhs batch dimensions to be disjoint from contracting \
                 dimensions, got rhs_batch {rhs_batch:?} and rhs_contracting {rhs_contracting:?}."
            ),
        ));
    }
    let lhs_batch_shape: Vec<usize> = lhs_batch.iter().map(|dim| lhs_shape[*dim]).collect();
    let rhs_batch_shape: Vec<usize> = rhs_batch.iter().map(|dim| rhs_shape[*dim]).collect();
    if lhs_batch_shape != rhs_batch_shape {
        return Err(super::super::core::SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "dot_general requires lhs batch dimensions and rhs batch dimensions to have \
                 the same shape, got {lhs_batch_shape:?} and {rhs_batch_shape:?}."
            ),
        ));
    }
    let lhs_contract_shape: Vec<usize> =
        lhs_contracting.iter().map(|dim| lhs_shape[*dim]).collect();
    let rhs_contract_shape: Vec<usize> =
        rhs_contracting.iter().map(|dim| rhs_shape[*dim]).collect();
    if lhs_contract_shape != rhs_contract_shape {
        return Err(super::super::core::SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "dot_general requires contracting dimensions to have the same shape, got \
                 {lhs_contract_shape:?} and {rhs_contract_shape:?}."
            ),
        ));
    }
    let mut result_shape = lhs_batch_shape;
    for (dim, size) in lhs_shape.iter().enumerate() {
        if !lhs_contracting.contains(&dim) && !lhs_batch.contains(&dim) {
            result_shape.push(*size);
        }
    }
    for (dim, size) in rhs_shape.iter().enumerate() {
        if !rhs_contracting.contains(&dim) && !rhs_batch.contains(&dim) {
            result_shape.push(*size);
        }
    }
    let dtype = dot_general_result_dtype(lhs_cmp.dtype, rhs_cmp.dtype)?;
    Ok(shaped_with(
        &lhs_cmp,
        result_shape.iter().map(|dim| BigInt::from(*dim)).collect(),
        dtype,
        lhs_cmp.weak_type && rhs_cmp.weak_type,
    ))
}

/// Source `dot_general_p`.
pub fn dot_general_p() -> &'static PrimitiveRef {
    static DOT_GENERAL_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("dot_general");
        primitive.def_abstract_eval(Arc::new(|args, params| {
            let avals: Vec<&AbstractValueRef> = args
                .iter()
                .map(|arg| {
                    arg.downcast_ref::<AbstractValueRef>().ok_or_else(|| {
                        CoreIrError::Source(super::super::core::SourceError::new(
                            super::super::core::SourceErrorClass::TypeError,
                            "dot_general abstract evaluation requires operand avals",
                        ))
                    })
                })
                .collect::<Result<_, _>>()?;
            let out = dot_general_abstract_eval(&avals, params).map_err(CoreIrError::Source)?;
            Ok(Arc::new(out) as CoreIrValue)
        }));
        PrimitiveRef::new(primitive)
    });
    &DOT_GENERAL_P
}

fn dimension_numbers_value(dims: &DotDimensionNumbers) -> super::super::core::CoreIrValue {
    let pair = |lhs: &[usize], rhs: &[usize]| {
        Arc::new(super::super::tree_util::RustTreeTuple(vec![
            usizes(lhs),
            usizes(rhs),
        ])) as super::super::core::CoreIrValue
    };
    Arc::new(super::super::tree_util::RustTreeTuple(vec![
        pair(&dims.0.0, &dims.0.1),
        pair(&dims.1.0, &dims.1.1),
    ])) as super::super::core::CoreIrValue
}

/// Shape + dtype of any operand kind (host array, device array or tracer) for shape rules
/// that run before binding (e.g. `dot_general`).
fn host_aval(
    value: &super::super::core::CoreIrValue,
) -> Result<AbstractValueRef, super::super::core::CoreIrError> {
    let shape = super::eval::host_shape(value)?;
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(value)?;
    Ok(AbstractValueRef::new(super::super::core::ShapedArray::new(
        shape.iter().map(|dim| BigInt::from(*dim)).collect(),
        dtype,
        false,
    )))
}

/// `lax.dot_general`.
pub fn dot_general(
    lhs: &super::super::core::CoreIrValue,
    rhs: &super::super::core::CoreIrValue,
    dimension_numbers: &DotDimensionNumbers,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    // Run the source shape/dtype rule first so eager callers see the same
    // diagnostics as traced callers.
    let params = host_params(vec![(
        "dimension_numbers",
        dimension_numbers_value(dimension_numbers),
    )]);
    let lhs_aval = host_aval(lhs)?;
    let rhs_aval = host_aval(rhs)?;
    dot_general_abstract_eval(&[&lhs_aval, &rhs_aval], &params)
        .map_err(super::super::core::CoreIrError::Source)?;
    crate::_src::numpy::lax_numpy::apply(dot_general_p(), &[lhs.clone(), rhs.clone()], params)
}

/// `lax.dot` with the source's default dimension numbers for simple products.
pub fn dot(
    lhs: &super::super::core::CoreIrValue,
    rhs: &super::super::core::CoreIrValue,
    dimension_numbers: Option<&DotDimensionNumbers>,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    let dims = match dimension_numbers {
        Some(dims) => dims.clone(),
        None => {
            let lhs_rank = super::eval::host_shape(lhs)?;
            let rhs_rank = super::eval::host_shape(rhs)?;
            if !(1..=2).contains(&lhs_rank.len())
                || !(1..=2).contains(&rhs_rank.len())
                || lhs_rank[lhs_rank.len() - 1] != rhs_rank[0]
            {
                return Err(super::super::core::CoreIrError::Source(
                    super::super::core::SourceError::new(
                        super::super::core::SourceErrorClass::ValueError,
                        format!(
                            "jax.lax.dot: dimension_numbers must be specified when not \
                             performing simple un-batched matrix-matrix, matrix-vector, or \
                             vector-vector products; got lhs_shape={lhs_rank:?} rhs_shape={rhs_rank:?}"
                        ),
                    ),
                ));
            }
            (
                (vec![lhs_rank.len() - 1], vec![0]),
                (Vec::new(), Vec::new()),
            )
        }
    };
    dot_general(lhs, rhs, &dims)
}

/// `lax.pad` with a constant padding value and per-dimension
/// `(low, high, interior)` triples.
pub fn pad(
    operand: &super::super::core::CoreIrValue,
    padding_value: &super::super::core::CoreIrValue,
    padding_config: &[(isize, isize, isize)],
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    let config = Arc::new(super::super::tree_util::RustTreeTuple(
        padding_config
            .iter()
            .map(|(low, high, interior)| {
                Arc::new(super::super::tree_util::RustTreeTuple(vec![
                    Arc::new(BigInt::from(*low)) as super::super::core::CoreIrValue,
                    Arc::new(BigInt::from(*high)) as super::super::core::CoreIrValue,
                    Arc::new(BigInt::from(*interior)) as super::super::core::CoreIrValue,
                ])) as super::super::core::CoreIrValue
            })
            .collect(),
    )) as super::super::core::CoreIrValue;
    crate::_src::numpy::lax_numpy::apply(
        pad_p(),
        &[operand.clone(), padding_value.clone()],
        host_params(vec![("padding_config", config)]),
    )
}

/// `lax.iota`.
pub fn iota(
    dtype: DType,
    shape: &[usize],
    dimension: usize,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        iota_p(),
        &[],
        host_params(vec![
            ("dtype", Arc::new(dtype) as super::super::core::CoreIrValue),
            ("shape", usizes(shape)),
            (
                "dimension",
                Arc::new(BigInt::from(dimension)) as super::super::core::CoreIrValue,
            ),
        ]),
    )
}

// ---------------------------------------------------------------------------
// argmin / argmax
// ---------------------------------------------------------------------------

fn argminmax_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &super::super::core::JaxprParams,
    name: &str,
) -> Result<AbstractValueRef, super::super::core::SourceError> {
    let axes = param_ints(params, "axes")?.ok_or_else(|| {
        super::super::core::SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!("{name} requires axes"),
        )
    })?;
    if axes.len() != 1 {
        return Err(super::super::core::SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!("{name} requires exactly one axis"),
        ));
    }
    let index_dtype = param_dtype(params, "index_dtype")?.ok_or_else(|| {
        super::super::core::SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!("{name} requires index_dtype"),
        )
    })?;
    if !matches!(
        index_dtype.kind(),
        DTypeKind::SignedInteger | DTypeKind::UnsignedInteger
    ) {
        return Err(super::super::core::SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!("index_dtype must be an integer type, but got {index_dtype}"),
        ));
    }
    let cmp = operand_comparison(avals[0])?;
    let axis = usize::try_from(axes[0].clone()).map_err(|_| {
        super::super::core::SourceError::new(
            super::super::core::SourceErrorClass::ValueError,
            format!("Invalid axis {} for operand shape {:?}", axes[0], cmp.shape),
        )
    })?;
    if axis >= cmp.shape.len() {
        return Err(super::super::core::SourceError::new(
            super::super::core::SourceErrorClass::ValueError,
            format!("Invalid axis {axis} for operand shape {:?}", cmp.shape),
        ));
    }
    if cmp.shape[axis] < BigInt::from(1) {
        return Err(super::super::core::SourceError::new(
            super::super::core::SourceErrorClass::ValueError,
            format!(
                "argmin and argmax require non-empty reduced dimension. operand.shape={:?} axis={axis}",
                cmp.shape
            ),
        ));
    }
    let mut out_shape = cmp.shape.clone();
    out_shape.remove(axis);
    Ok(AbstractValueRef::new(super::super::core::ShapedArray::new(
        out_shape,
        index_dtype,
        false,
    )))
}

macro_rules! argminmax_primitive {
    ($getter:ident, $static:ident, $name:literal) => {
        pub fn $getter() -> &'static PrimitiveRef {
            static $static: LazyLock<PrimitiveRef> = LazyLock::new(|| {
                let primitive = Primitive::new($name);
                primitive.def_abstract_eval(Arc::new(|args, params| {
                    let avals: Vec<&AbstractValueRef> = args
                        .iter()
                        .map(|arg| {
                            arg.downcast_ref::<AbstractValueRef>().ok_or_else(|| {
                                CoreIrError::Source(super::super::core::SourceError::new(
                                    super::super::core::SourceErrorClass::TypeError,
                                    concat!($name, " requires operand avals"),
                                ))
                            })
                        })
                        .collect::<Result<_, _>>()?;
                    let out = argminmax_abstract_eval(&avals, params, $name)
                        .map_err(CoreIrError::Source)?;
                    Ok(Arc::new(out) as CoreIrValue)
                }));
                PrimitiveRef::new(primitive)
            });
            &$static
        }
    };
}

argminmax_primitive!(argmin_p, ARGMIN_P, "argmin");
argminmax_primitive!(argmax_p, ARGMAX_P, "argmax");

fn index_dtype_value(dtype: DType) -> super::super::core::CoreIrValue {
    Arc::new(dtype) as super::super::core::CoreIrValue
}

/// `lax.argmax`.
pub fn argmax(
    operand: &super::super::core::CoreIrValue,
    axis: isize,
    index_dtype: DType,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    let params = host_params(vec![
        ("axes", signed(&[axis])),
        ("index_dtype", index_dtype_value(index_dtype)),
    ]);
    let operand_aval = host_aval(operand)?;
    argminmax_abstract_eval(&[&operand_aval], &params, "argmax")
        .map_err(super::super::core::CoreIrError::Source)?;
    crate::_src::numpy::lax_numpy::apply(argmax_p(), std::slice::from_ref(operand), params)
}

/// `lax.argmin`.
pub fn argmin(
    operand: &super::super::core::CoreIrValue,
    axis: isize,
    index_dtype: DType,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    let params = host_params(vec![
        ("axes", signed(&[axis])),
        ("index_dtype", index_dtype_value(index_dtype)),
    ]);
    let operand_aval = host_aval(operand)?;
    argminmax_abstract_eval(&[&operand_aval], &params, "argmin")
        .map_err(super::super::core::CoreIrError::Source)?;
    crate::_src::numpy::lax_numpy::apply(argmin_p(), std::slice::from_ref(operand), params)
}

// ---------------------------------------------------------------------------
// Sort
// ---------------------------------------------------------------------------

/// Source `_sort_abstract_eval`: equal shapes across operands, `num_keys`
/// between 1 and the operand count, and the same shape/dtype outputs.
pub fn sort_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &super::super::core::JaxprParams,
) -> Result<Vec<AbstractValueRef>, SourceError> {
    if avals.is_empty() {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "Sort requires at least one operand",
        ));
    }
    let first = operand_comparison(avals[0])?;
    for aval in &avals[1..] {
        let comparison = operand_comparison(aval)?;
        if comparison.shape != first.shape {
            let shapes = avals
                .iter()
                .map(|aval| {
                    operand_comparison(aval).map(|comparison| python_tuple(&comparison.shape))
                })
                .collect::<Result<Vec<_>, _>>()?
                .join(" ");
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
                format!("Arguments to sort must have equal shapes, got: {shapes}"),
            ));
        }
    }
    let num_keys = param_int(params, "num_keys")?
        .map(|value| value.to_string().parse::<usize>().unwrap_or(1))
        .unwrap_or(1);
    if num_keys == 0 || num_keys > avals.len() {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::ValueError,
            format!(
                "num_keys={num_keys} must be between 1 and len(operand)={}",
                avals.len()
            ),
        ));
    }
    let dimension = param_int(params, "dimension")?
        .map(|value| value.to_string().parse::<isize>().unwrap_or(-1))
        .unwrap_or(-1);
    let rank = first.shape.len() as isize;
    if rank == 0 || dimension < -rank || dimension >= rank {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::ValueError,
            format!("sort: dimension {dimension} is out of bounds for array of rank {rank}"),
        ));
    }
    Ok(avals.iter().map(|aval| (*aval).clone()).collect())
}

/// Source `sort_p` (variadic; multiple results).
pub fn sort_p() -> &'static PrimitiveRef {
    static SORT_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("sort");
        primitive.set_multiple_results(true);
        primitive.def_abstract_eval(std::sync::Arc::new(
            |args: &[CoreIrValue], params: &super::super::core::JaxprParams| {
                let mut avals = Vec::with_capacity(args.len());
                for arg in args {
                    avals.push(value_as_aval(arg)?);
                }
                let refs: Vec<&AbstractValueRef> = avals.iter().collect();
                let outs = sort_abstract_eval(&refs, params).map_err(CoreIrError::Source)?;
                let items: Vec<CoreIrValue> = outs
                    .into_iter()
                    .map(|aval| std::sync::Arc::new(aval) as CoreIrValue)
                    .collect();
                Ok(std::sync::Arc::new(super::super::core::JaxprTuple::new(items)) as CoreIrValue)
            },
        ));
        PrimitiveRef::new(primitive)
    });
    &SORT_P
}

/// `lax.sort` over one or more operands (lexicographic on the first
/// `num_keys` operands, XLA total order for floats).
pub fn sort(
    operands: &[super::super::core::CoreIrValue],
    dimension: isize,
    is_stable: bool,
    num_keys: usize,
) -> Result<Vec<super::super::core::CoreIrValue>, super::super::core::CoreIrError> {
    if operands.is_empty() {
        return Err(super::super::core::CoreIrError::Source(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "Sort requires at least one operand",
        )));
    }
    let params = host_params(vec![
        ("dimension", dimension_value(dimension)),
        (
            "is_stable",
            std::sync::Arc::new(is_stable) as super::super::core::CoreIrValue,
        ),
        ("num_keys", dimension_value(num_keys as isize)),
    ]);
    crate::_src::numpy::lax_numpy::apply_multi(sort_p(), operands, params)
}

/// `lax.sort_key_val`: sort `keys` and apply the same permutation to `values`.
pub fn sort_key_val(
    keys: &super::super::core::CoreIrValue,
    values: &super::super::core::CoreIrValue,
    dimension: isize,
    is_stable: bool,
) -> Result<
    (
        super::super::core::CoreIrValue,
        super::super::core::CoreIrValue,
    ),
    super::super::core::CoreIrError,
> {
    let mut outs = sort(&[keys.clone(), values.clone()], dimension, is_stable, 1)?;
    let values = outs.pop().expect("sort returns one result per operand");
    let keys = outs.pop().expect("sort returns one result per operand");
    Ok((keys, values))
}

fn dimension_value(value: isize) -> super::super::core::CoreIrValue {
    Arc::new(num_bigint::BigInt::from(value)) as super::super::core::CoreIrValue
}

// ---------------------------------------------------------------------------
// Gather
// ---------------------------------------------------------------------------

/// Source `GatherDimensionNumbers` (XLA gather dimension numbers).
#[derive(Clone, Debug, Default)]
pub struct GatherDimensionNumbers {
    pub offset_dims: Vec<usize>,
    pub collapsed_slice_dims: Vec<usize>,
    pub start_index_map: Vec<usize>,
    pub operand_batching_dims: Vec<usize>,
    pub start_indices_batching_dims: Vec<usize>,
}

/// Source `GatherScatterMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatherScatterMode {
    Clip,
    Fill,
    Drop,
    PromiseInBounds,
}

impl GatherScatterMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Clip => "clip",
            Self::Fill => "fill",
            Self::Drop => "drop",
            Self::PromiseInBounds => "promise_in_bounds",
        }
    }
}

/// `lax.gather`.
#[allow(clippy::too_many_arguments)]
pub fn gather(
    operand: &super::super::core::CoreIrValue,
    start_indices: &super::super::core::CoreIrValue,
    dimension_numbers: GatherDimensionNumbers,
    slice_sizes: &[usize],
    mode: GatherScatterMode,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    let offsets = dimension_numbers.offset_dims.clone();
    let collapsed = dimension_numbers.collapsed_slice_dims.clone();
    let start_map = dimension_numbers.start_index_map.clone();
    let operand_batching = dimension_numbers.operand_batching_dims.clone();
    let start_batching = dimension_numbers.start_indices_batching_dims.clone();
    let params = host_params(vec![
        (
            "dimension_numbers",
            Arc::new(super::super::tree_util::RustTreeTuple(vec![
                usizes(&offsets),
                usizes(&collapsed),
                usizes(&start_map),
                usizes(&operand_batching),
                usizes(&start_batching),
            ])) as super::super::core::CoreIrValue,
        ),
        ("slice_sizes", usizes(slice_sizes)),
        (
            "mode",
            Arc::new(mode.as_str().to_owned()) as super::super::core::CoreIrValue,
        ),
    ]);
    crate::_src::numpy::lax_numpy::apply(
        gather_p(),
        &[operand.clone(), start_indices.clone()],
        params,
    )
}

/// Source `gather_p`.
pub fn gather_p() -> &'static PrimitiveRef {
    static GATHER_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("gather");
        register_single_param_primitive(&primitive, |avals, params| {
            gather_abstract_eval(avals, params)
        });
        PrimitiveRef::new(primitive)
    });
    &GATHER_P
}

pub(crate) fn gather_numbers(
    params: &super::super::core::JaxprParams,
) -> Result<GatherDimensionNumbers, SourceError> {
    use super::super::core::SourceErrorClass;
    let bad = || {
        SourceError::new(
            SourceErrorClass::TypeError,
            "gather requires dimension_numbers as a 5-tuple",
        )
    };
    let value = read_param(params, "dimension_numbers").ok_or_else(bad)?;
    let outer = tuple_items(&value).ok_or_else(bad)?;
    if outer.len() != 5 {
        return Err(bad());
    }
    Ok(GatherDimensionNumbers {
        offset_dims: read_ints(&outer[0]).ok_or_else(bad)?,
        collapsed_slice_dims: read_ints(&outer[1]).ok_or_else(bad)?,
        start_index_map: read_ints(&outer[2]).ok_or_else(bad)?,
        operand_batching_dims: read_ints(&outer[3]).unwrap_or_default(),
        start_indices_batching_dims: read_ints(&outer[4]).unwrap_or_default(),
    })
}

pub fn gather_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &super::super::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    use super::super::core::SourceErrorClass;
    if avals.len() != 2 {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            "gather requires an operand and start_indices",
        ));
    }
    let operand = operand_comparison(avals[0])?;
    let indices = operand_comparison(avals[1])?;
    let numbers = gather_numbers(params)?;
    let slice_sizes = param_ints(params, "slice_sizes")?.ok_or_else(|| {
        SourceError::new(SourceErrorClass::TypeError, "gather requires slice_sizes")
    })?;
    let operand_rank = operand.shape.len();
    if indices.shape.is_empty() {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            "gather indices must have rank >= 1",
        ));
    }
    let index_vector_dim = indices.shape.len() - 1;
    if numbers.start_index_map.len()
        != indices.shape[index_vector_dim]
            .to_string()
            .parse::<usize>()
            .unwrap_or(0)
    {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "Gather op has {} elements in start_index_map and the bound of dimension \
                 {index_vector_dim} of indices is {}",
                numbers.start_index_map.len(),
                indices.shape[index_vector_dim]
            ),
        ));
    }
    if slice_sizes.len() != operand_rank {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            "Gather op must have one slice size for every input dimension",
        ));
    }
    for &dim in &numbers.collapsed_slice_dims {
        if slice_sizes[dim].to_string() != "1" {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "Gather op can only collapse slice dims with bound 1",
            ));
        }
    }
    // `_gather_shape_computation`: walk the output rank, taking either the next
    // index dimension or the next non-collapsed slice size.
    let output_rank = numbers.offset_dims.len() + indices.shape.len() - 1;
    let mut index_dims = indices.shape[..index_vector_dim].iter().cloned();
    let batching: Vec<usize> = numbers.operand_batching_dims.clone();
    let mut slice_dims = slice_sizes
        .iter()
        .enumerate()
        .filter(|(dim, _)| !numbers.collapsed_slice_dims.contains(dim) && !batching.contains(dim))
        .map(|(_, size)| size.clone());
    let mut output_shape: Vec<BigInt> = Vec::with_capacity(output_rank);
    for position in 0..output_rank {
        if numbers.offset_dims.contains(&position) {
            output_shape.push(slice_dims.next().ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::TypeError,
                    "gather offset_dims exceed the sliced operand rank",
                )
            })?);
        } else {
            output_shape.push(index_dims.next().ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::TypeError,
                    "gather output rank exceeds the index dimensions",
                )
            })?);
        }
    }
    Ok(shaped_with(
        &operand,
        output_shape,
        operand.dtype,
        operand.weak_type,
    ))
}

// ---------------------------------------------------------------------------
// Scatter
// ---------------------------------------------------------------------------

/// Source `ScatterDimensionNumbers`.
#[derive(Clone, Debug, Default)]
pub struct ScatterDimensionNumbers {
    pub update_window_dims: Vec<usize>,
    pub inserted_window_dims: Vec<usize>,
    pub scatter_dims_to_operand_dims: Vec<usize>,
    pub operand_batching_dims: Vec<usize>,
    pub scatter_indices_batching_dims: Vec<usize>,
}

/// Combine operation applied by `lax.scatter*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScatterCombine {
    Update,
    Add,
    Mul,
}

impl ScatterCombine {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Update => "update",
            Self::Add => "add",
            Self::Mul => "mul",
        }
    }
}

fn scatter_apply(
    operand: &super::super::core::CoreIrValue,
    scatter_indices: &super::super::core::CoreIrValue,
    updates: &super::super::core::CoreIrValue,
    dimension_numbers: &ScatterDimensionNumbers,
    combine: ScatterCombine,
    mode: GatherScatterMode,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    let params = host_params(vec![
        (
            "dimension_numbers",
            Arc::new(super::super::tree_util::RustTreeTuple(vec![
                usizes(&dimension_numbers.update_window_dims),
                usizes(&dimension_numbers.inserted_window_dims),
                usizes(&dimension_numbers.scatter_dims_to_operand_dims),
                usizes(&dimension_numbers.operand_batching_dims),
                usizes(&dimension_numbers.scatter_indices_batching_dims),
            ])) as super::super::core::CoreIrValue,
        ),
        (
            "update_kind",
            Arc::new(combine.as_str().to_owned()) as super::super::core::CoreIrValue,
        ),
        (
            "mode",
            Arc::new(mode.as_str().to_owned()) as super::super::core::CoreIrValue,
        ),
    ]);
    crate::_src::numpy::lax_numpy::apply(
        scatter_p(),
        &[operand.clone(), scatter_indices.clone(), updates.clone()],
        params,
    )
}

/// Source `scatter` (`scatter_p` with an update `XlaComputation`).
pub fn scatter(
    operand: &super::super::core::CoreIrValue,
    scatter_indices: &super::super::core::CoreIrValue,
    updates: &super::super::core::CoreIrValue,
    dimension_numbers: &ScatterDimensionNumbers,
    mode: GatherScatterMode,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    scatter_apply(
        operand,
        scatter_indices,
        updates,
        dimension_numbers,
        ScatterCombine::Update,
        mode,
    )
}

/// Source `scatter_add`.
pub fn scatter_add(
    operand: &super::super::core::CoreIrValue,
    scatter_indices: &super::super::core::CoreIrValue,
    updates: &super::super::core::CoreIrValue,
    dimension_numbers: &ScatterDimensionNumbers,
    mode: GatherScatterMode,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    scatter_apply(
        operand,
        scatter_indices,
        updates,
        dimension_numbers,
        ScatterCombine::Add,
        mode,
    )
}

/// Source `scatter_mul`.
pub fn scatter_mul(
    operand: &super::super::core::CoreIrValue,
    scatter_indices: &super::super::core::CoreIrValue,
    updates: &super::super::core::CoreIrValue,
    dimension_numbers: &ScatterDimensionNumbers,
    mode: GatherScatterMode,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    scatter_apply(
        operand,
        scatter_indices,
        updates,
        dimension_numbers,
        ScatterCombine::Mul,
        mode,
    )
}

/// Source `scatter_p` (multiple results are not required).
pub fn scatter_p() -> &'static PrimitiveRef {
    static SCATTER_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("scatter");
        register_single_param_primitive(&primitive, |avals, params| {
            scatter_abstract_eval(avals, params)
        });
        PrimitiveRef::new(primitive)
    });
    &SCATTER_P
}

pub(crate) fn scatter_numbers(
    params: &super::super::core::JaxprParams,
) -> Result<ScatterDimensionNumbers, SourceError> {
    use super::super::core::SourceErrorClass;
    let bad = || {
        SourceError::new(
            SourceErrorClass::TypeError,
            "scatter requires dimension_numbers as a 5-tuple",
        )
    };
    let value = read_param(params, "dimension_numbers").ok_or_else(bad)?;
    let outer = tuple_items(&value).ok_or_else(bad)?;
    if outer.len() < 3 {
        return Err(bad());
    }
    Ok(ScatterDimensionNumbers {
        update_window_dims: read_ints(&outer[0]).ok_or_else(bad)?,
        inserted_window_dims: read_ints(&outer[1]).ok_or_else(bad)?,
        scatter_dims_to_operand_dims: read_ints(&outer[2]).ok_or_else(bad)?,
        operand_batching_dims: outer.get(3).and_then(read_ints).unwrap_or_default(),
        scatter_indices_batching_dims: outer.get(4).and_then(read_ints).unwrap_or_default(),
    })
}

pub fn scatter_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &super::super::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    use super::super::core::SourceErrorClass;
    if avals.len() != 3 {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            "scatter requires operand, scatter_indices and updates",
        ));
    }
    let operand = operand_comparison(avals[0])?;
    let indices = operand_comparison(avals[1])?;
    let updates = operand_comparison(avals[2])?;
    let numbers = scatter_numbers(params)?;
    if indices.shape.is_empty() {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            "scatter indices must have rank >= 1",
        ));
    }
    if numbers.scatter_dims_to_operand_dims.len()
        != indices.shape[indices.shape.len() - 1]
            .to_string()
            .parse::<usize>()
            .unwrap_or(0)
    {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            "scatter scatter_dims_to_operand_dims length must match the index vector",
        ));
    }
    let expected_updates_rank = indices.shape.len() - 1 + numbers.update_window_dims.len();
    if updates.shape.len() != expected_updates_rank {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "scatter updates rank must be {}, got {}",
                expected_updates_rank,
                updates.shape.len()
            ),
        ));
    }
    if updates.dtype != operand.dtype {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            "scatter operand and updates must have the same dtype",
        ));
    }
    Ok(shaped_with(
        &operand,
        operand.shape.clone(),
        operand.dtype,
        operand.weak_type,
    ))
}

// ---------------------------------------------------------------------------
// Control flow (`cond` / `while`)
// ---------------------------------------------------------------------------

pub(crate) fn read_jaxpr_param(
    params: &super::super::core::JaxprParams,
    key: &str,
) -> Result<super::super::core::Jaxpr, SourceError> {
    read_param(params, key)
        .and_then(|value| {
            let any = &*value as &dyn Any;
            any.downcast_ref::<super::super::core::Jaxpr>()
                .cloned()
                .or_else(|| {
                    any.downcast_ref::<Arc<super::super::core::Jaxpr>>()
                        .map(|jaxpr| (**jaxpr).clone())
                })
        })
        .ok_or_else(|| {
            SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
                format!("{key} parameter must be a jaxpr"),
            )
        })
}

pub(crate) fn read_branches(
    params: &super::super::core::JaxprParams,
) -> Result<Vec<super::super::core::Jaxpr>, SourceError> {
    let bad = || {
        SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "branches parameter must be a sequence of jaxprs",
        )
    };
    let value = read_param(params, "branches").ok_or_else(bad)?;
    let items = tuple_items(&value).ok_or_else(bad)?;
    items
        .iter()
        .map(|item| {
            let any = &**item as &dyn Any;
            any.downcast_ref::<super::super::core::Jaxpr>()
                .cloned()
                .or_else(|| {
                    any.downcast_ref::<Arc<super::super::core::Jaxpr>>()
                        .map(|jaxpr| (**jaxpr).clone())
                })
                .ok_or_else(bad)
        })
        .collect()
}

/// Source `cond_p` (single-output index branches).
pub fn cond(
    index: usize,
    operands: &[super::super::core::CoreIrValue],
    branches: &[super::super::core::Jaxpr],
) -> Result<Vec<super::super::core::CoreIrValue>, super::super::core::CoreIrError> {
    if branches.is_empty() {
        return Err(super::super::core::CoreIrError::Source(SourceError::new(
            super::super::core::SourceErrorClass::ValueError,
            "cond requires at least one branch",
        )));
    }
    let index_value: super::super::core::CoreIrValue =
        Arc::new(
            crate::_src::ndarray_host::NdArrayValue::from_storage(
                vec![],
                crate::_src::ndarray_host::NdArrayStorage::I32(vec![index as i32]),
            )
            .map_err(|error| {
                super::super::core::CoreIrError::Source(SourceError::new(
                    super::super::core::SourceErrorClass::ValueError,
                    error.to_string(),
                ))
            })?,
        ) as super::super::core::CoreIrValue;
    cond_on(&index_value, operands, branches)
}

/// `cond_p` bound to a runtime branch index (Python converts the predicate to int32 before
/// binding, so `asarray(pred).astype(int32)` is the general entry point).
pub fn cond_on(
    index: &super::super::core::CoreIrValue,
    operands: &[super::super::core::CoreIrValue],
    branches: &[super::super::core::Jaxpr],
) -> Result<Vec<super::super::core::CoreIrValue>, super::super::core::CoreIrError> {
    use super::super::core::CoreIrError;
    if branches.is_empty() {
        return Err(CoreIrError::Source(SourceError::new(
            super::super::core::SourceErrorClass::ValueError,
            "cond requires at least one branch",
        )));
    }
    let index_value = crate::_src::numpy::lax_numpy::astype(
        index,
        super::super::dtypes::DType::Int32,
    )?;
    let items: Vec<super::super::tree_util::RustTreeValue> = branches
        .iter()
        .map(|jaxpr| Arc::new(jaxpr.clone()) as super::super::tree_util::RustTreeValue)
        .collect();
    let params = host_params(vec![(
        "branches",
        Arc::new(super::super::tree_util::RustTreeList(items)) as super::super::core::CoreIrValue,
    )]);
    let mut args = Vec::with_capacity(operands.len() + 1);
    args.push(index_value);
    args.extend(operands.iter().cloned());
    crate::_src::numpy::lax_numpy::apply_multi(cond_p(), &args, params).map_err(|error| match error {
        CoreIrError::Source(_) => error,
        other => CoreIrError::Source(SourceError::new(
            super::super::core::SourceErrorClass::ValueError,
            other.to_string(),
        )),
    })
}

pub fn while_loop(
    cond_jaxpr: &super::super::core::Jaxpr,
    body_jaxpr: &super::super::core::Jaxpr,
    cond_nconsts: usize,
    body_nconsts: usize,
    operands: &[super::super::core::CoreIrValue],
) -> Result<Vec<super::super::core::CoreIrValue>, super::super::core::CoreIrError> {
    let params = host_params(vec![
        (
            "cond_jaxpr",
            Arc::new(cond_jaxpr.clone()) as super::super::core::CoreIrValue,
        ),
        (
            "body_jaxpr",
            Arc::new(body_jaxpr.clone()) as super::super::core::CoreIrValue,
        ),
        (
            "cond_nconsts",
            Arc::new(num_bigint::BigInt::from(cond_nconsts)) as super::super::core::CoreIrValue,
        ),
        (
            "body_nconsts",
            Arc::new(num_bigint::BigInt::from(body_nconsts)) as super::super::core::CoreIrValue,
        ),
    ]);
    crate::_src::numpy::lax_numpy::apply_multi(while_p(), operands, params)
}

/// Source `cond_p`.
pub fn cond_p() -> &'static PrimitiveRef {
    static COND_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("cond");
        primitive.set_multiple_results(true);
        configure_variadic_abstract_eval(&primitive, |args, params| {
            args.first().ok_or_else(|| {
                SourceError::new(
                    super::super::core::SourceErrorClass::TypeError,
                    "cond requires a branch index",
                )
            })?;
            let branches = read_branches(params)?;
            let branch = branches.first().ok_or_else(|| {
                SourceError::new(
                    super::super::core::SourceErrorClass::ValueError,
                    "cond requires at least one branch",
                )
            })?;
            Ok(branch
                .outvars()
                .read()
                .expect("jaxpr outvars lock poisoned")
                .iter()
                .map(|atom| atom.aval())
                .collect::<Vec<_>>())
        });
        PrimitiveRef::new(primitive)
    });
    &COND_P
}

/// Source `while_p`.
pub fn while_p() -> &'static PrimitiveRef {
    static WHILE_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("while");
        primitive.set_multiple_results(true);
        configure_variadic_abstract_eval(&primitive, |_args, params| {
            let body = read_jaxpr_param(params, "body_jaxpr")?;
            Ok(body
                .outvars()
                .read()
                .expect("jaxpr outvars lock poisoned")
                .iter()
                .map(|atom| atom.aval())
                .collect::<Vec<_>>())
        });
        PrimitiveRef::new(primitive)
    });
    &WHILE_P
}

fn configure_variadic_abstract_eval(
    primitive: &Primitive,
    rule: impl Fn(
        &[CoreIrValue],
        &super::super::core::JaxprParams,
    ) -> Result<Vec<super::super::core::AbstractValueRef>, SourceError>
    + Send
    + Sync
    + 'static,
) {
    primitive.def_abstract_eval(std::sync::Arc::new(
        move |args: &[CoreIrValue], params: &super::super::core::JaxprParams| {
            let outs = rule(args, params).map_err(super::super::core::CoreIrError::Source)?;
            // Multi-result primitives hand their avals back as a `JaxprTuple` of avals, which is
            // what `unpack_multi_avals` accepts inside a trace.
            let items: Vec<CoreIrValue> = outs
                .into_iter()
                .map(|aval| std::sync::Arc::new(aval) as CoreIrValue)
                .collect();
            Ok(std::sync::Arc::new(super::super::core::JaxprTuple::new(items)) as CoreIrValue)
        },
    ));
}

/// `lax.reduce_window`.
#[allow(clippy::too_many_arguments)]
pub fn reduce_window(
    operands: &[super::super::core::CoreIrValue],
    init_values: &[super::super::core::CoreIrValue],
    jaxpr: &super::super::core::Jaxpr,
    window_dimensions: &[usize],
    window_strides: &[usize],
    padding: &[(isize, isize)],
    base_dilation: &[usize],
    window_dilation: &[usize],
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    let padding_value: CoreIrValue = Arc::new(super::super::tree_util::RustTreeTuple(
        padding
            .iter()
            .map(|&(low, high)| {
                Arc::new(super::super::tree_util::RustTreeTuple(vec![
                    Arc::new(num_bigint::BigInt::from(low)) as CoreIrValue,
                    Arc::new(num_bigint::BigInt::from(high)) as CoreIrValue,
                    Arc::new(num_bigint::BigInt::from(0)) as CoreIrValue,
                ])) as CoreIrValue
            })
            .collect(),
    )) as CoreIrValue;
    let params = host_params(vec![
        (
            "jaxpr",
            Arc::new(jaxpr.clone()) as super::super::core::CoreIrValue,
        ),
        ("window_dimensions", usizes(window_dimensions)),
        ("window_strides", usizes(window_strides)),
        ("base_dilation", usizes(base_dilation)),
        ("window_dilation", usizes(window_dilation)),
        ("padding", padding_value),
    ]);
    let mut args = Vec::with_capacity(operands.len() + init_values.len());
    args.extend(operands.iter().cloned());
    args.extend(init_values.iter().cloned());
    crate::_src::numpy::lax_numpy::apply(reduce_window_p(), &args, params)
}

/// Source `reduce_window_p`.
pub fn reduce_window_p() -> &'static PrimitiveRef {
    static REDUCE_WINDOW_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("reduce_window");
        primitive.set_multiple_results(true);
        configure_variadic_abstract_eval(&primitive, |args, params| {
            let _ = args;
            let jaxpr = read_jaxpr_param(params, "jaxpr")?;
            Ok(jaxpr
                .outvars()
                .read()
                .expect("jaxpr outvars lock poisoned")
                .iter()
                .map(|atom| atom.aval())
                .collect::<Vec<_>>())
        });
        PrimitiveRef::new(primitive)
    });
    &REDUCE_WINDOW_P
}

// ---------------------------------------------------------------------------
// Convolution
// ---------------------------------------------------------------------------

/// `lax.conv_general_dilated`.
#[allow(clippy::too_many_arguments)]
pub fn conv_general_dilated(
    lhs: &super::super::core::CoreIrValue,
    rhs: &super::super::core::CoreIrValue,
    lhs_spec: &str,
    rhs_spec: &str,
    out_spec: &str,
    window_strides: &[usize],
    padding: &[(isize, isize)],
    lhs_dilation: &[usize],
    rhs_dilation: &[usize],
    feature_group_count: usize,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    let spec_value = |spec: &str| -> super::super::core::CoreIrValue {
        Arc::new(spec.to_owned()) as super::super::core::CoreIrValue
    };
    let padding_value: super::super::core::CoreIrValue =
        Arc::new(super::super::tree_util::RustTreeTuple(
            padding
                .iter()
                .map(|&(low, high)| {
                    Arc::new(super::super::tree_util::RustTreeTuple(vec![
                        Arc::new(num_bigint::BigInt::from(low)) as super::super::core::CoreIrValue,
                        Arc::new(num_bigint::BigInt::from(high)) as super::super::core::CoreIrValue,
                        Arc::new(num_bigint::BigInt::from(0)) as super::super::core::CoreIrValue,
                    ])) as super::super::core::CoreIrValue
                })
                .collect(),
        )) as super::super::core::CoreIrValue;
    let params = host_params(vec![
        ("lhs_spec", spec_value(lhs_spec)),
        ("rhs_spec", spec_value(rhs_spec)),
        ("out_spec", spec_value(out_spec)),
        ("window_strides", usizes(window_strides)),
        ("padding", padding_value),
        ("lhs_dilation", usizes(lhs_dilation)),
        ("rhs_dilation", usizes(rhs_dilation)),
        (
            "feature_group_count",
            Arc::new(num_bigint::BigInt::from(feature_group_count))
                as super::super::core::CoreIrValue,
        ),
    ]);
    crate::_src::numpy::lax_numpy::apply(
        conv_general_dilated_p(),
        &[lhs.clone(), rhs.clone()],
        params,
    )
}

/// Source `conv_general_dilated_p`.
pub fn conv_general_dilated_p() -> &'static PrimitiveRef {
    static CONV_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("conv_general_dilated");
        register_single_param_primitive(&primitive, |avals, params| {
            conv_general_dilated_abstract_eval(avals, params)
        });
        PrimitiveRef::new(primitive)
    });
    &CONV_P
}

pub fn conv_general_dilated_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &super::super::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    use super::super::core::SourceErrorClass;
    if avals.len() != 2 {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            "conv_general_dilated requires lhs and rhs",
        ));
    }
    let lhs = operand_comparison(avals[0])?;
    if lhs.shape.is_empty() {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            "conv_general_dilated lhs must have rank >= 1",
        ));
    }
    let rhs = operand_comparison(avals[1])?;
    let spec = |key: &str| -> Result<String, SourceError> {
        read_param(params, key)
            .and_then(|value| (&*value as &dyn Any).downcast_ref::<String>().cloned())
            .ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::TypeError,
                    format!("conv_general_dilated requires {key}"),
                )
            })
    };
    let (lhs_spec, rhs_spec, out_spec) = (spec("lhs_spec")?, spec("rhs_spec")?, spec("out_spec")?);
    let ints = |key: &str, count: usize, default: usize| -> Vec<usize> {
        match param_ints(params, key) {
            Ok(Some(values)) => values
                .iter()
                .map(|value| value.to_string().parse::<usize>().unwrap_or(default))
                .collect(),
            _ => vec![default; count],
        }
    };
    let spatial_rank = out_spec.len().saturating_sub(2);
    let strides = ints("window_strides", spatial_rank, 1);
    let lhs_dilation = ints("lhs_dilation", spatial_rank, 1);
    let rhs_dilation = ints("rhs_dilation", spatial_rank, 1);
    let padding = param_padding_config(params, "padding")?.unwrap_or_default();
    let padding: Vec<(i64, i64)> = padding
        .iter()
        .map(|(low, high, _)| {
            (
                low.to_string().parse::<i64>().unwrap_or(0),
                high.to_string().parse::<i64>().unwrap_or(0),
            )
        })
        .collect();
    let shape = conv_output_shape(
        &lhs.shape,
        &rhs.shape,
        &lhs_spec,
        &rhs_spec,
        &out_spec,
        &strides,
        &padding,
        &lhs_dilation,
        &rhs_dilation,
    )?;
    Ok(shaped_with(&lhs, shape, lhs.dtype, lhs.weak_type))
}

/// Output shape of a dilated convolution (`conv_general_dilated`).
///
/// `spec` strings use the source letters: `N`/`B` batch, `C` channels and the
/// digits `0..9` for spatial axes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_output_shape(
    lhs_shape: &[BigInt],
    rhs_shape: &[BigInt],
    lhs_spec: &str,
    rhs_spec: &str,
    out_spec: &str,
    window_strides: &[usize],
    padding: &[(i64, i64)],
    lhs_dilation: &[usize],
    rhs_dilation: &[usize],
) -> Result<Vec<BigInt>, SourceError> {
    use super::super::core::SourceErrorClass;
    let number = |shape: &[BigInt], axis: usize| -> i64 {
        shape
            .get(axis)
            .and_then(|value| value.to_string().parse::<i64>().ok())
            .unwrap_or(0)
    };
    let spatial_rank = out_spec.len().saturating_sub(2);
    let mut output_shape = vec![BigInt::from(0); out_spec.len()];
    let lhs_batch = lhs_spec.find(['N', 'B']);
    let rhs_batch = rhs_spec.find(['N', 'B']);
    let out_batch = out_spec.find(['N', 'B']);
    if let (Some(lhs_axis), Some(out_axis)) = (lhs_batch, out_batch) {
        output_shape[out_axis] = BigInt::from(number(lhs_shape, lhs_axis));
    } else if let (Some(rhs_axis), Some(out_axis)) = (rhs_batch, out_batch) {
        output_shape[out_axis] = BigInt::from(number(rhs_shape, rhs_axis));
    }
    if let (Some(out_axis), Some(rhs_axis)) = (out_spec.find('C'), rhs_spec.find('O')) {
        output_shape[out_axis] = BigInt::from(number(rhs_shape, rhs_axis));
    }
    for spatial in 0..spatial_rank {
        let digit = char::from_digit(spatial as u32, 10).unwrap_or('0');
        let lhs_axis = lhs_spec.find(digit).ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "conv lhs_spec is missing a spatial axis",
            )
        })?;
        let rhs_axis = rhs_spec.find(digit).ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "conv rhs_spec is missing a spatial axis",
            )
        })?;
        let out_axis = out_spec.find(digit).ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "conv out_spec is missing a spatial axis",
            )
        })?;
        let lhs_dilated = (number(lhs_shape, lhs_axis) - 1) * lhs_dilation[spatial] as i64 + 1;
        let kernel = (number(rhs_shape, rhs_axis) - 1) * rhs_dilation[spatial] as i64 + 1;
        let (low, high) = padding.get(spatial).copied().unwrap_or((0, 0));
        let padded = lhs_dilated + low + high;
        let stride = window_strides[spatial] as i64;
        let size = if padded < kernel {
            0
        } else {
            (padded - kernel) / stride + 1
        };
        output_shape[out_axis] = BigInt::from(size.max(0));
    }
    Ok(output_shape)
}

// ---------------------------------------------------------------------------
// Padding, precision and dilation helpers
// ---------------------------------------------------------------------------

/// Source `RoundingMethod`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum RoundingMethod {
    AwayFromZero = 0,
    ToNearestEven = 1,
}

impl RoundingMethod {
    pub fn from_i32(value: i32) -> Result<Self, SourceError> {
        match value {
            0 => Ok(Self::AwayFromZero),
            1 => Ok(Self::ToNearestEven),
            _ => Err(SourceError::new(
                super::super::core::SourceErrorClass::ValueError,
                format!("Unknown rounding method {value}"),
            )),
        }
    }
}

/// Source `Tolerance` validation for accuracy-sensitive primitive metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct Tolerance {
    pub atol: f64,
    pub rtol: f64,
    pub ulps: u64,
}

impl Tolerance {
    pub fn new(atol: f64, rtol: f64, ulps: u64) -> Result<Self, SourceError> {
        if atol < 0.0 || rtol < 0.0 {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::ValueError,
                "Tolerances must be non-negative.",
            ));
        }
        if atol == 0.0 && rtol == 0.0 && ulps == 0 {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::ValueError,
                "At least one of atol, rtol, or ulps must be set.",
            ));
        }
        Ok(Self { atol, rtol, ulps })
    }
}

/// Source `AccuracyMode`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum AccuracyMode {
    Highest = 1,
    Default = 2,
}

/// Source `DotAlgorithm` descriptor. Lowering/provider conversion is deferred
/// until a native dot implementation consumes this metadata.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DotAlgorithm {
    pub lhs_precision_type: DType,
    pub rhs_precision_type: DType,
    pub accumulation_type: DType,
    pub lhs_component_count: usize,
    pub rhs_component_count: usize,
    pub num_primitive_operations: usize,
    pub allow_imprecise_accumulation: bool,
}

impl DotAlgorithm {
    pub fn new(
        lhs_precision_type: DType,
        rhs_precision_type: DType,
        accumulation_type: DType,
        lhs_component_count: usize,
        rhs_component_count: usize,
        num_primitive_operations: usize,
        allow_imprecise_accumulation: bool,
    ) -> Result<Self, SourceError> {
        if lhs_component_count == 0 || rhs_component_count == 0 || num_primitive_operations == 0 {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::ValueError,
                "DotAlgorithm component and operation counts must be positive.",
            ));
        }
        Ok(Self {
            lhs_precision_type,
            rhs_precision_type,
            accumulation_type,
            lhs_component_count,
            rhs_component_count,
            num_primitive_operations,
            allow_imprecise_accumulation,
        })
    }
}

/// Source `DotAlgorithmPreset` names. The native provider resolves the actual
/// precision types when a preset reaches lowering.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DotAlgorithmPreset {
    Default,
    AnyF8AnyF8F32,
    AnyF8AnyF8F32FastAccum,
    AnyF8AnyF8Any,
    AnyF8AnyF8AnyFastAccum,
    F16F16F16,
    F16F16F32,
    Bf16Bf16Bf16,
    Bf16Bf16F32,
    Bf16Bf16F32X3,
    Bf16Bf16F32X6,
    Bf16Bf16F32X9,
    F8E4M3FnF8E4M3FnF32X3,
    F8E4M3FnF8E4M3FnF32X4,
    Tf32Tf32F32,
    Tf32Tf32F32X3,
    F32F32F32,
    F64F64F64,
}

impl DotAlgorithmPreset {
    pub fn parse(name: &str) -> Result<Self, SourceError> {
        let normalized = name.to_ascii_uppercase();
        let value = match normalized.as_str() {
            "DEFAULT" => Self::Default,
            "ANY_F8_ANY_F8_F32" => Self::AnyF8AnyF8F32,
            "ANY_F8_ANY_F8_F32_FAST_ACCUM" => Self::AnyF8AnyF8F32FastAccum,
            "ANY_F8_ANY_F8_ANY" => Self::AnyF8AnyF8Any,
            "ANY_F8_ANY_F8_ANY_FAST_ACCUM" => Self::AnyF8AnyF8AnyFastAccum,
            "F16_F16_F16" => Self::F16F16F16,
            "F16_F16_F32" => Self::F16F16F32,
            "BF16_BF16_BF16" => Self::Bf16Bf16Bf16,
            "BF16_BF16_F32" => Self::Bf16Bf16F32,
            "BF16_BF16_F32_X3" => Self::Bf16Bf16F32X3,
            "BF16_BF16_F32_X6" => Self::Bf16Bf16F32X6,
            "BF16_BF16_F32_X9" => Self::Bf16Bf16F32X9,
            "F8E4M3FN_F8E4M3FN_F32_X3" => Self::F8E4M3FnF8E4M3FnF32X3,
            "F8E4M3FN_F8E4M3FN_F32_X4" => Self::F8E4M3FnF8E4M3FnF32X4,
            "TF32_TF32_F32" => Self::Tf32Tf32F32,
            "TF32_TF32_F32_X3" => Self::Tf32Tf32F32X3,
            "F32_F32_F32" => Self::F32F32F32,
            "F64_F64_F64" => Self::F64F64F64,
            _ => {
                return Err(SourceError::new(
                    super::super::core::SourceErrorClass::ValueError,
                    format!("Unknown DotAlgorithmPreset {name}"),
                ));
            }
        };
        Ok(value)
    }
}

/// Source `RandomAlgorithm`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum RandomAlgorithm {
    Default = 0,
    ThreeFry = 1,
    Philox = 2,
}

impl RandomAlgorithm {
    pub fn from_i32(value: i32) -> Result<Self, SourceError> {
        match value {
            0 => Ok(Self::Default),
            1 => Ok(Self::ThreeFry),
            2 => Ok(Self::Philox),
            _ => Err(SourceError::new(
                super::super::core::SourceErrorClass::ValueError,
                format!("Unknown random algorithm {value}"),
            )),
        }
    }
}

/// Source ragged dot mode classification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum RaggedDotMode {
    RaggedNoncontracting = 1,
    RaggedContracting = 2,
    RaggedBatch = 3,
}

/// Source `RaggedDotDimensionNumbers` metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RaggedDotDimensionNumbers {
    pub dot_dimension_numbers: DotDimensionNumbers,
    pub lhs_ragged_dimensions: Vec<usize>,
    pub rhs_group_dimensions: Vec<usize>,
}

impl RaggedDotDimensionNumbers {
    pub fn new(
        dot_dimension_numbers: DotDimensionNumbers,
        lhs_ragged_dimensions: Vec<usize>,
        rhs_group_dimensions: Vec<usize>,
    ) -> Self {
        Self {
            dot_dimension_numbers,
            lhs_ragged_dimensions,
            rhs_group_dimensions,
        }
    }

    /// Source `_ragged_dot_mode` classification without lowering metadata.
    pub fn mode(&self, lhs_rank: usize) -> Result<(RaggedDotMode, usize), SourceError> {
        if self.lhs_ragged_dimensions.len() != 1 {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
                "ragged dot requires exactly one lhs ragged dimension",
            ));
        }
        let ragged = self.lhs_ragged_dimensions[0];
        let (lhs_contracting, _) = &self.dot_dimension_numbers.0;
        let (lhs_batch, _) = &self.dot_dimension_numbers.1;
        let mode = if lhs_contracting.contains(&ragged) {
            RaggedDotMode::RaggedContracting
        } else if lhs_batch.contains(&ragged) {
            RaggedDotMode::RaggedBatch
        } else if ragged < lhs_rank {
            RaggedDotMode::RaggedNoncontracting
        } else {
            return Err(SourceError::new(
                super::super::core::SourceErrorClass::TypeError,
                format!("lhs_ragged_dim {ragged} is outside lhs rank {lhs_rank}"),
            ));
        };
        Ok((mode, ragged))
    }
}

/// Source `Precision` (matrix-multiply precision enum).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// Fastest, least accurate.
    Default,
    /// Slower, more accurate.
    High,
    /// Slowest, most accurate.
    Highest,
}

/// Source `_precision_strings`.
fn precision_from_str(text: &str) -> Option<Precision> {
    match text {
        "highest" | "float32" => Some(Precision::Highest),
        "high" | "bfloat16_3x" | "tensorfloat32" => Some(Precision::High),
        "default" | "bfloat16" | "fastest" => Some(Precision::Default),
        _ => None,
    }
}

/// Source `PrecisionLike` (the string, `Precision` and pair forms; the
/// `DotAlgorithm`/preset forms are not ported yet).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrecisionLike {
    /// One precision applied to both operands.
    Single(Precision),
    /// Separate `(lhs, rhs)` precisions.
    Pair(Precision, Precision),
}

impl PrecisionLike {
    /// Parse a `PrecisionLike` from its string form.
    pub fn parse(text: &str) -> Result<Self, SourceError> {
        match precision_from_str(text) {
            Some(precision) => Ok(PrecisionLike::Single(precision)),
            None => Err(SourceError::new(
                super::super::core::SourceErrorClass::ValueError,
                format!("Unexpected precision value {text}"),
            )),
        }
    }
}

/// Source `canonicalize_precision`: turn an API precision specification into
/// the `(lhs, rhs)` enumeration pair.
pub fn canonicalize_precision(
    precision: Option<&PrecisionLike>,
) -> Result<Option<(Precision, Precision)>, SourceError> {
    match precision {
        None => Ok(None),
        Some(PrecisionLike::Single(value)) => Ok(Some((*value, *value))),
        Some(PrecisionLike::Pair(lhs, rhs)) => Ok(Some((*lhs, *rhs))),
    }
}

/// Source `PaddingType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaddingType {
    /// `SAME`.
    Same,
    /// `SAME_LOWER`.
    SameLower,
    /// `VALID`.
    Valid,
}

impl PaddingType {
    /// Source `PaddingType[...]` lookup (case-insensitive) used by
    /// `padtype_to_pads`.
    pub fn parse(text: &str) -> Result<Self, SourceError> {
        match text.to_uppercase().as_str() {
            "VALID" => Ok(Self::Valid),
            "SAME" => Ok(Self::Same),
            "SAME_LOWER" => Ok(Self::SameLower),
            _ => Err(SourceError::new(
                super::super::core::SourceErrorClass::RuntimeError,
                format!(
                    "Unrecognized padding type: expected 'VALID', 'SAME', or 'SAME_LOWER', got \
                     {text}."
                ),
            )),
        }
    }
}

/// Source `_ceil_divide`: `-(-x // y)`.
fn ceil_divide(numerator: &BigInt, denominator: &BigInt) -> BigInt {
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    let same_sign = (numerator > &BigInt::from(0)) == (denominator > &BigInt::from(0));
    if remainder != BigInt::from(0) && same_sign {
        quotient + BigInt::from(1)
    } else {
        quotient
    }
}

/// Source `_dilate_shape`.
pub fn dilate_shape(shape: &[BigInt], dilation: &[BigInt]) -> Result<Vec<BigInt>, SourceError> {
    if dilation.iter().any(|factor| factor <= &BigInt::from(0)) {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!(
                "All dilations must be positive, got {}.",
                python_tuple(dilation)
            ),
        ));
    }
    let padded_len = shape.len().saturating_sub(dilation.len());
    let factors: Vec<BigInt> = std::iter::repeat_n(BigInt::from(1), padded_len)
        .chain(dilation.iter().cloned())
        .collect();
    Ok(shape
        .iter()
        .zip(factors.iter())
        .map(|(dim, factor)| super::super::core::dilate_dim(dim, factor))
        .collect())
}

/// Source `padtype_to_pads`: resolve `"VALID"`/`"SAME"`/`"SAME_LOWER"` into
/// per-dimension `(low, high)` padding pairs.
pub fn padtype_to_pads(
    in_shape: &[BigInt],
    window_shape: &[BigInt],
    window_strides: &[BigInt],
    padding: PaddingType,
) -> Result<Vec<(BigInt, BigInt)>, SourceError> {
    match padding {
        PaddingType::Same | PaddingType::SameLower => {
            let mut pads = Vec::with_capacity(in_shape.len());
            for ((dim, window), stride) in in_shape.iter().zip(window_shape.iter()).zip(
                window_strides
                    .iter()
                    .chain(std::iter::repeat(&BigInt::from(1))),
            ) {
                let out_shape = ceil_divide(dim, stride);
                let raw = (out_shape - BigInt::from(1)) * stride + window - dim;
                let pad_size = super::super::core::max_dim(&raw, &BigInt::from(0));
                let half = &pad_size / BigInt::from(2);
                let rest = &pad_size - &half;
                pads.push(if padding == PaddingType::Same {
                    (half.clone(), rest)
                } else {
                    (rest, half)
                });
            }
            Ok(pads)
        }
        PaddingType::Valid => Ok(vec![(BigInt::from(0), BigInt::from(0)); in_shape.len()]),
    }
}
