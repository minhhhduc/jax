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

use std::sync::LazyLock;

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

pub const BINARY_NUM: &[&[DTypeKind]] = &[NUM, NUM];
pub const BINARY_ANY: &[&[DTypeKind]] = &[ANY, ANY];
pub const BINARY_ORDERED: &[&[DTypeKind]] = &[ORDERED, ORDERED];
pub const BINARY_BOOL_OR_INT: &[&[DTypeKind]] = &[BOOL_OR_INT, BOOL_OR_INT];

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

/// Source `_fixed_dtype(np.bool_)`.
fn bool_dtype(_avals: &[&AbstractValueRef]) -> Result<DType, SourceError> {
    Ok(DType::Bool)
}

fn resolve_result_dtype(
    bool_result: bool,
    complex_abs_result: bool,
    avals: &[&AbstractValueRef],
) -> DType {
    if bool_result {
        return DType::Bool;
    }
    let dtype = input_dtype(avals).unwrap_or(DType::Float32);
    if complex_abs_result {
        return match dtype {
            DType::Complex64 => DType::Float32,
            DType::Complex128 => DType::Float64,
            other => other,
        };
    }
    dtype
}

fn naryop_abstract_eval(
    name: &'static str,
    accepted: &'static [&'static [DTypeKind]],
    bool_result: bool,
    complex_abs_result: bool,
) -> impl Fn(&[&AbstractValueRef]) -> Result<AbstractValueRef, SourceError> + Send + Sync {
    move |avals: &[&AbstractValueRef]| {
        utils::standard_abstract_eval(
            name,
            |avals| utils::broadcasting_shape_rule(name, avals),
            |avals| {
                let result_dtype = |avals: &[&AbstractValueRef]| -> DType {
                    resolve_result_dtype(bool_result, complex_abs_result, avals)
                };
                utils::naryop_dtype_rule(result_dtype, accepted, name, avals, true, None)
            },
            avals,
        )
    }
}

fn make_naryop(
    name: &'static str,
    accepted: &'static [&'static [DTypeKind]],
    bool_result: bool,
    complex_abs_result: bool,
) -> PrimitiveRef {
    let primitive = Primitive::new(name);
    utils::register_standard_abstract_eval(
        &primitive,
        name,
        |avals| utils::broadcasting_shape_rule(name, avals),
        move |avals| {
            let result_dtype = |avals: &[&AbstractValueRef]| -> DType {
                resolve_result_dtype(bool_result, complex_abs_result, avals)
            };
            utils::naryop_dtype_rule(result_dtype, accepted, name, avals, true, None)
        },
    );
    PrimitiveRef::new(primitive)
}

macro_rules! naryop {
    ($getter:ident, $static:ident, $name:literal, $accepted:expr, $bool:literal, $abs:literal) => {
        static $static: LazyLock<PrimitiveRef> =
            LazyLock::new(|| make_naryop($name, $accepted, $bool, $abs));

        /// Source primitive binding.
        pub fn $getter() -> &'static PrimitiveRef {
            &$static
        }
    };
}

naryop!(add_p, ADD_P, "add", BINARY_NUM, false, false);
naryop!(sub_p, SUB_P, "subtract", BINARY_NUM, false, false);
naryop!(mul_p, MUL_P, "mul", BINARY_NUM, false, false);
naryop!(div_p, DIV_P, "div", BINARY_NUM, false, false);
naryop!(max_p, MAX_P, "max", BINARY_NUM, false, false);
naryop!(min_p, MIN_P, "min", BINARY_NUM, false, false);
naryop!(eq_p, EQ_P, "eq", BINARY_ANY, true, false);
naryop!(ne_p, NE_P, "ne", BINARY_ANY, true, false);
naryop!(ge_p, GE_P, "ge", BINARY_ORDERED, true, false);
naryop!(gt_p, GT_P, "gt", BINARY_ORDERED, true, false);
naryop!(le_p, LE_P, "le", BINARY_ORDERED, true, false);
naryop!(lt_p, LT_P, "lt", BINARY_ORDERED, true, false);
naryop!(and_p, AND_P, "and", BINARY_BOOL_OR_INT, false, false);
naryop!(or_p, OR_P, "or", BINARY_BOOL_OR_INT, false, false);
naryop!(abs_p, ABS_P, "abs", &[ANY], false, true);

macro_rules! unop {
    ($getter:ident, $static:ident, $name:literal, $accepted:expr, $bool:literal, $abs:literal) => {
        static $static: LazyLock<PrimitiveRef> =
            LazyLock::new(|| make_naryop($name, $accepted, $bool, $abs));

        /// Source primitive binding.
        pub fn $getter() -> &'static PrimitiveRef {
            &$static
        }
    };
}

unop!(neg_p, NEG_P, "neg", &[NUM], false, false);
unop!(sign_p, SIGN_P, "sign", &[NUM], false, false);
unop!(square_p, SQUARE_P, "square", &[NUM], false, false);
unop!(
    reciprocal_p,
    RECIPROCAL_P,
    "reciprocal",
    &[NUM],
    false,
    false
);
unop!(exp_p, EXP_P, "exp", &[NUM], false, false);
unop!(log_p, LOG_P, "log", &[NUM], false, false);
unop!(sqrt_p, SQRT_P, "sqrt", &[NUM], false, false);
unop!(not_p, NOT_P, "not", &[BOOL_OR_INT], false, false);

/// Source `select_p`: predicate plus two cases.
///
/// The source rule broadcasts all three operands and takes the case dtype;
/// the predicate is not required to share the case dtype.
pub fn select_abstract_eval(avals: &[&AbstractValueRef]) -> Result<AbstractValueRef, SourceError> {
    if avals.len() != 3 {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "select requires a predicate and two cases",
        ));
    }
    let pred = avals[0].comparison().ok_or_else(|| {
        SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "select requires shaped avals",
        )
    })?;
    if pred.dtype != DType::Bool {
        return Err(SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            format!("select does not accept dtype {} at position 0.", pred.dtype),
        ));
    }
    let on_true = avals[1].comparison().ok_or_else(|| {
        SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "select requires shaped avals",
        )
    })?;
    let on_false = avals[2].comparison().ok_or_else(|| {
        SourceError::new(
            super::super::core::SourceErrorClass::TypeError,
            "select requires shaped avals",
        )
    })?;
    utils::check_same_dtypes("select", &[avals[1], avals[2]])?;
    let weak = pred.weak_type && on_true.weak_type && on_false.weak_type;
    let shape = utils::broadcasting_shape_rule("select", avals)?;
    let memory_space = utils::default_memory_space_rule("select", avals)?;
    let sharding = pred
        .sharding
        .clone()
        .or_else(|| on_true.sharding.clone())
        .or_else(|| on_false.sharding.clone());
    Ok(AbstractValueRef::new(
        super::super::core::ShapedArray::new_with(
            shape,
            on_true.dtype,
            weak,
            sharding,
            on_true.manual_axis_type.clone(),
            memory_space,
            on_true.layout.clone(),
        ),
    ))
}

pub fn select_p() -> &'static PrimitiveRef {
    static SELECT_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("select");
        utils::register_standard_abstract_eval(
            &primitive,
            "select",
            |avals| utils::broadcasting_shape_rule("select", avals),
            |avals| {
                let on_true = avals[1].comparison().ok_or_else(|| {
                    SourceError::new(
                        super::super::core::SourceErrorClass::TypeError,
                        "select requires shaped avals",
                    )
                })?;
                Ok(on_true.dtype)
            },
        );
        PrimitiveRef::new(primitive)
    });
    &SELECT_P
}

/// Source `_fixed_dtype(np.bool_)` used by comparison result rules.
pub fn comparison_result_dtype() -> DType {
    bool_dtype(&[]).unwrap_or(DType::Bool)
}

/// Abstract evaluate a binary primitive's operands directly (test/provider hook).
pub fn binary_abstract_eval(
    name: &'static str,
    accepted: &'static [&'static [DTypeKind]],
    bool_result: bool,
    avals: &[&AbstractValueRef],
) -> Result<AbstractValueRef, SourceError> {
    let rule = naryop_abstract_eval(name, accepted, bool_result, false);
    rule(avals)
}

/// Source `abs_p` abstract evaluation (complex operands yield their real dtype).
pub fn abs_abstract_eval(avals: &[&AbstractValueRef]) -> Result<AbstractValueRef, SourceError> {
    naryop_abstract_eval("abs", &[ANY], false, true)(avals)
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
