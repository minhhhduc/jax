//! Port of the abstract-evaluation core of `jax/_src/state/primitives.py`.
//!
//! Scope: the `get`/`swap`/`addupdate` primitives, `get_ref_and_transforms`,
//! their effectful abstract-evaluation rules (shape/dtype/Ref validation plus
//! `ReadEffect`/`WriteEffect`/`AccumEffect`) and the array-vs-non-shaped split.
//!
//! Provider boundaries, documented rather than stubbed:
//! * primitive binding (`get_p.bind`, `swap_p.bind`, ...) needs the trace
//!   dispatcher and concrete `Ref` values;
//! * `_check_vma` needs the unported `check_vma`/`auto_pcast` config states;
//! * `_maybe_implicit_cast` needs `lax.convert_element_type`;
//! * sharding comparisons in `addupdate` see opaque sharding handles;
//! * the JVP/VJP/batching/mlir rules and jaxpr pretty-print rules live in the
//!   unported interpreter modules.

use std::sync::{Arc, LazyLock};

use super::super::core::PySliceSpec;
use super::super::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, Primitive, PrimitiveRef, ShapedArray, SourceError,
    SourceErrorClass,
};
use super::super::effects::{EffectValue, IntoEffectValue};
use super::indexing::{DimIndexerInput, NDIndexer};
use super::types::{AbstractRef, AccumEffect, ReadEffect, Transform, WriteEffect, transform_type};

static GET: LazyLock<PrimitiveRef> = LazyLock::new(|| PrimitiveRef::new(Primitive::new("get")));
static SWAP: LazyLock<PrimitiveRef> = LazyLock::new(|| PrimitiveRef::new(Primitive::new("swap")));
static ADD_UPDATE: LazyLock<PrimitiveRef> =
    LazyLock::new(|| PrimitiveRef::new(Primitive::new("addupdate")));

/// Source `get_p`.
pub fn get_p() -> &'static PrimitiveRef {
    &GET
}

/// Source `swap_p`.
pub fn swap_p() -> &'static PrimitiveRef {
    &SWAP
}

/// Source `addupdate_p`.
pub fn addupdate_p() -> &'static PrimitiveRef {
    &ADD_UPDATE
}

fn value_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::ValueError, message)
}

fn aval_repr(aval: &AbstractValueRef) -> String {
    aval.source_repr()
        .unwrap_or_else(|_| "<unavailable>".to_owned())
}

/// A ref value plus its aval, as accepted by `get_ref_and_transforms`.
pub struct RefInput {
    pub aval: AbstractValueRef,
}

impl RefInput {
    pub fn new(aval: AbstractValueRef) -> Self {
        Self { aval }
    }

    pub fn shape(&self) -> Result<Vec<num_bigint::BigInt>, SourceError> {
        if let Some((inner, _)) = self.aval.ref_parts() {
            return inner
                .comparison()
                .map(|comparison| comparison.shape)
                .ok_or_else(|| {
                    SourceError::new(
                        SourceErrorClass::AttributeError,
                        format!("{} has no `shape`.", aval_repr(&self.aval)),
                    )
                });
        }
        self.aval
            .comparison()
            .map(|comparison| comparison.shape)
            .ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::AttributeError,
                    format!("{} has no `shape`.", aval_repr(&self.aval)),
                )
            })
    }
}

/// Source `get_ref_and_transforms`.
pub fn get_ref_and_transforms(
    ref_input: &RefInput,
    transforms: &[Arc<dyn Transform>],
    idx: Option<&[DimIndexerInput]>,
    function_name: &str,
) -> Result<(RefInput, Vec<Arc<dyn Transform>>), SourceError> {
    let (inner, _) = ref_input.aval.ref_parts().ok_or_else(|| {
        value_error(format!(
            "Can only call `{function_name}` on a `Ref`: {}.",
            aval_repr(&ref_input.aval)
        ))
    })?;
    let inner_is_shaped = inner.comparison().is_some();
    if !inner_is_shaped && !inner.is_high() {
        return Ok((RefInput::new(ref_input.aval.clone()), Vec::new()));
    }
    let Some(indices) = idx else {
        return Ok((RefInput::new(ref_input.aval.clone()), transforms.to_vec()));
    };
    if indices.is_empty() {
        return Ok((RefInput::new(ref_input.aval.clone()), transforms.to_vec()));
    }
    let shape = ref_input.shape()?;
    let indexer = NDIndexer::from_indices_shape(indices, &shape)?;
    let mut out = transforms.to_vec();
    out.push(Arc::new(indexer));
    Ok((RefInput::new(ref_input.aval.clone()), out))
}

/// Source full-slice helper for callers that index without transforms.
pub fn trivial_indexer(shape: &[num_bigint::BigInt]) -> Result<NDIndexer, SourceError> {
    let indices: Vec<DimIndexerInput> = shape
        .iter()
        .map(|dim| {
            DimIndexerInput::Slice(PySliceSpec::new(
                Some(num_bigint::BigInt::from(0)),
                Some(dim.clone()),
                None,
            ))
        })
        .collect();
    NDIndexer::from_indices_shape(&indices, shape)
}

fn ref_inner(
    ref_aval: &AbstractValueRef,
    function_name: &str,
) -> Result<AbstractValueRef, SourceError> {
    match ref_aval.ref_parts() {
        Some((inner, _)) => Ok(inner),
        None => Err(value_error(format!(
            "`{function_name}` must be called on `Ref` types: {}.",
            aval_repr(ref_aval)
        ))),
    }
}

fn transformed_inner(
    ref_aval: &AbstractValueRef,
    transforms: &[Arc<dyn Transform>],
) -> Result<AbstractValueRef, CoreIrError> {
    let (inner, _) = ref_aval.ref_parts().ok_or(CoreIrError::NotImplemented {
        method: "ref_parts",
    })?;
    let dynamic: Vec<&dyn Transform> = transforms.iter().map(|value| value.as_ref()).collect();
    transform_type(&dynamic, &inner)
}

fn write_shape_mismatch(
    name: &str,
    ref_shape: &[num_bigint::BigInt],
    expected: &[num_bigint::BigInt],
    value: &[num_bigint::BigInt],
    transforms: &[Arc<dyn Transform>],
) -> SourceError {
    value_error(format!(
        "Invalid shape for `{name}`. Ref shape: {}. Expected shape: {}. Value shape: {}. \
         Transforms: {}.",
        python_tuple(ref_shape),
        python_tuple(expected),
        python_tuple(value),
        transforms.len()
    ))
}

fn python_tuple(shape: &[num_bigint::BigInt]) -> String {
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

/// Source `_get_abstract_eval`.
pub fn get_abstract_eval(
    ref_aval: &AbstractValueRef,
    transforms: &[Arc<dyn Transform>],
) -> Result<(AbstractValueRef, Vec<EffectValue>), SourceError> {
    let inner = match ref_aval.ref_parts() {
        Some((inner, _)) => inner,
        None => {
            return Err(value_error(format!(
                "`get` must be called on `Ref` types: {}.",
                aval_repr(ref_aval)
            )));
        }
    };
    if !transforms.is_empty() && inner.is_high() {
        return Err(value_error(
            "high ref transforms need ref_get_abstract_eval",
        ));
    }
    let out_aval = if inner.comparison().is_some() {
        // `_check_read_vma` needs the unported check_vma config state.
        transformed_inner(ref_aval, transforms).map_err(|error| {
            SourceError::new(
                error.source_class().unwrap_or(SourceErrorClass::TypeError),
                error.to_string(),
            )
        })?
    } else {
        if !transforms.is_empty() {
            return Err(value_error(
                "Cannot index non-shaped array with nontrivial indices.",
            ));
        }
        inner
    };
    let effects = vec![ReadEffect::new(0).into_effect_value()];
    Ok((out_aval, effects))
}

/// Source `_swap_abstract_eval`.
pub fn swap_abstract_eval(
    ref_aval: &AbstractValueRef,
    val_aval: &AbstractValueRef,
    transforms: &[Arc<dyn Transform>],
) -> Result<(AbstractValueRef, Vec<EffectValue>), SourceError> {
    let inner = ref_inner(ref_aval, "swap")?;
    if val_aval.ref_parts().is_some() {
        return Err(value_error(
            "Cannot store a Ref into another Ref. Did you forget to load from it using `[...]`?",
        ));
    }
    let out_aval = if let Some(inner_comparison) = inner.comparison() {
        let value_comparison = val_aval
            .comparison()
            .ok_or_else(|| value_error("Invalid value for `swap`: expected a shaped array."))?;
        let expected = transformed_inner(ref_aval, transforms).map_err(|error| {
            SourceError::new(
                error.source_class().unwrap_or(SourceErrorClass::TypeError),
                error.to_string(),
            )
        })?;
        let expected_comparison = expected
            .comparison()
            .ok_or_else(|| value_error("Invalid expected type for `swap`."))?;
        if expected_comparison.shape != value_comparison.shape {
            return Err(write_shape_mismatch(
                "swap",
                &inner_comparison.shape,
                &expected_comparison.shape,
                &value_comparison.shape,
                transforms,
            ));
        }
        if expected_comparison.dtype != value_comparison.dtype {
            return Err(value_error(format!(
                "Invalid dtype for `swap`. Ref dtype: {}. Value dtype: {}.",
                expected_comparison.dtype, value_comparison.dtype
            )));
        }
        expected
    } else {
        if !transforms.is_empty() {
            return Err(value_error(
                "Cannot index non-shaped array with nontrivial indices.",
            ));
        }
        inner
    };
    let effects = vec![WriteEffect::new(0).into_effect_value()];
    Ok((out_aval, effects))
}

/// Source `_addupdate_abstract_eval`.
pub fn addupdate_abstract_eval(
    ref_aval: &AbstractValueRef,
    val_aval: &AbstractValueRef,
    transforms: &[Arc<dyn Transform>],
) -> Result<Vec<EffectValue>, SourceError> {
    let inner = ref_inner(ref_aval, "addupdate")?;
    if let Some(inner_comparison) = inner.comparison() {
        let value_comparison = val_aval.comparison().ok_or_else(|| {
            value_error("Invalid value for `addupdate`: expected a shaped array.")
        })?;
        let expected = transformed_inner(ref_aval, transforms).map_err(|error| {
            SourceError::new(
                error.source_class().unwrap_or(SourceErrorClass::TypeError),
                error.to_string(),
            )
        })?;
        let expected_comparison = expected
            .comparison()
            .ok_or_else(|| value_error("Invalid expected type for `addupdate`."))?;
        if expected_comparison.shape != value_comparison.shape {
            return Err(write_shape_mismatch(
                "addupdate",
                &inner_comparison.shape,
                &expected_comparison.shape,
                &value_comparison.shape,
                transforms,
            ));
        }
        if expected_comparison.dtype != value_comparison.dtype {
            return Err(value_error(format!(
                "Invalid dtype for `addupdate`. Ref dtype: {}. Value shape: {}.",
                expected_comparison.dtype, value_comparison.dtype
            )));
        }
        if expected_comparison.sharding.is_some() || value_comparison.sharding.is_some() {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "Invalid sharding for `addupdate`: sharding specs are provider-owned.",
            ));
        }
    } else if !transforms.is_empty() {
        return Err(value_error(
            "Cannot index non-shaped array with nontrivial indices.",
        ));
    }
    Ok(vec![AccumEffect::new(0).into_effect_value()])
}

/// Convenience: build an `AbstractRef` aval for tests and callers.
pub fn shaped_array_ref(
    shape: Vec<num_bigint::BigInt>,
    dtype: super::super::dtypes::DType,
    weak_type: bool,
) -> Result<AbstractRef, SourceError> {
    super::types::shaped_array_ref(shape, dtype, weak_type)
}

/// The source `Ref`-typed value guard used by bind paths.
pub fn ensure_ref_aval(ref_aval: &AbstractValueRef) -> Result<(), SourceError> {
    if ref_aval.ref_parts().is_some() {
        Ok(())
    } else {
        Err(value_error(format!(
            "Expected a `Ref` aval, got {}.",
            aval_repr(ref_aval)
        )))
    }
}

#[allow(dead_code)]
fn unused_shaped_marker(_value: &ShapedArray, _raw: CoreIrValue) {}
