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
use super::types::{
    AbstractLinVal, AbstractRef, AccumEffect, ReadEffect, Transform, WriteEffect, transform_type,
};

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

// ---------------------------------------------------------------------------
// Jaxpr pretty printing for ref equations
// ---------------------------------------------------------------------------

/// Source `pp_ref_var`: the green ref color.
pub fn pp_ref_var(doc: super::super::pretty_printer::Doc) -> super::super::pretty_printer::Doc {
    use super::super::pretty_printer as pp;
    pp::color(
        doc,
        Some(pp::Color::Green),
        None,
        Some(pp::Intensity::Normal),
    )
}

/// Source `_pp_transforms`.
pub fn pp_transforms(
    context: &super::super::core::JaxprPpContext,
    transforms: &[Arc<dyn Transform>],
) -> super::super::pretty_printer::Doc {
    use super::super::pretty_printer as pp;
    if transforms.is_empty() {
        return pp::text("[...]", None, None, None);
    }
    pp::concat(
        transforms
            .iter()
            .map(|transform| transform.pretty_print(context))
            .collect(),
    )
}

/// Source `pp_ref_transforms` for a single ref variable.
pub fn pp_ref_transforms(
    context: &super::super::core::JaxprPpContext,
    ref_doc: super::super::pretty_printer::Doc,
    transforms: &[Arc<dyn Transform>],
) -> super::super::pretty_printer::Doc {
    use super::super::pretty_printer as pp;
    pp_ref_var(pp::concat(vec![
        ref_doc,
        pp_transforms(context, transforms),
    ]))
}

/// Source `_get_pp_rule` (`a = get x i` prints as `x[i] <- a`).
pub fn pp_get_eqn(
    context: &super::super::core::JaxprPpContext,
    out: &super::super::core::Atom,
    reference: &super::super::core::Atom,
    transforms: &[Arc<dyn Transform>],
    print_shapes: bool,
    annotation: Option<String>,
) -> Result<super::super::pretty_printer::Doc, SourceError> {
    use super::super::pretty_printer as pp;
    let lhs =
        super::super::core::pp_vars(std::slice::from_ref(out), context, "", print_shapes, false)?;
    let ref_doc = super::super::core::pp_var(reference, context, false, false)?;
    Ok(pp::concat(vec![
        lhs,
        pp::text(" <- ", annotation, None, None),
        pp_ref_transforms(context, ref_doc, transforms),
    ]))
}

/// Display options shared by the ref equation rules.
#[derive(Clone, Debug, Default)]
pub struct PpEqnStyle {
    pub print_shapes: bool,
    pub annotation: Option<String>,
    pub out_is_ignored: bool,
}

/// Source `_swap_pp_rule`.
pub fn pp_swap_eqn(
    context: &super::super::core::JaxprPpContext,
    out: &super::super::core::Atom,
    reference: &super::super::core::Atom,
    value: &super::super::core::Atom,
    transforms: &[Arc<dyn Transform>],
    style: &PpEqnStyle,
) -> Result<super::super::pretty_printer::Doc, SourceError> {
    use super::super::pretty_printer as pp;
    let annotation = style.annotation.clone();
    let print_shapes = style.print_shapes;
    let ref_doc = super::super::core::pp_var(reference, context, false, false)?;
    if style.out_is_ignored {
        let value_doc = super::super::core::pp_var(value, context, false, false)?;
        return Ok(pp::concat(vec![
            pp_ref_transforms(context, ref_doc, transforms),
            pp::text(" <- ", annotation, None, None),
            value_doc,
        ]));
    }
    let ref_with_transforms = pp_ref_transforms(context, ref_doc, transforms);
    let lhs =
        super::super::core::pp_vars(std::slice::from_ref(out), context, "", print_shapes, false)?;
    let value_doc = super::super::core::pp_var(value, context, false, false)?;
    Ok(pp::concat(vec![
        lhs,
        pp::text(", ", None, None, None),
        ref_with_transforms.clone(),
        pp::text(" <- ", annotation, None, None),
        ref_with_transforms,
        pp::text(", ", None, None, None),
        value_doc,
    ]))
}

/// Source `_addupdate_pp_rule` (`x[i] += v`).
pub fn pp_addupdate_eqn(
    context: &super::super::core::JaxprPpContext,
    reference: &super::super::core::Atom,
    value: &super::super::core::Atom,
    transforms: &[Arc<dyn Transform>],
    annotation: Option<String>,
) -> Result<super::super::pretty_printer::Doc, SourceError> {
    use super::super::pretty_printer as pp;
    let ref_doc = super::super::core::pp_var(reference, context, false, false)?;
    let value_doc = super::super::core::pp_var(value, context, false, false)?;
    Ok(pp::concat(vec![
        pp_ref_transforms(context, ref_doc, transforms),
        pp::text(" += ", annotation, None, None),
        value_doc,
    ]))
}

// ---------------------------------------------------------------------------
// create_linear / broadcast_to / with_memory_space_constraint
// ---------------------------------------------------------------------------

static CREATE_LINEAR: LazyLock<PrimitiveRef> =
    LazyLock::new(|| PrimitiveRef::new(Primitive::new("create_linear")));
static BROADCAST_TO: LazyLock<PrimitiveRef> =
    LazyLock::new(|| PrimitiveRef::new(Primitive::new("broadcast_to")));
static WITH_MEMORY_SPACE: LazyLock<PrimitiveRef> =
    LazyLock::new(|| PrimitiveRef::new(Primitive::new("with_memory_space_constraint")));

/// Source `create_linear_p`.
pub fn create_linear_p() -> &'static PrimitiveRef {
    static INSTALL: std::sync::Once = std::sync::Once::new();
    INSTALL.call_once(|| {
        let prim = CREATE_LINEAR
            .as_primitive()
            .expect("create_linear is a concrete primitive");
        prim.def_abstract_eval(Arc::new(|_args, params| {
            let map = params.read().expect("JaxprParams lock poisoned");
            let ty = map
                .get("ty")
                .and_then(|value| value.downcast_ref::<AbstractValueRef>().cloned())
                .ok_or_else(|| {
                    CoreIrError::Source(SourceError::new(
                        SourceErrorClass::TypeError,
                        "create_linear requires a shaped `ty` parameter",
                    ))
                })?;
            if ty.comparison().is_none() {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::NotImplementedError,
                    "create_linear requires a ShapedArray type",
                )));
            }
            let memory_space = map
                .get("memory_space")
                .and_then(|value| value.downcast_ref::<super::super::core::MemorySpace>())
                .copied();
            Ok(Arc::new(AbstractLinVal::new(ty, memory_space)) as CoreIrValue)
        }));
    });
    &CREATE_LINEAR
}

/// Source `broadcast_to_p`.
pub fn broadcast_to_p() -> &'static PrimitiveRef {
    static INSTALL: std::sync::Once = std::sync::Once::new();
    INSTALL.call_once(|| {
        let prim = BROADCAST_TO
            .as_primitive()
            .expect("broadcast_to is a concrete primitive");
        prim.def_abstract_eval(Arc::new(|args, params| {
            let aval = args
                .first()
                .and_then(|arg| arg.downcast_ref::<AbstractValueRef>())
                .ok_or_else(|| {
                    CoreIrError::Source(SourceError::new(
                        SourceErrorClass::TypeError,
                        "broadcast_to requires an operand aval",
                    ))
                })?;
            let comparison = aval.comparison().ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::TypeError,
                    "broadcast_to requires a shaped operand",
                ))
            })?;
            let shape = crate::_src::lax::lax::param_ints(params, "shape")
                .map_err(CoreIrError::Source)?
                .ok_or_else(|| {
                    CoreIrError::Source(SourceError::new(
                        SourceErrorClass::TypeError,
                        "broadcast_to requires a shape parameter",
                    ))
                })?;
            Ok(Arc::new(AbstractValueRef::new(ShapedArray::new(
                shape,
                comparison.dtype,
                false,
            ))) as CoreIrValue)
        }));
    });
    &BROADCAST_TO
}

/// Source `broadcast_to` (identity when the shapes already match).
pub fn broadcast_to(
    a: &CoreIrValue,
    shape: &[num_bigint::BigInt],
) -> Result<CoreIrValue, CoreIrError> {
    let host = crate::_src::lax::eval::host_shape(a)?;
    let target: Vec<usize> = shape
        .iter()
        .map(|dim| {
            usize::try_from(dim.clone()).map_err(|_| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    "broadcast_to shape must be non-negative",
                ))
            })
        })
        .collect::<Result<_, _>>()?;
    if host == target {
        return Ok(Arc::clone(a));
    }
    let dims: Vec<usize> = (target.len() - host.len()..target.len()).collect();
    crate::_src::lax::lax::broadcast_in_dim(a, &target, &dims)
}

/// Source `with_memory_space_constraint_p`.
pub fn with_memory_space_constraint_p() -> &'static PrimitiveRef {
    static INSTALL: std::sync::Once = std::sync::Once::new();
    INSTALL.call_once(|| {
        let prim = WITH_MEMORY_SPACE
            .as_primitive()
            .expect("with_memory_space_constraint is a concrete primitive");
        prim.def_abstract_eval(Arc::new(|args, params| {
            let aval = args
                .first()
                .and_then(|arg| arg.downcast_ref::<AbstractValueRef>().cloned())
                .ok_or_else(|| {
                    CoreIrError::Source(SourceError::new(
                        SourceErrorClass::TypeError,
                        "with_memory_space_constraint requires an operand aval",
                    ))
                })?;
            let memory_space = params
                .read()
                .expect("JaxprParams lock poisoned")
                .get("memory_space")
                .cloned()
                .ok_or_else(|| {
                    CoreIrError::Source(SourceError::new(
                        SourceErrorClass::TypeError,
                        "with_memory_space_constraint requires memory_space",
                    ))
                })?;
            let updated = aval.update(&[("memory_space".to_owned(), memory_space)])?;
            Ok(Arc::new(updated) as CoreIrValue)
        }));
    });
    &WITH_MEMORY_SPACE
}

/// Source `with_memory_space_constraint`: value-preserving memory-space hint.
pub fn with_memory_space_constraint(
    x: &CoreIrValue,
    memory_space: super::super::core::MemorySpace,
) -> Result<CoreIrValue, CoreIrError> {
    let mut map = indexmap::IndexMap::new();
    map.insert(
        "memory_space".to_owned(),
        Arc::new(memory_space) as CoreIrValue,
    );
    let params = Arc::new(std::sync::RwLock::new(map));
    let mut out = crate::_src::lax::eval::eval_primitive_host(
        with_memory_space_constraint_p(),
        &[Arc::clone(x)],
        params,
    )?;
    Ok(out
        .pop()
        .expect("with_memory_space_constraint returns one value"))
}

/// Validate the source `pin(..., to=...)` target before native lowering.
pub fn validate_pin_target(to: Option<&str>) -> Result<(), CoreIrError> {
    if matches!(to, None | Some("hbm") | Some("vmem")) {
        Ok(())
    } else {
        Err(CoreIrError::Source(value_error("")))
    }
}

/// Source `pin`: the Pin custom call remains provider-owned.
pub fn pin(x: &CoreIrValue, to: Option<&str>) -> Result<CoreIrValue, CoreIrError> {
    let _ = x;
    validate_pin_target(to)?;
    Err(CoreIrError::UnsupportedProvider {
        operation: "state.pin (native lowering)",
    })
}

/// Source `unpin`: the Unpin custom call remains provider-owned.
pub fn unpin(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let _ = x;
    Err(CoreIrError::UnsupportedProvider {
        operation: "state.unpin (native lowering)",
    })
}
