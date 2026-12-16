//! Port of the portable rule helpers in `jax/_src/lax/utils.py`.
//!
//! Scope: broadcasting shape rules, n-ary dtype acceptance rules, the
//! all-weak weak-type rule and a standard abstract-evaluation rule for shaped
//! avals.
//!
//! Provider boundaries: sharding/mesh/manual-axis/layout rules need the
//! unported sharding layer; identical opaque sharding handles are propagated
//! and mixed handles report the provider boundary.

use num_bigint::BigInt;

use super::super::core::{
    AbstractValueRef, CoreIrError, JaxprParams, MemorySpace, ShapedArray, SourceError,
    SourceErrorClass,
};
use super::super::dtypes::{DType, DTypeKind};

/// Source `_try_broadcast_shapes`.
pub fn try_broadcast_shapes(
    shapes: &[Vec<BigInt>],
    name: &str,
) -> Result<Vec<BigInt>, SourceError> {
    if shapes.is_empty() {
        return Err(type_error(format!(
            "{name}: At least one shape is required."
        )));
    }
    let ranks: std::collections::BTreeSet<usize> = shapes.iter().map(|shape| shape.len()).collect();
    if ranks.len() != 1 {
        return Err(type_error(format!(
            "{name}: arrays must have the same number of dimensions, got {ranks:?}"
        )));
    }
    let rank = shapes[0].len();
    let mut result = Vec::with_capacity(rank);
    for dim in 0..rank {
        let sizes: Vec<&BigInt> = shapes.iter().map(|shape| &shape[dim]).collect();
        let non_ones: Vec<&BigInt> = sizes
            .iter()
            .copied()
            .filter(|size| **size != BigInt::from(1))
            .collect();
        if non_ones.is_empty() {
            result.push(BigInt::from(1));
        } else if non_ones.iter().all(|size| *size == non_ones[0]) {
            result.push(non_ones[0].clone());
        } else {
            let rendered: Vec<String> = shapes.iter().map(|shape| python_shape(shape)).collect();
            return Err(type_error(format!(
                "{name} got incompatible shapes for broadcasting: {}.",
                rendered.join(", ")
            )));
        }
    }
    Ok(result)
}

fn python_shape(shape: &[BigInt]) -> String {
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

fn type_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::TypeError, message)
}

/// Source `broadcasting_shape_rule`.
pub fn broadcasting_shape_rule(
    name: &str,
    avals: &[&AbstractValueRef],
) -> Result<Vec<BigInt>, SourceError> {
    let mut shapes: Vec<Vec<BigInt>> = Vec::new();
    for aval in avals {
        if let Some(comparison) = aval.comparison()
            && !comparison.shape.is_empty()
        {
            shapes.push(comparison.shape);
        }
    }
    if shapes.is_empty() {
        return Ok(Vec::new());
    }
    try_broadcast_shapes(&shapes, name)
}

/// Source `dtypes.dtype_to_string` for diagnostics.
pub fn dtype_to_string(dtype: DType) -> String {
    dtype.name().to_owned()
}

fn kind_matches(dtype: DType, accepted: &[DTypeKind]) -> bool {
    accepted.contains(&dtype.kind())
}

/// Source `naryop_dtype_rule`.
pub fn naryop_dtype_rule(
    result_dtype: impl FnOnce(&[&AbstractValueRef]) -> DType,
    accepted_dtypes: &[&[DTypeKind]],
    name: &str,
    avals: &[&AbstractValueRef],
    require_same: bool,
    out_dtype: Option<DType>,
) -> Result<DType, SourceError> {
    if avals.len() != accepted_dtypes.len() {
        return Err(type_error(format!(
            "{name}: expected {} accepted dtype groups for {} avals",
            accepted_dtypes.len(),
            avals.len()
        )));
    }
    for (index, (aval, accepted)) in avals.iter().zip(accepted_dtypes.iter()).enumerate() {
        let comparison = aval.comparison().ok_or_else(|| {
            type_error(format!(
                "Attempting to pass an unexpected type to primitive {name}"
            ))
        })?;
        if !kind_matches(comparison.dtype, accepted) {
            if comparison.dtype == DType::Float0 {
                return Err(type_error(format!(
                    "Called {name} with a float0 at position {index}. float0s do not support any \
                     operations by design, because they are not compatible with non-trivial \
                     vector spaces. No implicit dtype conversion is done. You can use \
                     np.zeros_like(arr, dtype=np.float) to cast a float0 array to a regular \
                     zeros array. \nIf you didn't expect to get a float0 you might have \
                     accidentally taken a gradient with respect to an integer argument."
                )));
            }
            let typename = dtype_to_string(comparison.dtype);
            let typenames = accepted
                .iter()
                .map(|kind| format!("{kind:?}"))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(type_error(format!(
                "{name} does not accept dtype {typename} at position {index}. Accepted dtypes \
                 at position {index} are subtypes of {typenames}."
            )));
        }
    }
    if require_same && out_dtype.is_none() {
        check_same_dtypes(name, avals)?;
    }
    Ok(result_dtype(avals))
}

/// Source `check_same_dtypes`.
pub fn check_same_dtypes(name: &str, avals: &[&AbstractValueRef]) -> Result<(), SourceError> {
    if avals.len() < 2 {
        return Ok(());
    }
    let mut dtypes = Vec::with_capacity(avals.len());
    for aval in avals {
        let comparison = aval.comparison().ok_or_else(|| {
            type_error(format!(
                "Attempting to pass an unexpected type to primitive {name}"
            ))
        })?;
        if matches!(comparison.dtype, DType::String) {
            return Ok(());
        }
        dtypes.push(comparison.dtype);
    }
    let first = dtypes[0];
    if dtypes.iter().any(|dtype| *dtype != first) {
        let rendered = dtypes
            .iter()
            .map(|dtype| dtype.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(type_error(format!(
            "lax.{name} requires arguments to have the same dtypes, got {rendered}."
        )));
    }
    Ok(())
}

/// Source `_standard_weak_type_rule`.
pub fn standard_weak_type_rule(avals: &[&AbstractValueRef]) -> Result<bool, SourceError> {
    let mut weak = true;
    for aval in avals {
        let comparison = aval
            .comparison()
            .ok_or_else(|| type_error("Attempting to pass an unexpected type to a primitive"))?;
        weak = weak && comparison.weak_type;
    }
    Ok(weak)
}

/// Source `_default_memory_space_rule`.
pub fn default_memory_space_rule(
    prim_name: &str,
    avals: &[&AbstractValueRef],
) -> Result<MemorySpace, SourceError> {
    let mut comparisons = Vec::with_capacity(avals.len());
    for aval in avals {
        if let Some(comparison) = aval.comparison() {
            comparisons.push(comparison);
        }
    }
    if comparisons
        .iter()
        .all(|comparison| comparison.memory_space == MemorySpace::Any)
    {
        return Ok(MemorySpace::Any);
    }
    let mut previous: Option<&super::super::core::AvalComparison> = None;
    for comparison in &comparisons {
        if comparison.shape.is_empty() {
            continue;
        }
        if let Some(previous) = previous
            && previous.memory_space != comparison.memory_space
        {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "memory_space of all inputs passed to `{prim_name}` must be the same. Got \
                     one operand with type: {} and another operand with type: {}",
                    previous.memory_space, comparison.memory_space
                ),
            ));
        }
        previous = Some(comparison);
    }
    Ok(previous
        .map(|comparison| comparison.memory_space)
        .unwrap_or(MemorySpace::Device))
}

/// Source `standard_abstract_eval` for shaped avals.
///
/// `shape_rule`/`dtype_rule` are the translated rules; the sharding rule is
/// restricted to propagating identical opaque sharding handles.
pub fn standard_abstract_eval(
    prim_name: &str,
    shape_rule: impl FnOnce(&[&AbstractValueRef]) -> Result<Vec<BigInt>, SourceError>,
    dtype_rule: impl FnOnce(&[&AbstractValueRef]) -> Result<DType, SourceError>,
    avals: &[&AbstractValueRef],
) -> Result<AbstractValueRef, SourceError> {
    let mut comparisons = Vec::with_capacity(avals.len());
    for aval in avals {
        if aval.ref_parts().is_some() {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "Attempting to pass a Ref {} to a primitive: {prim_name} -- did you forget \
                     to unpack ([...]) the ref?",
                    aval.source_repr().unwrap_or_default()
                ),
            ));
        }
        let comparison = aval.comparison().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "Attempting to pass an unexpected type {} to a primitive: {prim_name}",
                    aval.source_repr().unwrap_or_default()
                ),
            )
        })?;
        comparisons.push(comparison);
    }
    let weak_type = comparisons.iter().all(|comparison| comparison.weak_type);
    let out_shape = shape_rule(avals)?;
    let out_dtype = dtype_rule(avals)?;
    let out_memory_space = default_memory_space_rule(prim_name, avals)?;
    let sharding = comparisons
        .iter()
        .filter_map(|comparison| comparison.sharding.clone())
        .next();
    let mut handles = Vec::new();
    for comparison in &comparisons {
        if let Some(handle) = &comparison.sharding {
            handles.push(handle.clone());
        }
    }
    if let Some(first) = handles.first()
        && handles
            .iter()
            .skip(1)
            .any(|handle| !std::sync::Arc::ptr_eq(first, handle))
    {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "{prim_name}: sharding rules require the unported sharding layer for mixed \
                 operand shardings"
            ),
        ));
    }
    Ok(AbstractValueRef::new(ShapedArray::new_with(
        out_shape,
        out_dtype,
        weak_type,
        sharding,
        comparisons
            .iter()
            .find_map(|comparison| comparison.manual_axis_type.clone()),
        out_memory_space,
        comparisons
            .iter()
            .find_map(|comparison| comparison.layout.clone()),
    )))
}

/// Register a standard abstract-evaluation callback on a primitive.
///
/// Callback arguments follow the primitive convention: each value is a handle
/// wrapping an [`AbstractValueRef`].
pub fn register_standard_abstract_eval(
    primitive: &super::super::core::Primitive,
    name: &'static str,
    shape_rule: impl Fn(&[&AbstractValueRef]) -> Result<Vec<BigInt>, SourceError>
    + Send
    + Sync
    + 'static,
    dtype_rule: impl Fn(&[&AbstractValueRef]) -> Result<DType, SourceError> + Send + Sync + 'static,
) {
    let shape_rule = std::sync::Arc::new(shape_rule);
    let dtype_rule = std::sync::Arc::new(dtype_rule);
    primitive.def_abstract_eval(std::sync::Arc::new(
        move |args: &[super::super::core::CoreIrValue], _params: &JaxprParams| {
            let mut avals = Vec::with_capacity(args.len());
            for arg in args {
                let aval = (&**arg as &dyn std::any::Any)
                    .downcast_ref::<AbstractValueRef>()
                    .ok_or_else(|| {
                        CoreIrError::Source(SourceError::new(
                            SourceErrorClass::TypeError,
                            format!("{name} abstract_eval received a non-aval argument"),
                        ))
                    })?;
                avals.push(aval.clone());
            }
            let refs: Vec<&AbstractValueRef> = avals.iter().collect();
            let out = standard_abstract_eval(
                name,
                |avals| shape_rule(avals),
                |avals| dtype_rule(avals),
                &refs,
            )
            .map_err(CoreIrError::Source)?;
            Ok(std::sync::Arc::new(out) as super::super::core::CoreIrValue)
        },
    ));
}
