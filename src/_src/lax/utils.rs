//! Shared shape, dtype, validation, AD, batching, and primitive-binding helpers
//! for `jax._src.lax`.

use std::sync::Arc;

use indexmap::IndexMap;

use super::super::api::detect_parent_trace;
use super::super::array::{Array, array_val, default_array_provider, host_value_to_array};
use super::super::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, JaxprParams, JaxprTuple, Primitive, PrimitiveRef,
    ShapedArray, SourceError, SourceErrorClass,
};
use super::super::dtypes::{DType, DTypeKind};
use super::super::interpreters::ad::{AdProvider, bind_primitive_with_parent};
use super::super::interpreters::batching::{
    BatchDim, bind_batch_primitive_with_parent, register_fancy_batcher, shape_batch_core,
};

/// Build a [`JaxprParams`] map from key/value entries.
pub(crate) fn make_params(entries: Vec<(&str, CoreIrValue)>) -> JaxprParams {
    let mut map = IndexMap::new();
    for (k, v) in entries {
        map.insert(k.to_owned(), v);
    }
    Arc::new(std::sync::RwLock::new(map))
}

/// Empty [`JaxprParams`].
pub(crate) fn empty_params() -> JaxprParams {
    Arc::new(std::sync::RwLock::new(IndexMap::new()))
}

/// Bind a primitive through the deepest active trace (or eager [`ArrayRuntimeProvider`]).
pub(crate) fn lax_bind(
    prim: &Primitive,
    args: &[CoreIrValue],
    params: JaxprParams,
) -> Result<CoreIrValue, SourceError> {
    let prov = default_array_provider();
    let parent = detect_parent_trace(args);
    let pref = PrimitiveRef::from(prim);
    bind_primitive_with_parent(parent.as_ref(), &pref, args, &params, prov.as_ref()).map_err(
        |err| {
            SourceError::new(
                err.source_class().unwrap_or(SourceErrorClass::RuntimeError),
                err.to_string(),
            )
        },
    )
}

/// Bind a primitive against an explicit parent trace during AD rules.
pub(crate) fn lax_bind_with_parent(
    parent: Option<&CoreIrValue>,
    prim: &Primitive,
    args: &[CoreIrValue],
    params: &JaxprParams,
    provider: &dyn AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let pref = PrimitiveRef::from(prim);
    bind_primitive_with_parent(parent, &pref, args, params, provider)
}

/// Extract concrete [`ShapedArray`] references from `abstract_eval` arguments.
pub(crate) fn extract_avals(args: &[CoreIrValue]) -> Result<Vec<ShapedArray>, CoreIrError> {
    let mut out = Vec::with_capacity(args.len());
    for arg in args {
        let aval_ref = arg.downcast_ref::<AbstractValueRef>().ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "expected AbstractValueRef in abstract_eval",
            ))
        })?;
        let shaped = aval_ref.downcast_ref::<ShapedArray>().ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "expected ShapedArray in lax abstract_eval",
            ))
        })?;
        out.push(shaped.clone());
    }
    Ok(out)
}

/// Coerce any concrete host scalar or [`Array`] into an [`Array`].
pub(crate) fn core_to_array(val: &CoreIrValue) -> Result<Array, CoreIrError> {
    host_value_to_array(val).map_err(CoreIrError::Source)
}

/// Box a [`ShapedArray`] as an `AbstractValueRef` inside `CoreIrValue` for `def_abstract_eval`.
pub(crate) fn shaped_out(shaped: ShapedArray) -> CoreIrValue {
    Arc::new(AbstractValueRef::new(shaped))
}

/// Source `jax._src.lax.utils.input_dtype`: return `out_dtype` if specified else `aval.dtype()`.
pub fn input_dtype(aval: &ShapedArray, out_dtype: Option<DType>) -> DType {
    out_dtype.unwrap_or_else(|| aval.dtype())
}

/// Canonicalize negative or positive `axis` within `0..ndim`.
pub fn canonicalize_axis(axis: isize, ndim: usize) -> Result<usize, SourceError> {
    let rank = isize::try_from(ndim)
        .map_err(|_| SourceError::new(SourceErrorClass::ValueError, "tensor rank overflow"))?;
    let norm = if axis < 0 { axis + rank } else { axis };
    if norm < 0 || norm >= rank {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!("axis {axis} is out of bounds for array of dimension {ndim}"),
        ));
    }
    Ok(norm as usize)
}

/// Right-aligned NumPy shape broadcasting supporting scalars and zero-sized dimensions.
pub fn broadcast_shapes(shapes: &[&[usize]]) -> Result<Vec<usize>, SourceError> {
    if shapes.is_empty() {
        return Ok(Vec::new());
    }
    let max_ndim = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out = vec![1usize; max_ndim];
    for (ax_rev, slot) in out.iter_mut().rev().enumerate() {
        let mut cur = 1usize;
        let mut saw_non_one = false;
        for &sh in shapes {
            if ax_rev >= sh.len() {
                continue;
            }
            let d = sh[sh.len() - 1 - ax_rev];
            if d != 1 {
                if saw_non_one && cur != d {
                    return Err(SourceError::new(
                        SourceErrorClass::ValueError,
                        format!("Incompatible shapes for broadcasting: {shapes:?}"),
                    ));
                }
                cur = d;
                saw_non_one = true;
            }
        }
        *slot = cur;
    }
    Ok(out)
}

/// Upstream `_try_broadcast_shapes`: strict same-rank broadcasting (`d` matches or is `1`).
pub fn try_broadcast_shapes(shapes: &[&[usize]], name: &str) -> Result<Vec<usize>, SourceError> {
    if shapes.is_empty() {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!("{name}: At least one shape is required."),
        ));
    }
    let rank = shapes[0].len();
    if shapes.iter().any(|s| s.len() != rank) {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!("{name}: arrays must have the same number of dimensions, got {shapes:?}"),
        ));
    }
    let mut out = Vec::with_capacity(rank);
    for ax in 0..rank {
        let mut non_one: Option<usize> = None;
        for &sh in shapes {
            let d = sh[ax];
            if d != 1 {
                if let Some(prev) = non_one
                    && prev != d
                {
                    return Err(SourceError::new(
                        SourceErrorClass::TypeError,
                        format!("{name} got incompatible shapes for broadcasting: {shapes:?}"),
                    ));
                }
                non_one = Some(d);
            }
        }
        out.push(non_one.unwrap_or(1));
    }
    Ok(out)
}

/// Upstream `jax._src.lax.lax.broadcasting_shape_rule`: scalars broadcast with any rank;
/// non-scalar arguments must share rank and broadcast via [`try_broadcast_shapes`].
pub fn broadcasting_shape_rule(
    name: &str,
    avals: &[&ShapedArray],
) -> Result<Vec<usize>, SourceError> {
    let non_scalars: Vec<&[usize]> = avals
        .iter()
        .map(|a| a.shape())
        .filter(|s| !s.is_empty())
        .collect();
    if non_scalars.is_empty() {
        return Ok(Vec::new());
    }
    try_broadcast_shapes(&non_scalars, name)
}

pub fn check_same_dtypes(name: &str, avals: &[&ShapedArray]) -> Result<(), SourceError> {
    let Some(first) = avals.first() else {
        return Ok(());
    };
    let expected = first.dtype();
    for a in &avals[1..] {
        if a.dtype() != expected {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                format!(
                    "{name} requires arguments to have the same dtypes, got {:?} and {:?}",
                    expected,
                    a.dtype()
                ),
            ));
        }
    }
    Ok(())
}

pub fn check_floating_or_complex(name: &str, aval: &ShapedArray) -> Result<(), SourceError> {
    match aval.dtype().kind() {
        DTypeKind::RealFloating | DTypeKind::ComplexFloating => Ok(()),
        _ => Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "{name} requires floating or complex dtype, got {:?}",
                aval.dtype()
            ),
        )),
    }
}

pub fn check_real_floating(name: &str, aval: &ShapedArray) -> Result<(), SourceError> {
    if aval.dtype().kind() == DTypeKind::RealFloating {
        Ok(())
    } else {
        Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "{name} requires real floating dtype, got {:?}",
                aval.dtype()
            ),
        ))
    }
}

pub fn check_int_or_bool(name: &str, aval: &ShapedArray) -> Result<(), SourceError> {
    match aval.dtype().kind() {
        DTypeKind::Bool | DTypeKind::SignedInteger | DTypeKind::UnsignedInteger => Ok(()),
        _ => Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "{name} requires integer or bool dtype, got {:?}",
                aval.dtype()
            ),
        )),
    }
}

pub(crate) fn complex_real_part_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Complex64 | DType::Complex32 | DType::Bcomplex32 => DType::Float32,
        DType::Complex128 => DType::Float64,
        other => other,
    }
}

pub(crate) fn make_complex_dtype(dtype: DType) -> Result<DType, SourceError> {
    match dtype {
        DType::Float32 | DType::Float16 | DType::Bfloat16 => Ok(DType::Complex64),
        DType::Float64 => Ok(DType::Complex128),
        _ => Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!("complex requires real floating arguments, got {dtype:?}"),
        )),
    }
}

pub(crate) fn typed_array_from_f64(shape: &[usize], dtype: DType, val: f64) -> CoreIrValue {
    array_val(Array::full_f64(shape, val, dtype).expect("numeric dtype in typed_array_from_f64"))
}

pub(crate) fn unbox_bool_param(params: &JaxprParams, key: &str) -> Result<bool, CoreIrError> {
    let guard = params.read().expect("params lock poisoned");
    guard
        .get(key)
        .and_then(|v| v.downcast_ref::<bool>().copied())
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::KeyError,
                format!("missing bool param '{key}'"),
            ))
        })
}

pub(crate) fn unbox_usize_param(params: &JaxprParams, key: &str) -> Result<usize, CoreIrError> {
    let guard = params.read().expect("params lock poisoned");
    guard
        .get(key)
        .and_then(|v| v.downcast_ref::<usize>().copied())
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::KeyError,
                format!("missing usize param '{key}'"),
            ))
        })
}

pub(crate) fn unbox_usize_vec_param(
    params: &JaxprParams,
    key: &str,
) -> Result<Vec<usize>, CoreIrError> {
    let guard = params.read().expect("params lock poisoned");
    guard
        .get(key)
        .and_then(|v| v.downcast_ref::<Vec<usize>>().cloned())
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::KeyError,
                format!("missing Vec<usize> param '{key}'"),
            ))
        })
}

pub(crate) fn unbox_dtype_param(params: &JaxprParams, key: &str) -> Result<DType, CoreIrError> {
    let guard = params.read().expect("params lock poisoned");
    guard
        .get(key)
        .and_then(|v| v.downcast_ref::<DType>().copied())
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::KeyError,
                format!("missing DType param '{key}'"),
            ))
        })
}

fn count_multi_outs(prim: &Primitive, val: &CoreIrValue) -> usize {
    if prim.multiple_results() {
        val.downcast_ref::<JaxprTuple>()
            .map_or(1, |t| t.items().len())
    } else {
        1
    }
}

/// Register a rank-preserving strict-`lax` broadcasting batcher for multi-arg elementwise ops.
///
/// Mapped args move their batch axis to `0`; unmapped non-scalar args expand leading `1` axes so
/// [`broadcasting_shape_rule`] matches the mapped batch rank while scalars remain `[]`.
pub(crate) fn def_lax_broadcasting(prim: &Primitive) {
    let prim_clone = prim.clone();
    register_fancy_batcher(
        prim,
        Arc::new(move |parent, _axis_data, args, dims, params, provider| {
            let prim_ref = PrimitiveRef::from(&prim_clone);
            if dims.iter().all(BatchDim::is_not_mapped) {
                let o =
                    bind_batch_primitive_with_parent(parent, &prim_ref, args, params, provider)?;
                let n = count_multi_outs(&prim_clone, &o);
                return Ok((o, vec![BatchDim::NotMapped; n]));
            }
            let mut front_args = Vec::with_capacity(args.len());
            let mut max_ndim = 0usize;
            for (x, d) in args.iter().zip(dims.iter()) {
                let adjusted = if let Some(ax) = d.as_axis() {
                    if ax == 0 {
                        Arc::clone(x)
                    } else {
                        provider.moveaxis(parent, Arc::clone(x), ax, 0)?
                    }
                } else {
                    Arc::clone(x)
                };
                max_ndim = max_ndim.max(shape_batch_core(provider, &adjusted)?.len());
                front_args.push(adjusted);
            }
            let mut aligned = Vec::with_capacity(front_args.len());
            for (x, d) in front_args.into_iter().zip(dims.iter()) {
                let nd = shape_batch_core(provider, &x)?.len();
                if d.is_not_mapped() && nd == 0 {
                    aligned.push(x);
                } else if nd < max_ndim {
                    let expand: Vec<usize> = (0..(max_ndim - nd)).collect();
                    aligned.push(provider.expand_dims(parent, x, &expand)?);
                } else {
                    aligned.push(x);
                }
            }
            let out =
                bind_batch_primitive_with_parent(parent, &prim_ref, &aligned, params, provider)?;
            let n = count_multi_outs(&prim_clone, &out);
            Ok((out, vec![BatchDim::Axis(0); n]))
        }),
    );
}

/// Align host operands (`Array` or scalars) to the shape computed by `broadcasting_shape_rule`
/// and validate matching dtypes before returning dense operands in the target shape.
pub(crate) fn align_lax_binary_arrays(
    name: &str,
    lhs: &CoreIrValue,
    rhs: &CoreIrValue,
) -> Result<(Array, Array, Vec<usize>, DType, bool), CoreIrError> {
    let a = core_to_array(lhs)?;
    let b = core_to_array(rhs)?;
    let a_av = a.aval();
    let b_av = b.aval();
    check_same_dtypes(name, &[&a_av, &b_av]).map_err(CoreIrError::Source)?;
    let out_shape = broadcasting_shape_rule(name, &[&a_av, &b_av]).map_err(CoreIrError::Source)?;
    let weak = a.weak_type() && b.weak_type();
    let bcast = |arr: Array| -> Result<Array, CoreIrError> {
        if arr.shape() == out_shape.as_slice() {
            Ok(arr)
        } else if arr.ndim() == 0 {
            arr.broadcast_in_dim_host(out_shape.clone(), &[])
                .map_err(CoreIrError::Source)
        } else {
            let dims: Vec<usize> = (0..arr.ndim()).collect();
            arr.broadcast_in_dim_host(out_shape.clone(), &dims)
                .map_err(CoreIrError::Source)
        }
    };
    let ba = bcast(a)?;
    let bb = bcast(b)?;
    let dtype = ba.dtype();
    Ok((ba, bb, out_shape, dtype, weak))
}
