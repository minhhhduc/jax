use super::*;

pub fn defvectorized(prim: &Primitive) {
    register_fancy_batcher(prim, vectorized_batcher_rule(prim));
}

pub(super) fn vectorized_batcher_rule(prim: &Primitive) -> FancyBatcherRule {
    let prim_clone = prim.clone();
    Arc::new(
        move |parent, _axis_data, batched_args, batch_dims, params, provider| {
            vectorized_batcher(
                &prim_clone,
                parent,
                batched_args,
                batch_dims,
                params,
                provider,
            )
        },
    )
}

struct BatchDimsErrorArguments {
    dims: Arc<[BatchDim]>,
}

fn batch_dims_repr(
    batch_dims: &[BatchDim],
    provider: &dyn BatchProvider,
) -> Result<String, SourceError> {
    let mut repr = String::from("(");
    for (index, dim) in batch_dims.iter().enumerate() {
        if index > 0 {
            repr.push_str(", ");
        }
        match dim {
            BatchDim::NotMapped => repr.push_str("None"),
            BatchDim::Axis(axis) => repr.push_str(&axis.to_string()),
            BatchDim::Custom(value) => repr.push_str(&provider.batch_dim_repr(value)?),
        }
    }
    if batch_dims.len() == 1 {
        repr.push(',');
    }
    repr.push(')');
    Ok(repr)
}

fn batch_dims_builtin_repr(batch_dims: &[BatchDim]) -> String {
    let mut repr = String::from("(");
    for (index, dim) in batch_dims.iter().enumerate() {
        if index > 0 {
            repr.push_str(", ");
        }
        match dim {
            BatchDim::NotMapped => repr.push_str("None"),
            BatchDim::Axis(axis) => repr.push_str(&axis.to_string()),
            BatchDim::Custom(_) => unreachable!("custom dimensions need provider repr"),
        }
    }
    if batch_dims.len() == 1 {
        repr.push(',');
    }
    repr.push(')');
    repr
}

/// Render a vectorized batcher error through the provider's fallible source
/// representation seam.  `Display` keeps deferred errors non-fallible and
/// therefore returns the stored marker until this function is requested.
pub fn try_vectorized_batcher_error_message(
    error: &CoreIrError,
    provider: &dyn BatchProvider,
) -> Result<String, SourceError> {
    let CoreIrError::Source(source) = error else {
        return Ok(error.to_string());
    };
    source.try_message_with::<BatchDimsErrorArguments, _>(|arguments| {
        batch_dims_repr(&arguments.dims, provider)
    })
}

pub fn vectorized_batcher(
    prim: &Primitive,
    parent: Option<&CoreIrValue>,
    batched_args: &[CoreIrValue],
    batch_dims: &[BatchDim],
    params: &JaxprParams,
    provider: &dyn BatchProvider,
) -> Result<(CoreIrValue, Vec<BatchDim>), CoreIrError> {
    let prim_ref = PrimitiveRef::from(prim);
    if batch_dims.iter().all(BatchDim::is_not_mapped) {
        let o =
            bind_batch_primitive_with_parent(parent, &prim_ref, batched_args, params, provider)?;
        let n = if prim.multiple_results() {
            unpack_multi_values(&o)?.len()
        } else {
            1
        };
        return Ok((o, vec![BatchDim::NotMapped; n]));
    }
    let first = &batch_dims[0];
    let equal = batch_dims.iter().skip(1).try_fold(true, |equal, dim| {
        if !equal {
            return Ok(false);
        }
        match (first, dim) {
            (BatchDim::NotMapped, BatchDim::NotMapped) => Ok(true),
            (BatchDim::Axis(left), BatchDim::Axis(right)) => Ok(left == right),
            (BatchDim::NotMapped, BatchDim::Axis(_)) | (BatchDim::Axis(_), BatchDim::NotMapped) => {
                Ok(false)
            }
            _ => provider.batch_dim_equal(first, dim),
        }
    })?;
    if !equal {
        let source = if batch_dims
            .iter()
            .any(|dim| matches!(dim, BatchDim::Custom(_)))
        {
            SourceError::with_arguments(
                SourceErrorClass::AssertionError,
                "<deferred vectorized batch_dims>",
                BatchDimsErrorArguments {
                    dims: Arc::from(batch_dims.to_vec()),
                },
            )
        } else {
            SourceError::new(
                SourceErrorClass::AssertionError,
                batch_dims_builtin_repr(batch_dims),
            )
        };
        return Err(CoreIrError::Source(source));
    }
    let o = bind_batch_primitive_with_parent(parent, &prim_ref, batched_args, params, provider)?;
    let n = if prim.multiple_results() {
        unpack_multi_values(&o)?.len()
    } else {
        1
    };
    Ok((o, vec![first.clone(); n]))
}

pub fn defbroadcasting(prim: &Primitive) {
    let prim_clone = prim.clone();
    register_fancy_batcher(
        prim,
        Arc::new(move |parent, _axis_data, args, dims, params, provider| {
            broadcast_batcher(&prim_clone, parent, args, dims, params, provider)
        }),
    );
}

pub fn broadcast_batcher(
    prim: &Primitive,
    parent: Option<&CoreIrValue>,
    args: &[CoreIrValue],
    dims: &[BatchDim],
    params: &JaxprParams,
    provider: &dyn BatchProvider,
) -> Result<(CoreIrValue, Vec<BatchDim>), CoreIrError> {
    let prim_ref = PrimitiveRef::from(prim);
    if args.len() <= 1 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "broadcast_batcher requires at least 2 arguments",
        )));
    }
    if dims.iter().all(BatchDim::is_not_mapped) {
        let o = bind_batch_primitive_with_parent(parent, &prim_ref, args, params, provider)?;
        let n = if prim.multiple_results() {
            unpack_multi_values(&o)?.len()
        } else {
            1
        };
        return Ok((o, vec![BatchDim::NotMapped; n]));
    }
    let mut ref_shape: Option<Vec<usize>> = None;
    let mut ref_dim: Option<usize> = None;
    for (x, d) in args.iter().zip(dims.iter()) {
        if let Some(ax) = d.as_axis() {
            ref_shape = Some(shape_batch_core(provider, x)?);
            ref_dim = Some(ax);
            break;
        }
    }
    let target_shape = ref_shape.ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "missing integer batch axis in broadcast_batcher",
        ))
    })?;
    let target_dim = ref_dim.expect("ref_dim set");

    let mut all_agree = true;
    for (x, d) in args.iter().zip(dims.iter()) {
        let sh = shape_batch_core(provider, x)?;
        if !sh.is_empty() && (sh != target_shape || d.as_axis() != Some(target_dim)) {
            all_agree = false;
            break;
        }
    }
    if all_agree {
        let out = bind_batch_primitive_with_parent(parent, &prim_ref, args, params, provider)?;
        let n = if prim.multiple_results() {
            unpack_multi_values(&out)?.len()
        } else {
            1
        };
        return Ok((out, vec![BatchDim::Axis(target_dim); n]));
    }

    let mut front_args = Vec::with_capacity(args.len());
    let mut max_ndim = 0usize;
    for (x, d) in args.iter().zip(dims.iter()) {
        let sh = shape_batch_core(provider, x)?;
        let adjusted = if !sh.is_empty() {
            bdim_at_front(parent, Arc::clone(x), d, 1, None, provider)?
        } else {
            Arc::clone(x)
        };
        max_ndim = max_ndim.max(shape_batch_core(provider, &adjusted)?.len());
        front_args.push(adjusted);
    }

    let mut final_args = Vec::with_capacity(front_args.len());
    for (x, d) in front_args.into_iter().zip(dims.iter()) {
        let nd = shape_batch_core(provider, &x)?.len();
        if d.is_not_mapped() || nd == max_ndim {
            final_args.push(x);
        } else {
            let expand: Vec<usize> = (nd..max_ndim).collect();
            final_args.push(provider.expand_dims(parent, x, &expand)?);
        }
    }
    let out = bind_batch_primitive_with_parent(parent, &prim_ref, &final_args, params, provider)?;
    let n = if prim.multiple_results() {
        unpack_multi_values(&out)?.len()
    } else {
        1
    };
    Ok((out, vec![BatchDim::Axis(0); n]))
}

pub fn defreducer(prim: &Primitive) {
    let prim_clone = prim.clone();
    register_fancy_batcher(
        prim,
        Arc::new(
            move |parent, _axis_data, batched_args, batch_dims, params, provider| {
                reducer_batcher(
                    &prim_clone,
                    parent,
                    batched_args,
                    batch_dims,
                    params,
                    provider,
                )
            },
        ),
    );
}

pub fn reducer_batcher(
    prim: &Primitive,
    parent: Option<&CoreIrValue>,
    batched_args: &[CoreIrValue],
    batch_dims: &[BatchDim],
    params: &JaxprParams,
    provider: &dyn BatchProvider,
) -> Result<(CoreIrValue, Vec<BatchDim>), CoreIrError> {
    let prim_ref = PrimitiveRef::from(prim);
    if batch_dims.iter().all(BatchDim::is_not_mapped) {
        let o =
            bind_batch_primitive_with_parent(parent, &prim_ref, batched_args, params, provider)?;
        return Ok((o, vec![BatchDim::NotMapped]));
    }
    if batched_args.len() != 1 || batch_dims.len() != 1 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "reducer_batcher expects 1 operand",
        )));
    }
    let operand = &batched_args[0];
    let bdim = batch_dims[0].as_axis().ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "reducer_batcher requires integer bdim",
        ))
    })?;
    let orig_axes = {
        let guard = params.read().expect("reducer params lock poisoned");
        guard
            .get("axes")
            .and_then(|v| (&**v as &dyn Any).downcast_ref::<Vec<usize>>())
            .cloned()
            .ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::KeyError,
                    "reducer_batcher requires Vec<usize> params[\"axes\"]",
                ))
            })?
    };
    let shifted_axes: Vec<usize> = orig_axes
        .into_iter()
        .map(|a| if a < bdim { a } else { a + 1 })
        .collect();
    let op_shape = shape_batch_core(provider, operand)?;
    let ndim = op_shape.len();
    let remaining: Vec<usize> = (0..ndim).filter(|a| !shifted_axes.contains(a)).collect();
    let bdim_out = remaining.iter().position(|&a| a == bdim).ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "batch axis was reduced away in reducer_batcher",
        ))
    })?;

    let mut new_params_map = params.read().expect("reducer params lock poisoned").clone();
    new_params_map.insert("axes".to_owned(), Arc::new(shifted_axes) as CoreIrValue);
    if new_params_map.contains_key("input_shape") {
        new_params_map.insert("input_shape".to_owned(), Arc::new(op_shape));
    }
    let new_params = Arc::new(RwLock::new(new_params_map));
    let out = bind_batch_primitive_with_parent(
        parent,
        &prim_ref,
        std::slice::from_ref(operand),
        &new_params,
        provider,
    )?;
    Ok((out, vec![BatchDim::Axis(bdim_out)]))
}

pub fn expand_dims_batcher(
    prim: &Primitive,
    parent: Option<&CoreIrValue>,
    args: &[CoreIrValue],
    dims: &[BatchDim],
    params: &JaxprParams,
    provider: &dyn BatchProvider,
) -> Result<(CoreIrValue, Vec<BatchDim>), CoreIrError> {
    // The source constructs a set comprehension over every mapped argument
    // before unpacking exactly one element.  In particular, a later shape
    // failure wins over a size mismatch already seen in an earlier argument.
    let mut sizes = std::collections::HashSet::new();
    for (x, d) in args.iter().zip(dims.iter()) {
        if let Some(bd) = d.as_axis() {
            let shape = shape_batch_core(provider, x)?;
            if bd > isize::MAX as usize {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::IndexError,
                    "cannot fit 'int' into an index-sized integer",
                )));
            }
            let sz = shape.get(bd).copied().ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::IndexError,
                    "tuple index out of range",
                ))
            })?;
            sizes.insert(sz);
        }
    }
    let size = match sizes.len() {
        1 => sizes.into_iter().next().expect("one batch size exists"),
        0 => {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "not enough values to unpack (expected 1, got 0)",
            )));
        }
        _ => {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "too many values to unpack (expected 1)",
            )));
        }
    };
    let mut aligned = Vec::with_capacity(args.len());
    for (x, d) in args.iter().zip(dims.iter()) {
        aligned.push(bdim_at_front(
            parent,
            Arc::clone(x),
            d,
            size,
            None,
            provider,
        )?);
    }
    let out = bind_batch_primitive_with_parent(
        parent,
        &PrimitiveRef::from(prim),
        &aligned,
        params,
        provider,
    )?;
    let n = if prim.multiple_results() {
        unpack_multi_values(&out)?.len()
    } else {
        1
    };
    Ok((out, vec![BatchDim::Axis(0); n]))
}

/// Source `ad_util.add_jaxvals`: bind `add_jaxvals_p` so the owning trace
/// (eager impl or parent `DynamicJaxprTrace`) decides how the add happens.
fn add_jaxvals_with_parent(
    parent: Option<&CoreIrValue>,
    x: CoreIrValue,
    y: CoreIrValue,
    provider: &dyn BatchProvider,
) -> Result<CoreIrValue, CoreIrError> {
    bind_batch_primitive_with_parent(
        parent,
        &PrimitiveRef::from(ad_util::add_jaxvals_p()),
        &[x, y],
        &JaxprParams::default(),
        provider,
    )
}

pub fn add_batched(
    parent: Option<&CoreIrValue>,
    axis_data: &AxisData,
    batched_args: &[CoreIrValue],
    batch_dims: &[BatchDim],
    _params: &JaxprParams,
    provider: &dyn BatchProvider,
) -> Result<(CoreIrValue, Vec<BatchDim>), CoreIrError> {
    let x = Arc::clone(&batched_args[0]);
    let y = Arc::clone(&batched_args[1]);
    let bdx = &batch_dims[0];
    let bdy = &batch_dims[1];
    if bdx.is_not_mapped() && bdy.is_not_mapped() {
        return Ok((
            add_jaxvals_with_parent(parent, x, y, provider)?,
            vec![BatchDim::NotMapped],
        ));
    }
    let mesh_axis = axis_data.explicit_mesh_axis.as_deref();
    if bdx == bdy {
        return Ok((
            add_jaxvals_with_parent(parent, x, y, provider)?,
            vec![bdx.clone()],
        ));
    }
    match (bdx.as_axis(), bdy.as_axis()) {
        (None, Some(ay)) => {
            let sz = shape_batch_core(provider, &y)?[ay];
            let xb = provider.broadcast(parent, x, sz, ay, mesh_axis)?;
            Ok((
                add_jaxvals_with_parent(parent, xb, y, provider)?,
                vec![BatchDim::Axis(ay)],
            ))
        }
        (Some(ax), None) => {
            let sz = shape_batch_core(provider, &x)?[ax];
            let yb = provider.broadcast(parent, y, sz, ax, mesh_axis)?;
            Ok((
                add_jaxvals_with_parent(parent, x, yb, provider)?,
                vec![BatchDim::Axis(ax)],
            ))
        }
        (Some(ax), Some(ay)) => {
            let xm = provider.moveaxis(parent, x, ax, ay)?;
            Ok((
                add_jaxvals_with_parent(parent, xm, y, provider)?,
                vec![BatchDim::Axis(ay)],
            ))
        }
        _ => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "add_batched does not support custom non-integer batch dims",
        ))),
    }
}

// ---------------------------------------------------------------------------
// Axis Manipulation Utilities & Jaxpr Batching
// ---------------------------------------------------------------------------

pub fn _merge_bdims(
    x: &BatchDim,
    y: &BatchDim,
    provider: &dyn BatchProvider,
) -> Result<BatchDim, CoreIrError> {
    let equal = match (x, y) {
        (BatchDim::Custom(_), _) | (_, BatchDim::Custom(_)) => provider.batch_dim_equal(x, y)?,
        (BatchDim::NotMapped, BatchDim::NotMapped) => true,
        (BatchDim::Axis(left), BatchDim::Axis(right)) => left == right,
        _ => false,
    };
    if equal || y.is_not_mapped() {
        Ok(x.clone())
    } else if x.is_not_mapped() {
        Ok(y.clone())
    } else {
        Ok(x.clone())
    }
}

/// Compatibility alias for callers using the pre-source-name Rust spelling.
pub fn merge_bdims(
    x: &BatchDim,
    y: &BatchDim,
    provider: &dyn BatchProvider,
) -> Result<BatchDim, CoreIrError> {
    _merge_bdims(x, y, provider)
}

pub fn matchaxis(
    parent: Option<&CoreIrValue>,
    axis_data: &AxisData,
    src: &BatchDim,
    dst: &OutAxisDest,
    x: CoreIrValue,
    sum_match: bool,
    provider: &dyn BatchProvider,
) -> Result<CoreIrValue, CoreIrError> {
    if let Err(error) = typeof_batch_core(provider, &x) {
        if !error
            .source_class()
            .is_some_and(SourceErrorClass::is_type_error)
        {
            return Err(error);
        }
        let (value_repr, type_repr) = provider
            .invalid_output_repr(&x)
            .map_err(CoreIrError::Source)?;
        let message = format!(
            "Output from batched function {value_repr} with type {type_repr} is not a valid JAX type"
        );
        return Err(CoreIrError::Source(match error {
            CoreIrError::Source(source) => {
                SourceError::with_cause(SourceErrorClass::TypeError, message, source)
            }
            _ => SourceError::new(SourceErrorClass::TypeError, message),
        }));
    }
    let same = match (src, dst) {
        (BatchDim::NotMapped, OutAxisDest::NotMapped) => true,
        (BatchDim::Axis(a), OutAxisDest::Axis(b)) => a == b,
        (_, OutAxisDest::Infer) => true,
        _ => false,
    };
    if same {
        return Ok(x);
    }
    match (src, dst) {
        (BatchDim::Axis(s), OutAxisDest::Axis(d)) => provider.moveaxis(parent, x, *s, *d),
        (BatchDim::NotMapped, OutAxisDest::Axis(d)) => {
            let ndim = shape_batch_core(provider, &x)?.len();
            let axis = canonicalize_axis_usize(*d as isize, ndim + 1)?;
            provider.broadcast(
                parent,
                x,
                axis_data.size,
                axis,
                axis_data.explicit_mesh_axis.as_deref(),
            )
        }
        (BatchDim::NotMapped, OutAxisDest::Sum) => Ok(x),
        (BatchDim::Axis(s), OutAxisDest::NotMapped) if sum_match => {
            provider.sum_axis(parent, x, *s)
        }
        (BatchDim::Axis(s), OutAxisDest::Sum) => provider.sum_axis(parent, x, *s),
        _ => {
            if let Some(ref name) = axis_data.name {
                Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "vmap has mapped output (axis_name={name}) but out_axes is {}",
                        out_axes_repr(dst)
                    ),
                )))
            } else {
                Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::SpecMatchError,
                    SpecMatchError::new(None, src.clone(), dst.clone()).to_string(),
                )))
            }
        }
    }
}

pub fn matchaxis_symzeros(
    parent: Option<&CoreIrValue>,
    axis_data: &AxisData,
    src: &BatchDim,
    dst: &OutAxisDest,
    x: CoreIrValue,
    sum_match: bool,
    provider: &dyn BatchProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let zero_aval = if let Some(z) = (&*x as &dyn Any).downcast_ref::<Zero>() {
        Some((true, z.aval.clone()))
    } else {
        (&*x as &dyn Any)
            .downcast_ref::<SymbolicZero>()
            .map(|sz| (false, sz.aval.clone()))
    };
    if let Some((is_internal_zero, aval)) = zero_aval {
        let same = match (src, dst) {
            (BatchDim::NotMapped, OutAxisDest::NotMapped) => true,
            (BatchDim::Axis(a), OutAxisDest::Axis(b)) => a == b,
            _ => false,
        };
        if same {
            return Ok(x);
        }
        let wrap = |new_aval: AbstractValueRef| -> CoreIrValue {
            if is_internal_zero {
                Arc::new(Zero::new(new_aval))
            } else {
                Arc::new(SymbolicZero::new(new_aval))
            }
        };
        match (src, dst) {
            (BatchDim::Axis(s), OutAxisDest::Axis(d)) => {
                let mapped = provider.mapped_aval(axis_data.size, *s, &aval)?;
                let unmapped = provider.unmapped_aval(
                    axis_data.size,
                    *d,
                    &mapped,
                    axis_data.explicit_mesh_axis.as_deref(),
                )?;
                Ok(wrap(unmapped))
            }
            (BatchDim::NotMapped, OutAxisDest::Axis(d)) => {
                let unmapped = provider.unmapped_aval(
                    axis_data.size,
                    *d,
                    &aval,
                    axis_data.explicit_mesh_axis.as_deref(),
                )?;
                Ok(wrap(unmapped))
            }
            (BatchDim::Axis(s), OutAxisDest::NotMapped) if sum_match => {
                let mapped = provider.mapped_aval(axis_data.size, *s, &aval)?;
                Ok(wrap(mapped))
            }
            _ => Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "mismatched symbolic zero axis ({:?}, {src:?}, {dst:?})",
                    axis_data.name
                ),
            ))),
        }
    } else {
        matchaxis(parent, axis_data, src, dst, x, sum_match, provider)
    }
}

pub fn bdim_at_front(
    parent: Option<&CoreIrValue>,
    x: CoreIrValue,
    bdim: &BatchDim,
    size: usize,
    mesh_axis: Option<&[String]>,
    provider: &dyn BatchProvider,
) -> Result<CoreIrValue, CoreIrError> {
    match bdim {
        BatchDim::NotMapped => provider.broadcast(parent, x, size, 0, mesh_axis),
        BatchDim::Axis(ax) => provider.moveaxis(parent, x, *ax, 0),
        BatchDim::Custom(_) => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "bdim_at_front expects integer or unmapped BatchDim",
        ))),
    }
}

struct BatchEvalBridge<'a> {
    provider: &'a dyn BatchProvider,
    parent_trace: Option<&'a CoreIrValue>,
}

impl JaxprEvalProvider for BatchEvalBridge<'_> {
    fn enable_checks(&self) -> bool {
        self.provider.enable_checks()
    }

    fn current_name_stack(&self) -> NameStack {
        self.provider.current_name_stack()
    }

    fn bind_primitive(
        &mut self,
        eqn: &JaxprEqn,
        args: &[CoreIrValue],
        bind_params: JaxprParams,
        _source_info: &SourceInfo,
    ) -> Result<EvalOutput, CoreIrError> {
        let prim = eqn.primitive();
        let out = bind_batch_primitive_with_parent(
            self.parent_trace,
            &prim,
            args,
            &bind_params,
            self.provider,
        )?;
        if prim.multiple_results() {
            Ok(EvalOutput::Multiple(unpack_multi_values(&out)?))
        } else {
            Ok(EvalOutput::Single(out))
        }
    }
}

/// Source `batch`: round-trip values through a `BatchTrace` using map specs.
///
/// `in_dims` entries are source `MapSpec` ints (`None` means unmapped);
/// `out_dim_dests` selects the output axis destination per flattened output.
/// Axis-environment name accounting remains a caller/provider concern, matching
/// the value-level seam used by [`batch_subtrace`].
#[allow(clippy::too_many_arguments)]
pub fn batch<F>(
    fun: F,
    parent_trace: Option<&CoreIrValue>,
    tag: TraceTag,
    axis_data: AxisData,
    in_dims: &[Option<isize>],
    in_vals: &[CoreIrValue],
    out_dim_dests: &[OutAxisDest],
    sum_match: bool,
    provider: &dyn BatchProvider,
) -> Result<(Vec<CoreIrValue>, Vec<OutAxisDest>), CoreIrError>
where
    F: FnOnce(&TraceRef<BatchTrace>, &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
{
    if in_dims.len() != in_vals.len() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "batch in_dims length does not match in_vals",
        )));
    }
    let trace = BatchTrace::new(parent_trace.cloned(), tag, axis_data.clone());
    let mut in_tracers = Vec::with_capacity(in_vals.len());
    for (value, dim) in in_vals.iter().zip(in_dims.iter()) {
        in_tracers.push(to_elt(&trace, value, *dim, provider)?);
    }
    let outs = fun(&trace, &in_tracers)?;
    if out_dim_dests.len() != outs.len() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "batch out_dim_dests length does not match outputs",
        )));
    }
    let mut out_vals = Vec::with_capacity(outs.len());
    let mut out_dims = Vec::with_capacity(outs.len());
    for (leaf_idx, (value, dest)) in outs.into_iter().zip(out_dim_dests.iter()).enumerate() {
        let (value, dim) = from_elt(
            &trace,
            axis_data.size,
            sum_match,
            leaf_idx,
            value,
            dest,
            provider,
        )?;
        out_vals.push(value);
        out_dims.push(dim);
    }
    Ok((out_vals, out_dims))
}

/// Evaluate `fun` inside a fresh `BatchTrace` and extract `(out_vals, out_dims)`.
pub fn batch_subtrace<F>(
    fun: F,
    parent_trace: Option<&CoreIrValue>,
    tag: TraceTag,
    axis_data: AxisData,
    in_dims: &[BatchDim],
    in_vals: &[CoreIrValue],
    provider: &dyn BatchProvider,
) -> Result<(Vec<CoreIrValue>, Vec<BatchDim>), CoreIrError>
where
    F: FnOnce(&TraceRef<BatchTrace>, &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
{
    let trace = BatchTrace::new(parent_trace.cloned(), tag, axis_data);
    let src = provider.current_source_info();
    let mut in_tracers = Vec::with_capacity(in_vals.len());
    for (x, dim) in in_vals.iter().zip(in_dims.iter()) {
        if dim.is_not_mapped() {
            in_tracers.push(Arc::clone(x));
        } else {
            in_tracers.push(Arc::new(BatchTracer::new(
                &trace,
                Arc::clone(x),
                dim.clone(),
                Some(src.clone()),
                provider,
            )?));
        }
    }
    let outs = fun(&trace, &in_tracers)?;
    let owner = trace.owner();
    let mut out_vals = Vec::with_capacity(outs.len());
    let mut out_dims = Vec::with_capacity(outs.len());
    for v in &outs {
        let (val, dim) = owner.to_batch_info(v);
        out_vals.push(val);
        out_dims.push(dim);
    }
    Ok((out_vals, out_dims))
}

/// Source `batch_subtrace_2`: like [`batch_subtrace`] but returns the output
/// batch dims instead of storing them in an auxiliary slot.
///
/// The port has no current-trace stack, so the parent trace is explicit.
pub fn batch_subtrace_2<F>(
    fun: F,
    parent_trace: Option<&CoreIrValue>,
    tag: TraceTag,
    axis_data: AxisData,
    in_dims: &[BatchDim],
    in_vals: &[CoreIrValue],
    provider: &dyn BatchProvider,
) -> Result<(Vec<CoreIrValue>, Vec<BatchDim>), CoreIrError>
where
    F: FnOnce(&TraceRef<BatchTrace>, &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
{
    let trace = BatchTrace::new(parent_trace.cloned(), tag, axis_data);
    let src = provider.current_source_info();
    let mut in_tracers = Vec::with_capacity(in_vals.len());
    for (x, dim) in in_vals.iter().zip(in_dims.iter()) {
        if dim.is_not_mapped() {
            in_tracers.push(Arc::clone(x));
        } else {
            in_tracers.push(Arc::new(BatchTracer::new(
                &trace,
                Arc::clone(x),
                dim.clone(),
                Some(src.clone()),
                provider,
            )?));
        }
    }
    let outs = fun(&trace, &in_tracers)?;
    let owner = trace.owner();
    let mut out_vals = Vec::with_capacity(outs.len());
    let mut out_dims = Vec::with_capacity(outs.len());
    for value in &outs {
        let (val, dim) = owner.to_batch_info(value);
        out_vals.push(val);
        out_dims.push(dim);
    }
    Ok((out_vals, out_dims))
}

/// Batch a closed `Jaxpr` returning `(batched_jaxpr, out_batched)` with explicit axis destinations.
pub fn batch_jaxpr_axes(
    closed_jaxpr: &Jaxpr,
    axis_data: &AxisData,
    in_axes: &[BatchDim],
    out_axes_dest: &[OutAxisDest],
    provider: &dyn BatchProvider,
) -> Result<(Jaxpr, Vec<bool>), JaxprError> {
    ensure_batching_builtin_rules();
    let orig_in_avals = closed_jaxpr.in_avals();
    let mut avals_in = Vec::with_capacity(orig_in_avals.len());
    for (aval, b) in orig_in_avals.into_iter().zip(in_axes.iter()) {
        match b.as_axis() {
            None => avals_in.push(aval),
            Some(ax) => avals_in.push(
                provider
                    .unmapped_aval(
                        axis_data.size,
                        ax,
                        &aval,
                        axis_data.explicit_mesh_axis.as_deref(),
                    )
                    .map_err(JaxprError::Core)?,
            ),
        }
    }

    let bridge = BatchPartialEvalBridge(provider);
    let dbg = (*closed_jaxpr.debug_info()).clone();
    let dyn_trace = DynamicJaxprTrace::new(Some(dbg.clone()), None, false, false);
    let dyn_trace_val: CoreIrValue = Arc::new(dyn_trace.clone());
    let src = provider.current_source_info();

    let dyn_in_vals: Vec<CoreIrValue> = avals_in
        .iter()
        .map(|a| {
            Arc::new(partial_eval::dynamic_new_arg(
                &dyn_trace,
                a.clone(),
                src.clone(),
            )) as CoreIrValue
        })
        .collect();

    let consts = closed_jaxpr
        .consts()
        .read()
        .expect("Jaxpr consts lock poisoned")
        .clone();

    let (out_vals, out_axes) = batch_subtrace(
        |batch_trace, batch_in_tracers| {
            let batch_tv: CoreIrValue = Arc::new(batch_trace.clone());
            let mut eval_bridge = BatchEvalBridge {
                provider,
                parent_trace: Some(&batch_tv),
            };
            core::eval_jaxpr(
                closed_jaxpr,
                &consts,
                batch_in_tracers,
                true,
                &mut eval_bridge,
            )
            .map_err(|e| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::RuntimeError,
                    e.to_string(),
                ))
            })
        },
        Some(&dyn_trace_val),
        TraceTag::new(),
        axis_data.clone(),
        in_axes,
        &dyn_in_vals,
        provider,
    )
    .map_err(JaxprError::Core)?;

    let expanded_dests: Vec<OutAxisDest> = if out_axes_dest.len() == 1 && out_axes.len() != 1 {
        vec![out_axes_dest[0].clone(); out_axes.len()]
    } else {
        out_axes_dest.to_vec()
    };

    let mut matched_dests = Vec::with_capacity(out_axes.len());
    let mut matched_vals = Vec::with_capacity(out_axes.len());
    let mut out_batched = Vec::with_capacity(out_axes.len());
    for ((src_dim, dst_raw), out_val) in out_axes.iter().zip(expanded_dests).zip(out_vals) {
        let eff_dst = match dst_raw {
            OutAxisDest::ZeroIfMapped => {
                if src_dim.is_not_mapped() {
                    OutAxisDest::NotMapped
                } else {
                    OutAxisDest::Axis(0)
                }
            }
            other => other,
        };
        let is_batched = !matches!(eff_dst, OutAxisDest::NotMapped | OutAxisDest::Sum);
        let matched = matchaxis(
            Some(&dyn_trace_val),
            axis_data,
            src_dim,
            &eff_dst,
            out_val,
            false,
            provider,
        )
        .map_err(JaxprError::Core)?;
        matched_dests.push(eff_dst);
        matched_vals.push(matched);
        out_batched.push(is_batched);
    }

    let mut out_tracers = Vec::with_capacity(matched_vals.len());
    for val in matched_vals {
        out_tracers.push(
            partial_eval::dynamic_to_jaxpr_tracer(
                &dyn_trace,
                DynamicJaxprValue::Known(val),
                src.clone(),
                &bridge,
            )
            .map_err(JaxprError::Core)?,
        );
    }
    let (jaxpr_out, out_consts) = dyn_trace.owner().to_jaxpr(&out_tracers, dbg, &bridge)?;
    dyn_trace.owner().invalidate();
    let _ = matched_dests;
    Ok((jaxpr_out.with_consts(out_consts)?, out_batched))
}

/// Batch a closed `Jaxpr` mapping batched inputs to axis 0 and `instantiate` outputs to axis 0 or `ZeroIfMapped`.
pub fn batch_jaxpr(
    closed_jaxpr: &Jaxpr,
    axis_data: &AxisData,
    in_batched: &[bool],
    instantiate: &[bool],
    provider: &dyn BatchProvider,
) -> Result<(Jaxpr, Vec<bool>), JaxprError> {
    let in_axes: Vec<BatchDim> = in_batched
        .iter()
        .map(|&b| {
            if b {
                BatchDim::Axis(0)
            } else {
                BatchDim::NotMapped
            }
        })
        .collect();
    let out_dests: Vec<OutAxisDest> =
        if instantiate.len() == 1 && closed_jaxpr.out_avals().len() != 1 {
            let d = if instantiate[0] {
                OutAxisDest::Axis(0)
            } else {
                OutAxisDest::ZeroIfMapped
            };
            vec![d; closed_jaxpr.out_avals().len()]
        } else {
            instantiate
                .iter()
                .map(|&inst| {
                    if inst {
                        OutAxisDest::Axis(0)
                    } else {
                        OutAxisDest::ZeroIfMapped
                    }
                })
                .collect()
        };
    batch_jaxpr_axes(closed_jaxpr, axis_data, &in_axes, &out_dests, provider)
}

/// Batch a closed `Jaxpr` preserving whatever output batch axes emerge (`OutAxisDest::Infer`).
pub fn batch_jaxpr2(
    closed_jaxpr: &Jaxpr,
    axis_data: &AxisData,
    in_axes: &[BatchDim],
    provider: &dyn BatchProvider,
) -> Result<(Jaxpr, Vec<BatchDim>), JaxprError> {
    ensure_batching_builtin_rules();
    let orig_in_avals = closed_jaxpr.in_avals();
    let mut avals_in = Vec::with_capacity(orig_in_avals.len());
    for (aval, b) in orig_in_avals.into_iter().zip(in_axes.iter()) {
        match b.as_axis() {
            None => avals_in.push(aval),
            Some(ax) => avals_in.push(
                provider
                    .unmapped_aval(
                        axis_data.size,
                        ax,
                        &aval,
                        axis_data.explicit_mesh_axis.as_deref(),
                    )
                    .map_err(JaxprError::Core)?,
            ),
        }
    }

    let bridge = BatchPartialEvalBridge(provider);
    let dbg = (*closed_jaxpr.debug_info()).clone();
    let dyn_trace = DynamicJaxprTrace::new(Some(dbg.clone()), None, false, false);
    let dyn_trace_val: CoreIrValue = Arc::new(dyn_trace.clone());
    let src = provider.current_source_info();
    let dyn_in_vals: Vec<CoreIrValue> = avals_in
        .iter()
        .map(|a| {
            Arc::new(partial_eval::dynamic_new_arg(
                &dyn_trace,
                a.clone(),
                src.clone(),
            )) as CoreIrValue
        })
        .collect();
    let consts = closed_jaxpr
        .consts()
        .read()
        .expect("Jaxpr consts lock poisoned")
        .clone();

    let (out_vals, out_dims) = batch_subtrace(
        |batch_trace, batch_in_tracers| {
            let batch_tv: CoreIrValue = Arc::new(batch_trace.clone());
            let mut eval_bridge = BatchEvalBridge {
                provider,
                parent_trace: Some(&batch_tv),
            };
            core::eval_jaxpr(
                closed_jaxpr,
                &consts,
                batch_in_tracers,
                true,
                &mut eval_bridge,
            )
            .map_err(|e| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::RuntimeError,
                    e.to_string(),
                ))
            })
        },
        Some(&dyn_trace_val),
        TraceTag::new(),
        axis_data.clone(),
        in_axes,
        &dyn_in_vals,
        provider,
    )
    .map_err(JaxprError::Core)?;

    let mut out_tracers = Vec::with_capacity(out_vals.len());
    for val in out_vals {
        out_tracers.push(
            partial_eval::dynamic_to_jaxpr_tracer(
                &dyn_trace,
                DynamicJaxprValue::Known(val),
                src.clone(),
                &bridge,
            )
            .map_err(JaxprError::Core)?,
        );
    }
    let (jaxpr_out, out_consts) = dyn_trace.owner().to_jaxpr(&out_tracers, dbg, &bridge)?;
    dyn_trace.owner().invalidate();
    Ok((jaxpr_out.with_consts(out_consts)?, out_dims))
}

/// Source docs link appended to `shared_cotangent_error`.
pub const SHARED_OUTPUTS_DOCS: &str =
    "https://docs.jax.dev/en/latest/301/custom-derivatives.html#jax-301-vmap-shared-outputs";

/// Source docs link appended to `ref_accum_error`.
pub const REF_ACCUMS_DOCS: &str =
    "https://docs.jax.dev/en/latest/301/custom-derivatives.html#jax-301-vmap-ref-accums";

pub fn shared_cotangent_error(name: &str) -> SourceError {
    SourceError::new(
        SourceErrorClass::ValueError,
        format!(
            "under vmap, the custom_vjp function {name} has a primal output that is \
             shared across the batch (unbatched) with a nonzero right cotangent, and \
             its bwd rule produced a batched left cotangent for an unbatched primal \
             input. Summing that left cotangent over the batch would count the \
             shared primal output's right cotangent once per example. To resolve \
             this, pass generic_batching=True to defvjp, which gives that whole \
             right cotangent to the first example before summing (right for a \
             correct bwd rule, but bwd's work on it then happens once per example), \
             or define the operation as a jax.experimental.hijax.HiPrim with an \
             explicit `batch` rule. See {SHARED_OUTPUTS_DOCS}"
        ),
    )
}

pub fn ref_accum_error(name: &str) -> SourceError {
    SourceError::new(
        SourceErrorClass::ValueError,
        format!(
            "under vmap, the custom_vjp function {name} has a bwd rule that takes \
             gradient accumulators, and the caller passed a gradient ref for one of \
             its inputs (with a VJP's with_refs method), but vmap can't hand the \
             rule that ref, only accumulators for values, so the gradient can't be \
             accumulated in place. To accumulate it in place under vmap, define the \
             operation as a jax.experimental.hijax.HiPrim with an explicit `batch` \
             rule: the batched primitive's `vjp_bwd` gets the caller's refs. \
             Otherwise, apply vmap after differentiation, or, for a rule that also \
             takes a ValAccum, pass jax.ad.GradValue() in place of the ref to get \
             the gradient as a value. See {REF_ACCUMS_DOCS}"
        ),
    )
}
