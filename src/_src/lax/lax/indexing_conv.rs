use super::*;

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
    operand: &crate::_src::core::CoreIrValue,
    start_indices: &crate::_src::core::CoreIrValue,
    dimension_numbers: GatherDimensionNumbers,
    slice_sizes: &[usize],
    mode: GatherScatterMode,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    let offsets = dimension_numbers.offset_dims.clone();
    let collapsed = dimension_numbers.collapsed_slice_dims.clone();
    let start_map = dimension_numbers.start_index_map.clone();
    let operand_batching = dimension_numbers.operand_batching_dims.clone();
    let start_batching = dimension_numbers.start_indices_batching_dims.clone();
    let params = host_params(vec![
        (
            "dimension_numbers",
            Arc::new(crate::_src::tree_util::RustTreeTuple(vec![
                usizes(&offsets),
                usizes(&collapsed),
                usizes(&start_map),
                usizes(&operand_batching),
                usizes(&start_batching),
            ])) as crate::_src::core::CoreIrValue,
        ),
        ("slice_sizes", usizes(slice_sizes)),
        (
            "mode",
            Arc::new(mode.as_str().to_owned()) as crate::_src::core::CoreIrValue,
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
    params: &crate::_src::core::JaxprParams,
) -> Result<GatherDimensionNumbers, SourceError> {
    use crate::_src::core::SourceErrorClass;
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
    params: &crate::_src::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    use crate::_src::core::SourceErrorClass;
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
    let batch = &numbers.operand_batching_dims;
    for (name, dims) in [
        ("collapsed_slice_dims", &numbers.collapsed_slice_dims),
        ("start_index_map", &numbers.start_index_map),
    ] {
        if dims.iter().any(|d| batch.contains(d)) {
            use crate::_src::numpy::linalg::py_shape;
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                format!("{name} and operand_batching_dims in gather op must be disjoint; got: {} and {}.",
                        py_shape(dims), py_shape(batch)),
            ));
        }
    }
    if slice_sizes.len() != operand_rank {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!("Gather op must have one slice size for every input dimension; got: len(slice_sizes)={}, input_shape.rank={operand_rank}", slice_sizes.len()),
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
    operand: &crate::_src::core::CoreIrValue,
    scatter_indices: &crate::_src::core::CoreIrValue,
    updates: &crate::_src::core::CoreIrValue,
    dimension_numbers: &ScatterDimensionNumbers,
    combine: ScatterCombine,
    mode: GatherScatterMode,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    let params = host_params(vec![
        (
            "dimension_numbers",
            Arc::new(crate::_src::tree_util::RustTreeTuple(vec![
                usizes(&dimension_numbers.update_window_dims),
                usizes(&dimension_numbers.inserted_window_dims),
                usizes(&dimension_numbers.scatter_dims_to_operand_dims),
                usizes(&dimension_numbers.operand_batching_dims),
                usizes(&dimension_numbers.scatter_indices_batching_dims),
            ])) as crate::_src::core::CoreIrValue,
        ),
        (
            "update_kind",
            Arc::new(combine.as_str().to_owned()) as crate::_src::core::CoreIrValue,
        ),
        (
            "mode",
            Arc::new(mode.as_str().to_owned()) as crate::_src::core::CoreIrValue,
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
    operand: &crate::_src::core::CoreIrValue,
    scatter_indices: &crate::_src::core::CoreIrValue,
    updates: &crate::_src::core::CoreIrValue,
    dimension_numbers: &ScatterDimensionNumbers,
    mode: GatherScatterMode,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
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
    operand: &crate::_src::core::CoreIrValue,
    scatter_indices: &crate::_src::core::CoreIrValue,
    updates: &crate::_src::core::CoreIrValue,
    dimension_numbers: &ScatterDimensionNumbers,
    mode: GatherScatterMode,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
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
    operand: &crate::_src::core::CoreIrValue,
    scatter_indices: &crate::_src::core::CoreIrValue,
    updates: &crate::_src::core::CoreIrValue,
    dimension_numbers: &ScatterDimensionNumbers,
    mode: GatherScatterMode,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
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
    params: &crate::_src::core::JaxprParams,
) -> Result<ScatterDimensionNumbers, SourceError> {
    use crate::_src::core::SourceErrorClass;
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
    params: &crate::_src::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    use crate::_src::core::SourceErrorClass;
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
    params: &crate::_src::core::JaxprParams,
    key: &str,
) -> Result<crate::_src::core::Jaxpr, SourceError> {
    read_param(params, key)
        .and_then(|value| {
            let any = &*value as &dyn Any;
            any.downcast_ref::<crate::_src::core::Jaxpr>()
                .cloned()
                .or_else(|| {
                    any.downcast_ref::<Arc<crate::_src::core::Jaxpr>>()
                        .map(|jaxpr| (**jaxpr).clone())
                })
        })
        .ok_or_else(|| {
            SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
                format!("{key} parameter must be a jaxpr"),
            )
        })
}

pub(crate) fn read_branches(
    params: &crate::_src::core::JaxprParams,
) -> Result<Vec<crate::_src::core::Jaxpr>, SourceError> {
    let bad = || {
        SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            "branches parameter must be a sequence of jaxprs",
        )
    };
    let value = read_param(params, "branches").ok_or_else(bad)?;
    let items = tuple_items(&value).ok_or_else(bad)?;
    items
        .iter()
        .map(|item| {
            let any = &**item as &dyn Any;
            any.downcast_ref::<crate::_src::core::Jaxpr>()
                .cloned()
                .or_else(|| {
                    any.downcast_ref::<Arc<crate::_src::core::Jaxpr>>()
                        .map(|jaxpr| (**jaxpr).clone())
                })
                .ok_or_else(bad)
        })
        .collect()
}

/// Source `cond_p` (single-output index branches).
pub fn cond(
    index: usize,
    operands: &[crate::_src::core::CoreIrValue],
    branches: &[crate::_src::core::Jaxpr],
) -> Result<Vec<crate::_src::core::CoreIrValue>, crate::_src::core::CoreIrError> {
    if branches.is_empty() {
        return Err(crate::_src::core::CoreIrError::Source(SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            "cond requires at least one branch",
        )));
    }
    let index_value = crate::_src::numpy::lax_numpy::scalar_i32_val(index as i32)?;
    cond_on(&index_value, operands, branches)
}

/// `cond_p` bound to a runtime branch index (Python converts the predicate to int32 before
/// binding, so `asarray(pred).astype(int32)` is the general entry point).
pub fn cond_on(
    index: &crate::_src::core::CoreIrValue,
    operands: &[crate::_src::core::CoreIrValue],
    branches: &[crate::_src::core::Jaxpr],
) -> Result<Vec<crate::_src::core::CoreIrValue>, crate::_src::core::CoreIrError> {
    use crate::_src::core::CoreIrError;
    if branches.is_empty() {
        return Err(CoreIrError::Source(SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            "cond requires at least one branch",
        )));
    }
    let index_value = crate::_src::numpy::lax_numpy::astype(
        index,
        crate::_src::dtypes::DType::Int32,
    )?;
    let items: Vec<crate::_src::tree_util::RustTreeValue> = branches
        .iter()
        .map(|jaxpr| Arc::new(jaxpr.clone()) as crate::_src::tree_util::RustTreeValue)
        .collect();
    let params = host_params(vec![(
        "branches",
        Arc::new(crate::_src::tree_util::RustTreeList(items)) as crate::_src::core::CoreIrValue,
    )]);
    let mut args = Vec::with_capacity(operands.len() + 1);
    args.push(index_value);
    args.extend(operands.iter().cloned());
    crate::_src::numpy::lax_numpy::apply_multi(cond_p(), &args, params).map_err(|error| match error {
        CoreIrError::Source(_) => error,
        other => CoreIrError::Source(SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            other.to_string(),
        )),
    })
}

pub fn while_loop(
    cond_jaxpr: &crate::_src::core::Jaxpr,
    body_jaxpr: &crate::_src::core::Jaxpr,
    cond_nconsts: usize,
    body_nconsts: usize,
    operands: &[crate::_src::core::CoreIrValue],
) -> Result<Vec<crate::_src::core::CoreIrValue>, crate::_src::core::CoreIrError> {
    let params = host_params(vec![
        (
            "cond_jaxpr",
            Arc::new(cond_jaxpr.clone()) as crate::_src::core::CoreIrValue,
        ),
        (
            "body_jaxpr",
            Arc::new(body_jaxpr.clone()) as crate::_src::core::CoreIrValue,
        ),
        (
            "cond_nconsts",
            Arc::new(num_bigint::BigInt::from(cond_nconsts)) as crate::_src::core::CoreIrValue,
        ),
        (
            "body_nconsts",
            Arc::new(num_bigint::BigInt::from(body_nconsts)) as crate::_src::core::CoreIrValue,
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
                    crate::_src::core::SourceErrorClass::TypeError,
                    "cond requires a branch index",
                )
            })?;
            let branches = read_branches(params)?;
            let branch = branches.first().ok_or_else(|| {
                SourceError::new(
                    crate::_src::core::SourceErrorClass::ValueError,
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
        &crate::_src::core::JaxprParams,
    ) -> Result<Vec<crate::_src::core::AbstractValueRef>, SourceError>
    + Send
    + Sync
    + 'static,
) {
    primitive.def_abstract_eval(std::sync::Arc::new(
        move |args: &[CoreIrValue], params: &crate::_src::core::JaxprParams| {
            let outs = rule(args, params).map_err(crate::_src::core::CoreIrError::Source)?;
            // Multi-result primitives hand their avals back as a `JaxprTuple` of avals, which is
            // what `unpack_multi_avals` accepts inside a trace.
            let items: Vec<CoreIrValue> = outs
                .into_iter()
                .map(|aval| std::sync::Arc::new(aval) as CoreIrValue)
                .collect();
            Ok(std::sync::Arc::new(crate::_src::core::JaxprTuple::new(items)) as CoreIrValue)
        },
    ));
}

/// `lax.reduce_window`.
#[allow(clippy::too_many_arguments)]
pub fn reduce_window(
    operands: &[crate::_src::core::CoreIrValue],
    init_values: &[crate::_src::core::CoreIrValue],
    jaxpr: &crate::_src::core::Jaxpr,
    window_dimensions: &[usize],
    window_strides: &[usize],
    padding: &[(isize, isize)],
    base_dilation: &[usize],
    window_dilation: &[usize],
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    let padding_value: CoreIrValue = Arc::new(crate::_src::tree_util::RustTreeTuple(
        padding
            .iter()
            .map(|&(low, high)| {
                Arc::new(crate::_src::tree_util::RustTreeTuple(vec![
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
            Arc::new(jaxpr.clone()) as crate::_src::core::CoreIrValue,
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
            use crate::_src::lax::windowed_reductions as wr;
            let jaxpr = read_jaxpr_param(params, "jaxpr")?;
            let out_avals: Vec<_> = jaxpr
                .outvars()
                .read()
                .expect("jaxpr outvars lock poisoned")
                .iter()
                .map(|atom| atom.aval())
                .collect();
            let n = out_avals.len();
            if args.len() != 2 * n {
                return Err(SourceError::new(
                    crate::_src::core::SourceErrorClass::TypeError,
                    "reduce_window expects equal operand and init counts",
                ));
            }
            let window_dimensions = wr::read_vec(params, "window_dimensions")?;
            let window_strides = wr::read_vec(params, "window_strides")?;
            let padding = wr::read_padding(params)?;
            let mut result = Vec::with_capacity(n);
            let to_source = |error: CoreIrError| match error {
                CoreIrError::Source(error) => error,
                other => SourceError::new(
                    crate::_src::core::SourceErrorClass::TypeError,
                    other.to_string(),
                ),
            };
            for (op_aval, out_aval) in args[..n].iter().zip(out_avals.iter()) {
                let shape = wr::comparison_shape(&value_as_aval(op_aval).map_err(to_source)?)?;
                let base_dilation = wr::read_dilation(params, "base_dilation", shape.len())?;
                let window_dilation = wr::read_dilation(params, "window_dilation", shape.len())?;
                let out_shape = wr::common_reduce_window_shape_rule(
                    &shape,
                    &window_dimensions,
                    &window_strides,
                    &padding,
                    &base_dilation,
                    &window_dilation,
                )
                .map_err(to_source)?;
                let dtype = wr::input_dtype(out_aval)?;
                result.push(wr::shaped_like(out_shape, dtype));
            }
            Ok(result)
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
    lhs: &crate::_src::core::CoreIrValue,
    rhs: &crate::_src::core::CoreIrValue,
    lhs_spec: &str,
    rhs_spec: &str,
    out_spec: &str,
    window_strides: &[usize],
    padding: &[(isize, isize)],
    lhs_dilation: &[usize],
    rhs_dilation: &[usize],
    feature_group_count: usize,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    let spec_value = |spec: &str| -> crate::_src::core::CoreIrValue {
        Arc::new(spec.to_owned()) as crate::_src::core::CoreIrValue
    };
    let padding_value: crate::_src::core::CoreIrValue =
        Arc::new(crate::_src::tree_util::RustTreeTuple(
            padding
                .iter()
                .map(|&(low, high)| {
                    Arc::new(crate::_src::tree_util::RustTreeTuple(vec![
                        Arc::new(num_bigint::BigInt::from(low)) as crate::_src::core::CoreIrValue,
                        Arc::new(num_bigint::BigInt::from(high)) as crate::_src::core::CoreIrValue,
                        Arc::new(num_bigint::BigInt::from(0)) as crate::_src::core::CoreIrValue,
                    ])) as crate::_src::core::CoreIrValue
                })
                .collect(),
        )) as crate::_src::core::CoreIrValue;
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
                as crate::_src::core::CoreIrValue,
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
    params: &crate::_src::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    use crate::_src::core::SourceErrorClass;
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
    let groups = param_int(params, "feature_group_count")?.unwrap_or_else(|| BigInt::from(1));
    let invalid = |msg: String| SourceError::new(SourceErrorClass::ValueError, msg);
    if groups <= BigInt::from(0) {
        return Err(invalid(format!("conv_general_dilated feature_group_count must be a positive integer, got {groups}.")));
    }
    if let Some(channels) = lhs_spec.find('C').and_then(|i| lhs.shape.get(i)) {
        if channels % &groups != BigInt::from(0) {
            return Err(invalid(format!("conv_general_dilated feature_group_count must divide lhs feature dimension size, but {groups} does not divide {channels}.")));
        }
        if let Some(inputs) = rhs_spec.find('I').and_then(|i| rhs.shape.get(i)) {
            if channels / &groups != *inputs {
                return Err(invalid(format!("conv_general_dilated lhs feature dimension size divided by feature_group_count must equal the rhs input feature dimension size, but {channels} // {groups} != {inputs}.")));
            }
        }
    }
    if let Some(outputs) = rhs_spec.find('O').and_then(|i| rhs.shape.get(i)) {
        if outputs % &groups != BigInt::from(0) {
            return Err(invalid(format!("conv_general_dilated rhs output feature dimension size must be a multiple of feature_group_count, but {outputs} is not a multiple of {groups}.")));
        }
    }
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
    use crate::_src::core::SourceErrorClass;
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
                crate::_src::core::SourceErrorClass::ValueError,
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
                crate::_src::core::SourceErrorClass::ValueError,
                "Tolerances must be non-negative.",
            ));
        }
        if atol == 0.0 && rtol == 0.0 && ulps == 0 {
            return Err(SourceError::new(
                crate::_src::core::SourceErrorClass::ValueError,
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
                crate::_src::core::SourceErrorClass::ValueError,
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
                    crate::_src::core::SourceErrorClass::ValueError,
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
                crate::_src::core::SourceErrorClass::ValueError,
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
                crate::_src::core::SourceErrorClass::TypeError,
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
                crate::_src::core::SourceErrorClass::TypeError,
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
                crate::_src::core::SourceErrorClass::ValueError,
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
                crate::_src::core::SourceErrorClass::RuntimeError,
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
            crate::_src::core::SourceErrorClass::TypeError,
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
        .map(|(dim, factor)| crate::_src::core::dilate_dim(dim, factor))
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
                let pad_size = crate::_src::core::max_dim(&raw, &BigInt::from(0));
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
