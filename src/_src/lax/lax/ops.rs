use super::*;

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
                        crate::_src::core::SourceErrorClass::TypeError,
                        "empty requires a shape",
                    )
                })?;
            let dtype = param_dtype(params, "dtype")?.ok_or_else(|| {
                SourceError::new(
                    crate::_src::core::SourceErrorClass::TypeError,
                    "empty requires a dtype",
                )
            })?;
            let major_to_minor: Vec<usize> = (0..shape.len()).collect();
            let layout = crate::_src::layout::Layout::new(major_to_minor, None, 0);
            Ok(AbstractValueRef::new(
                crate::_src::core::ShapedArray::new_with(
                    shape,
                    dtype,
                    false,
                    None,
                    None,
                    crate::_src::core::MemorySpace::Device,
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
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        empty_p(),
        &[],
        host_params(vec![
            ("shape", usizes(shape)),
            (
                "dtype",
                Arc::new(dtype) as crate::_src::core::CoreIrValue,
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
            crate::_src::core::SourceErrorClass::TypeError,
            "clamp requires min, operand and max",
        ));
    }
    let minimum = operand_comparison(avals[0])?;
    let operand = operand_comparison(avals[1])?;
    let maximum = operand_comparison(avals[2])?;
    if minimum.dtype != operand.dtype || maximum.dtype != operand.dtype {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
            crate::_src::core::SourceErrorClass::TypeError,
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
            crate::_src::core::SourceErrorClass::TypeError,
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
                            crate::_src::core::SourceErrorClass::TypeError,
                            "clamp requires shaped avals",
                        )
                    })?;
                    Ok(operand.shape)
                })
            },
            |avals| {
                let operand = avals[1].comparison().ok_or_else(|| {
                    SourceError::new(
                        crate::_src::core::SourceErrorClass::TypeError,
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

/// Source `_split_shape_rule`, `_split_dtype_rule` and
/// `_split_weak_type_rule` (`lax.py:9120-9139`): one output aval per entry of
/// `sizes`, preserving arity for zero or one sizes as well.
pub fn split_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &crate::_src::core::JaxprParams,
) -> Result<Vec<AbstractValueRef>, SourceError> {
    let operand = operand_comparison(avals[0])?;
    let sizes = param_ints(params, "sizes")?.ok_or_else(|| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
            crate::_src::core::SourceErrorClass::ValueError,
            format!("Sizes passed to split must be nonnegative, got {rendered}"),
        ));
    }
    let axis = usize::try_from(axis.clone()).unwrap_or(usize::MAX);
    if axis >= operand.shape.len() {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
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
            crate::_src::core::SourceErrorClass::ValueError,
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

/// Source `split_p` (`lax.py:9193-9201`): a `multiple_results` primitive whose
/// abstract evaluation is the source's `standard_multi_result_abstract_eval`
/// over the shape/dtype/weak rules. The out-aval sequence must therefore be a
/// [`crate::_src::core::JaxprTuple`] holding `sizes.len()` avals (the container
/// decoded by `unpack_check_avals` / `unpack_multi_avals` on the bind path),
/// which keeps the result arity at zero, one or many outputs.
pub fn split_p() -> &'static PrimitiveRef {
    static SPLIT_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("split");
        primitive.set_multiple_results(true);
        primitive.def_abstract_eval(std::sync::Arc::new(
            |args: &[CoreIrValue], params: &crate::_src::core::JaxprParams| {
                let mut avals = Vec::with_capacity(args.len());
                for arg in args {
                    avals.push(value_as_aval(arg)?);
                }
                let refs: Vec<&AbstractValueRef> = avals.iter().collect();
                let outs = split_abstract_eval(&refs, params).map_err(CoreIrError::Source)?;
                let items: Vec<CoreIrValue> = outs
                    .into_iter()
                    .map(|aval| std::sync::Arc::new(aval) as CoreIrValue)
                    .collect();
                Ok(std::sync::Arc::new(crate::_src::core::JaxprTuple::new(items)) as CoreIrValue)
            },
        ));
        PrimitiveRef::new(primitive)
    });
    &SPLIT_P
}

/// Source `_iota_abstract_eval`.
pub fn iota_abstract_eval(
    params: &crate::_src::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let shape = param_ints(params, "shape")?.ok_or_else(|| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            "iota requires a shape parameter",
        )
    })?;
    let dtype = param_dtype(params, "dtype")?.ok_or_else(|| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
            crate::_src::core::SourceErrorClass::TypeError,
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
            crate::_src::core::SourceErrorClass::ValueError,
            format!(
                "iota dimension must be between 0 and len(shape), got dimension={dimension} for \
                 shape={}",
                python_tuple(&shape)
            ),
        ));
    }
    Ok(AbstractValueRef::new(crate::_src::core::ShapedArray::new(
        shape, dtype, false,
    )))
}

/// Source `iota_p`.
pub fn iota_p() -> &'static PrimitiveRef {
    static IOTA_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("iota");
        primitive.def_abstract_eval(std::sync::Arc::new(
            |_args: &[CoreIrValue], params: &crate::_src::core::JaxprParams| {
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
    entries: Vec<(&str, crate::_src::core::CoreIrValue)>,
) -> crate::_src::core::JaxprParams {
    Arc::new(RwLock::new(
        entries
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect(),
    ))
}

pub(crate) fn usizes(values: &[usize]) -> crate::_src::core::CoreIrValue {
    Arc::new(crate::_src::tree_util::RustTreeTuple(
        values
            .iter()
            .map(|value| {
                Arc::new(num_bigint::BigInt::from(*value)) as crate::_src::core::CoreIrValue
            })
            .collect(),
    )) as crate::_src::core::CoreIrValue
}

fn signed(values: &[isize]) -> crate::_src::core::CoreIrValue {
    Arc::new(crate::_src::tree_util::RustTreeTuple(
        values
            .iter()
            .map(|value| {
                Arc::new(num_bigint::BigInt::from(*value)) as crate::_src::core::CoreIrValue
            })
            .collect(),
    )) as crate::_src::core::CoreIrValue
}


macro_rules! lax_unary {
    ($($name:ident => $prim:ident),* $(,)?) => {
        $(
            pub fn $name(operand: &crate::_src::core::CoreIrValue) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
                crate::_src::numpy::lax_numpy::apply($prim(), std::slice::from_ref(operand), crate::_src::core::JaxprParams::default())
            }
        )*
    };
}

macro_rules! lax_binary {
    ($($name:ident => $prim:ident),* $(,)?) => {
        $(
            pub fn $name(lhs: &crate::_src::core::CoreIrValue, rhs: &crate::_src::core::CoreIrValue) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
                crate::_src::numpy::lax_numpy::apply($prim(), &[lhs.clone(), rhs.clone()], crate::_src::core::JaxprParams::default())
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

/// `lax.round(x, rounding_method)` (`AwayFromZero` or `ToNearestEven`).
pub fn round_with_method(
    x: &crate::_src::core::CoreIrValue,
    method: RoundingMethod,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    let params = host_params(vec![(
        "rounding_method",
        Arc::new(BigInt::from(method as i64)) as crate::_src::core::CoreIrValue,
    )]);
    crate::_src::numpy::lax_numpy::apply(round_p(), std::slice::from_ref(x), params)
}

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
    shift_left => shift_left_p,
    shift_right_arithmetic => shift_right_arithmetic_p,
    shift_right_logical => shift_right_logical_p,
    atan2 => atan2_p,
    nextafter => nextafter_p,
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
                    crate::_src::core::SourceErrorClass::TypeError,
                    "Attempting to pass an unexpected type to primitive complex",
                )
            })?;
        if !matches!(dtype, DType::Float32 | DType::Float64) {
            return Err(SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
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
    x: &crate::_src::core::CoreIrValue,
    y: &crate::_src::core::CoreIrValue,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        complex_p(),
        &[x.clone(), y.clone()],
        crate::_src::core::JaxprParams::default(),
    )
}

/// `lax.convert_element_type`.
pub fn convert_element_type(
    operand: &crate::_src::core::CoreIrValue,
    new_dtype: DType,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        convert_element_type_p(),
        std::slice::from_ref(operand),
        host_params(vec![(
            "new_dtype",
            Arc::new(new_dtype) as crate::_src::core::CoreIrValue,
        )]),
    )
}

/// `lax.reshape`.
pub fn reshape(
    operand: &crate::_src::core::CoreIrValue,
    new_sizes: &[isize],
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        reshape_p(),
        std::slice::from_ref(operand),
        host_params(vec![("new_sizes", signed(new_sizes))]),
    )
}

/// `lax.transpose`.
pub fn transpose(
    operand: &crate::_src::core::CoreIrValue,
    permutation: &[usize],
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        transpose_p(),
        std::slice::from_ref(operand),
        host_params(vec![("permutation", usizes(permutation))]),
    )
}

/// `lax.broadcast_in_dim`.
pub fn broadcast_in_dim(
    operand: &crate::_src::core::CoreIrValue,
    shape: &[usize],
    broadcast_dimensions: &[usize],
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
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
    operands: &[crate::_src::core::CoreIrValue],
    dimension: usize,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        concatenate_p(),
        operands,
        host_params(vec![(
            "dimension",
            Arc::new(num_bigint::BigInt::from(dimension)) as crate::_src::core::CoreIrValue,
        )]),
    )
}

/// `lax.squeeze`.
pub fn squeeze(
    operand: &crate::_src::core::CoreIrValue,
    dimensions: &[usize],
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        squeeze_p(),
        std::slice::from_ref(operand),
        host_params(vec![("dimensions", usizes(dimensions))]),
    )
}

/// `lax.clamp` (source argument order is `min, x, max`).
pub fn clamp(
    min: &crate::_src::core::CoreIrValue,
    operand: &crate::_src::core::CoreIrValue,
    max: &crate::_src::core::CoreIrValue,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    // Source `lax.clamp` binds `clamp_p` directly; the primitive's dtype rule
    // requires all three arguments to have the same dtype.
    crate::_src::numpy::lax_numpy::apply(
        clamp_p(),
        &[min.clone(), operand.clone(), max.clone()],
        crate::_src::core::JaxprParams::default(),
    )
}

/// `lax.select` (two-case form).
pub fn select(
    pred: &crate::_src::core::CoreIrValue,
    on_true: &crate::_src::core::CoreIrValue,
    on_false: &crate::_src::core::CoreIrValue,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        select_p(),
        &[pred.clone(), on_false.clone(), on_true.clone()],
        crate::_src::core::JaxprParams::default(),
    )
}

/// `lax.slice`.
pub fn slice(
    operand: &crate::_src::core::CoreIrValue,
    start_indices: &[usize],
    limit_indices: &[usize],
    strides: Option<&[usize]>,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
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
    operand: &crate::_src::core::CoreIrValue,
    dimensions: &[usize],
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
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

pub(super) fn tuple_items(
    value: &crate::_src::core::CoreIrValue,
) -> Option<Vec<crate::_src::core::CoreIrValue>> {
    let any = &**value as &dyn Any;
    any.downcast_ref::<crate::_src::tree_util::RustTreeTuple>()
        .map(|tuple| tuple.0.clone())
        .or_else(|| {
            any.downcast_ref::<crate::_src::tree_util::RustTreeList>()
                .map(|list| list.0.clone())
        })
}

pub(super) fn read_ints(value: &crate::_src::core::CoreIrValue) -> Option<Vec<usize>> {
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

fn read_dim_pair(value: &crate::_src::core::CoreIrValue) -> Option<(Vec<usize>, Vec<usize>)> {
    let items = tuple_items(value)?;
    if items.len() != 2 {
        return None;
    }
    Some((read_ints(&items[0])?, read_ints(&items[1])?))
}

/// Decode the `dimension_numbers` primitive parameter.
pub fn param_dimension_numbers(
    params: &crate::_src::core::JaxprParams,
) -> Result<DotDimensionNumbers, crate::_src::core::SourceError> {
    let bad = || {
        crate::_src::core::SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
) -> Result<DType, crate::_src::core::SourceError> {
    // XLA ordering: complex, max exponent, mantissa bits, bit width, signedness.
    fn properties(dtype: DType) -> (bool, i32, i32, u16, bool) {
        let bits = crate::_src::dtypes::itemsize_bits(dtype).unwrap_or(0);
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
        Err(crate::_src::core::SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            format!("dot_general argument type error: {lhs}, {rhs}"),
        ))
    } else {
        Ok(lhs)
    }
}

/// Source `_dot_general_shape_rule` and `_dot_general_dtype_rule`.
pub fn dot_general_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &crate::_src::core::JaxprParams,
) -> Result<AbstractValueRef, crate::_src::core::SourceError> {
    if avals.len() != 2 {
        return Err(crate::_src::core::SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
        crate::_src::core::SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
        return Err(crate::_src::core::SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
            return Err(crate::_src::core::SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
                format!("dot_general requires {name} dimensions to be distinct, got {values:?}."),
            ));
        }
    }
    if lhs_batch.iter().any(|dim| lhs_contracting.contains(dim)) {
        return Err(crate::_src::core::SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            format!(
                "dot_general requires lhs batch dimensions to be disjoint from contracting \
                 dimensions, got lhs_batch {lhs_batch:?} and lhs_contracting {lhs_contracting:?}."
            ),
        ));
    }
    if rhs_batch.iter().any(|dim| rhs_contracting.contains(dim)) {
        return Err(crate::_src::core::SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            format!(
                "dot_general requires rhs batch dimensions to be disjoint from contracting \
                 dimensions, got rhs_batch {rhs_batch:?} and rhs_contracting {rhs_contracting:?}."
            ),
        ));
    }
    let lhs_batch_shape: Vec<usize> = lhs_batch.iter().map(|dim| lhs_shape[*dim]).collect();
    let rhs_batch_shape: Vec<usize> = rhs_batch.iter().map(|dim| rhs_shape[*dim]).collect();
    if lhs_batch_shape != rhs_batch_shape {
        return Err(crate::_src::core::SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
        return Err(crate::_src::core::SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
                        CoreIrError::Source(crate::_src::core::SourceError::new(
                            crate::_src::core::SourceErrorClass::TypeError,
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

fn dimension_numbers_value(dims: &DotDimensionNumbers) -> crate::_src::core::CoreIrValue {
    let pair = |lhs: &[usize], rhs: &[usize]| {
        Arc::new(crate::_src::tree_util::RustTreeTuple(vec![
            usizes(lhs),
            usizes(rhs),
        ])) as crate::_src::core::CoreIrValue
    };
    Arc::new(crate::_src::tree_util::RustTreeTuple(vec![
        pair(&dims.0.0, &dims.0.1),
        pair(&dims.1.0, &dims.1.1),
    ])) as crate::_src::core::CoreIrValue
}

/// Shape + dtype of any operand kind (host array, device array or tracer) for shape rules
/// that run before binding (e.g. `dot_general`).
fn host_aval(
    value: &crate::_src::core::CoreIrValue,
) -> Result<AbstractValueRef, crate::_src::core::CoreIrError> {
    let shape = crate::_src::numpy::lax_numpy::shape(value)?;
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(value)?;
    Ok(AbstractValueRef::new(crate::_src::core::ShapedArray::new(
        shape.iter().map(|dim| BigInt::from(*dim)).collect(),
        dtype,
        false,
    )))
}

/// `lax.dot_general`.
pub fn dot_general(
    lhs: &crate::_src::core::CoreIrValue,
    rhs: &crate::_src::core::CoreIrValue,
    dimension_numbers: &DotDimensionNumbers,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    // Run the source shape/dtype rule first so eager callers see the same
    // diagnostics as traced callers.
    let params = host_params(vec![(
        "dimension_numbers",
        dimension_numbers_value(dimension_numbers),
    )]);
    let lhs_aval = host_aval(lhs)?;
    let rhs_aval = host_aval(rhs)?;
    dot_general_abstract_eval(&[&lhs_aval, &rhs_aval], &params)
        .map_err(crate::_src::core::CoreIrError::Source)?;
    crate::_src::numpy::lax_numpy::apply(dot_general_p(), &[lhs.clone(), rhs.clone()], params)
}

/// `lax.dot` with the source's default dimension numbers for simple products.
pub fn dot(
    lhs: &crate::_src::core::CoreIrValue,
    rhs: &crate::_src::core::CoreIrValue,
    dimension_numbers: Option<&DotDimensionNumbers>,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    let dims = match dimension_numbers {
        Some(dims) => dims.clone(),
        None => {
            let lhs_rank = crate::_src::numpy::lax_numpy::shape(lhs)?;
            let rhs_rank = crate::_src::numpy::lax_numpy::shape(rhs)?;
            if !(1..=2).contains(&lhs_rank.len())
                || !(1..=2).contains(&rhs_rank.len())
                || lhs_rank[lhs_rank.len() - 1] != rhs_rank[0]
            {
                return Err(crate::_src::core::CoreIrError::Source(
                    crate::_src::core::SourceError::new(
                        crate::_src::core::SourceErrorClass::ValueError,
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
    operand: &crate::_src::core::CoreIrValue,
    padding_value: &crate::_src::core::CoreIrValue,
    padding_config: &[(isize, isize, isize)],
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    let config = Arc::new(crate::_src::tree_util::RustTreeTuple(
        padding_config
            .iter()
            .map(|(low, high, interior)| {
                Arc::new(crate::_src::tree_util::RustTreeTuple(vec![
                    Arc::new(BigInt::from(*low)) as crate::_src::core::CoreIrValue,
                    Arc::new(BigInt::from(*high)) as crate::_src::core::CoreIrValue,
                    Arc::new(BigInt::from(*interior)) as crate::_src::core::CoreIrValue,
                ])) as crate::_src::core::CoreIrValue
            })
            .collect(),
    )) as crate::_src::core::CoreIrValue;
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
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        iota_p(),
        &[],
        host_params(vec![
            ("dtype", Arc::new(dtype) as crate::_src::core::CoreIrValue),
            ("shape", usizes(shape)),
            (
                "dimension",
                Arc::new(BigInt::from(dimension)) as crate::_src::core::CoreIrValue,
            ),
        ]),
    )
}

// ---------------------------------------------------------------------------
// argmin / argmax
// ---------------------------------------------------------------------------

fn argminmax_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &crate::_src::core::JaxprParams,
    name: &str,
) -> Result<AbstractValueRef, crate::_src::core::SourceError> {
    let axes = param_ints(params, "axes")?.ok_or_else(|| {
        crate::_src::core::SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            format!("{name} requires axes"),
        )
    })?;
    if axes.len() != 1 {
        return Err(crate::_src::core::SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            format!("{name} requires exactly one axis"),
        ));
    }
    let index_dtype = param_dtype(params, "index_dtype")?.ok_or_else(|| {
        crate::_src::core::SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            format!("{name} requires index_dtype"),
        )
    })?;
    if !matches!(
        index_dtype.kind(),
        DTypeKind::SignedInteger | DTypeKind::UnsignedInteger
    ) {
        return Err(crate::_src::core::SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            format!("index_dtype must be an integer type, but got {index_dtype}"),
        ));
    }
    let cmp = operand_comparison(avals[0])?;
    let axis = usize::try_from(axes[0].clone()).map_err(|_| {
        crate::_src::core::SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            format!("Invalid axis {} for operand shape {:?}", axes[0], cmp.shape),
        )
    })?;
    if axis >= cmp.shape.len() {
        return Err(crate::_src::core::SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            format!("Invalid axis {axis} for operand shape {:?}", cmp.shape),
        ));
    }
    if cmp.shape[axis] < BigInt::from(1) {
        return Err(crate::_src::core::SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            format!(
                "argmin and argmax require non-empty reduced dimension. operand.shape={:?} axis={axis}",
                cmp.shape
            ),
        ));
    }
    let mut out_shape = cmp.shape.clone();
    out_shape.remove(axis);
    Ok(AbstractValueRef::new(crate::_src::core::ShapedArray::new(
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
                                CoreIrError::Source(crate::_src::core::SourceError::new(
                                    crate::_src::core::SourceErrorClass::TypeError,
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

fn index_dtype_value(dtype: DType) -> crate::_src::core::CoreIrValue {
    Arc::new(dtype) as crate::_src::core::CoreIrValue
}

/// `lax.argmax`.
pub fn argmax(
    operand: &crate::_src::core::CoreIrValue,
    axis: isize,
    index_dtype: DType,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    let params = host_params(vec![
        ("axes", signed(&[axis])),
        ("index_dtype", index_dtype_value(index_dtype)),
    ]);
    let operand_aval = host_aval(operand)?;
    argminmax_abstract_eval(&[&operand_aval], &params, "argmax")
        .map_err(crate::_src::core::CoreIrError::Source)?;
    crate::_src::numpy::lax_numpy::apply(argmax_p(), std::slice::from_ref(operand), params)
}

/// `lax.argmin`.
pub fn argmin(
    operand: &crate::_src::core::CoreIrValue,
    axis: isize,
    index_dtype: DType,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    let params = host_params(vec![
        ("axes", signed(&[axis])),
        ("index_dtype", index_dtype_value(index_dtype)),
    ]);
    let operand_aval = host_aval(operand)?;
    argminmax_abstract_eval(&[&operand_aval], &params, "argmin")
        .map_err(crate::_src::core::CoreIrError::Source)?;
    crate::_src::numpy::lax_numpy::apply(argmin_p(), std::slice::from_ref(operand), params)
}

// ---------------------------------------------------------------------------
// Sort
// ---------------------------------------------------------------------------

/// Source `_sort_abstract_eval`: equal shapes across operands, `num_keys`
/// between 1 and the operand count, and the same shape/dtype outputs.
pub fn sort_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &crate::_src::core::JaxprParams,
) -> Result<Vec<AbstractValueRef>, SourceError> {
    if avals.is_empty() {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
                crate::_src::core::SourceErrorClass::TypeError,
                format!("Arguments to sort must have equal shapes, got: {shapes}"),
            ));
        }
    }
    let num_keys = param_int(params, "num_keys")?
        .map(|value| value.to_string().parse::<usize>().unwrap_or(1))
        .unwrap_or(1);
    if num_keys == 0 || num_keys > avals.len() {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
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
            crate::_src::core::SourceErrorClass::ValueError,
            format!("sort: dimension {dimension} is out of bounds for array of rank {rank}"),
        ));
    }
    Ok(avals.iter().map(|aval| (*aval).clone()).collect())
}

/// Static last-axis top_k used by random.choice.
pub(crate) fn top_k(operand: &CoreIrValue, k: usize) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    static TOP_K: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("top_k");
        primitive.set_multiple_results(true);
        primitive.def_abstract_eval(Arc::new(
            |args: &[CoreIrValue], params: &crate::_src::core::JaxprParams| {
                let aval = operand_comparison(&value_as_aval(&args[0])?).map_err(CoreIrError::Source)?;
                let mut shape = aval.shape.clone();
                let Some(axis) = shape.len().checked_sub(1) else {
                    return Err(crate::_src::core::type_error("top_k operand must have >= 1 dimension, got ()"));
                };
                let k = param_int(params, "k").map_err(CoreIrError::Source)?.expect("static k");
                if shape[axis] < k {
                    return Err(crate::_src::core::value_error(format!(
                        "k argument to top_k must be no larger than size along axis; got k={k} with shape={shape:?} and axis={axis}"
                    )));
                }
                if shape[axis] > BigInt::from(i32::MAX as i64 + 1) {
                    return Err(crate::_src::core::value_error(format!(
                        "top_k returns int32 indices, which will overflow for array dimensions larger than the maximum int32 (2147483647). Got operand.shape={}", python_tuple(&shape)
                    )));
                }
                if aval.dtype.kind() == DTypeKind::ComplexFloating {
                    return Err(crate::_src::core::value_error("top_k is not compatible with complex inputs."));
                }
                shape[axis] = k;
                let values = shaped_with(&aval, shape.clone(), aval.dtype, aval.weak_type);
                let indices = shaped_with(&aval, shape, DType::Int32, false);
                Ok(Arc::new(crate::_src::core::JaxprTuple::new(vec![
                    Arc::new(values) as CoreIrValue, Arc::new(indices) as CoreIrValue,
                ])) as CoreIrValue)
            },
        ));
        PrimitiveRef::new(primitive)
    });
    let params = host_params(vec![("k", Arc::new(BigInt::from(k)) as CoreIrValue)]);
    let mut out = crate::_src::numpy::lax_numpy::apply_multi(&TOP_K, std::slice::from_ref(operand), params)?;
    let indices = out.pop().expect("top_k indices");
    Ok((out.pop().expect("top_k values"), indices))
}

/// Source `sort_p` (variadic; multiple results).
pub fn sort_p() -> &'static PrimitiveRef {
    static SORT_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("sort");
        primitive.set_multiple_results(true);
        primitive.def_abstract_eval(std::sync::Arc::new(
            |args: &[CoreIrValue], params: &crate::_src::core::JaxprParams| {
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
                Ok(std::sync::Arc::new(crate::_src::core::JaxprTuple::new(items)) as CoreIrValue)
            },
        ));
        PrimitiveRef::new(primitive)
    });
    &SORT_P
}

/// `lax.sort` over one or more operands (lexicographic on the first
/// `num_keys` operands, XLA total order for floats).
pub fn sort(
    operands: &[crate::_src::core::CoreIrValue],
    dimension: isize,
    is_stable: bool,
    num_keys: usize,
) -> Result<Vec<crate::_src::core::CoreIrValue>, crate::_src::core::CoreIrError> {
    if operands.is_empty() {
        return Err(crate::_src::core::CoreIrError::Source(SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            "Sort requires at least one operand",
        )));
    }
    let params = host_params(vec![
        ("dimension", dimension_value(dimension)),
        (
            "is_stable",
            std::sync::Arc::new(is_stable) as crate::_src::core::CoreIrValue,
        ),
        ("num_keys", dimension_value(num_keys as isize)),
    ]);
    crate::_src::numpy::lax_numpy::apply_multi(sort_p(), operands, params)
}

/// `lax.sort_key_val`: sort `keys` and apply the same permutation to `values`.
pub fn sort_key_val(
    keys: &crate::_src::core::CoreIrValue,
    values: &crate::_src::core::CoreIrValue,
    dimension: isize,
    is_stable: bool,
) -> Result<
    (
        crate::_src::core::CoreIrValue,
        crate::_src::core::CoreIrValue,
    ),
    crate::_src::core::CoreIrError,
> {
    let mut outs = sort(&[keys.clone(), values.clone()], dimension, is_stable, 1)?;
    let values = outs.pop().expect("sort returns one result per operand");
    let keys = outs.pop().expect("sort returns one result per operand");
    Ok((keys, values))
}

fn dimension_value(value: isize) -> crate::_src::core::CoreIrValue {
    Arc::new(num_bigint::BigInt::from(value)) as crate::_src::core::CoreIrValue
}

