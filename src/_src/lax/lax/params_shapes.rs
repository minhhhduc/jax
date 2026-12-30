use super::*;

// ---------------------------------------------------------------------------
// Parameter-driven primitives (convert/bitcast/reshape/broadcast/transpose/rev)
// ---------------------------------------------------------------------------


/// Read one primitive parameter handle.
pub(super) fn read_param(params: &crate::_src::core::JaxprParams, key: &str) -> Option<CoreIrValue> {
    params
        .read()
        .ok()
        .and_then(|values| values.get(key).cloned())
}

/// Read a dtype-valued parameter.
pub fn param_dtype(
    params: &crate::_src::core::JaxprParams,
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
        crate::_src::core::SourceErrorClass::TypeError,
        format!("parameter {key} must be a dtype"),
    ))
}

/// Read a bool-valued parameter.
pub fn param_bool(
    params: &crate::_src::core::JaxprParams,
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
        crate::_src::core::SourceErrorClass::TypeError,
        format!("parameter {key} must be a bool"),
    ))
}

/// Read a tuple-of-integers parameter; `None` models `None`/absent values.
pub fn param_ints(
    params: &crate::_src::core::JaxprParams,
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
            crate::_src::core::SourceErrorClass::TypeError,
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
                crate::_src::core::SourceErrorClass::TypeError,
                format!("parameter {key} must contain integers"),
            ));
        };
        out.push(value);
    }
    Ok(Some(out))
}

pub(super) fn operand_comparison(
    aval: &AbstractValueRef,
) -> Result<crate::_src::core::AvalComparison, SourceError> {
    aval.comparison().ok_or_else(|| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            format!(
                "Attempting to pass an unexpected type {} to a primitive",
                aval.source_repr().unwrap_or_default()
            ),
        )
    })
}

pub(super) fn python_tuple(values: &[BigInt]) -> String {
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

pub(super) fn shaped_with(
    comparison: &crate::_src::core::AvalComparison,
    shape: Vec<BigInt>,
    dtype: DType,
    weak_type: bool,
) -> AbstractValueRef {
    AbstractValueRef::new(crate::_src::core::ShapedArray::new_with(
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
    comparison: &crate::_src::core::AvalComparison,
    new_sizes: &[BigInt],
    dimensions: Option<&[BigInt]>,
) -> Result<Vec<BigInt>, SourceError> {
    if new_sizes.iter().any(|dim| *dim < BigInt::from(0)) {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
                crate::_src::core::SourceErrorClass::TypeError,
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
    comparison: &crate::_src::core::AvalComparison,
    shape: &[BigInt],
    broadcast_dimensions: &[BigInt],
) -> Result<Vec<BigInt>, SourceError> {
    let operand_ndim = comparison.shape.len();
    if operand_ndim != broadcast_dimensions.len() {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            format!(
                "broadcast_in_dim broadcast_dimensions must have length equal to operand ndim; \
                 got broadcast_dimensions {} for operand ndim {operand_ndim}.",
                python_tuple(broadcast_dimensions)
            ),
        ));
    }
    if shape.len() < operand_ndim {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
                crate::_src::core::SourceErrorClass::TypeError,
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
                crate::_src::core::SourceErrorClass::TypeError,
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
                crate::_src::core::SourceErrorClass::TypeError,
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
                crate::_src::core::SourceErrorClass::TypeError,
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
    comparison: &crate::_src::core::AvalComparison,
    permutation: &[BigInt],
) -> Result<Vec<BigInt>, SourceError> {
    let mut sorted: Vec<BigInt> = permutation.to_vec();
    sorted.sort();
    let expected: Vec<BigInt> = (0..comparison.shape.len()).map(BigInt::from).collect();
    if sorted != expected {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
    comparison: &crate::_src::core::AvalComparison,
    dimensions: &[BigInt],
) -> Result<Vec<BigInt>, SourceError> {
    let mut unique = Vec::new();
    for dim in dimensions {
        if unique.contains(dim) {
            return Err(SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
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
            crate::_src::core::SourceErrorClass::TypeError,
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
    params: &crate::_src::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let comparison = operand_comparison(avals[0])?;
    let new_dtype = param_dtype(params, "new_dtype")?.ok_or_else(|| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
    params: &crate::_src::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let comparison = operand_comparison(avals[0])?;
    let new_dtype = param_dtype(params, "new_dtype")?.ok_or_else(|| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            "bitcast_convert_type requires a new_dtype parameter",
        )
    })?;
    let old_dtype = comparison.dtype;
    let old_bits = crate::_src::dtypes::itemsize_bits(old_dtype).map_err(|error| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            error.to_string(),
        )
    })? as usize;
    let new_bits = crate::_src::dtypes::itemsize_bits(new_dtype).map_err(|error| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
            crate::_src::core::SourceErrorClass::TypeError,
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
                crate::_src::core::SourceErrorClass::ValueError,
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
    params: &crate::_src::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let comparison = operand_comparison(avals[0])?;
    let new_sizes = param_ints(params, "new_sizes")?.ok_or_else(|| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
    params: &crate::_src::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let comparison = operand_comparison(avals[0])?;
    let shape = param_ints(params, "shape")?.ok_or_else(|| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
    params: &crate::_src::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let comparison = operand_comparison(avals[0])?;
    let permutation = param_ints(params, "permutation")?.ok_or_else(|| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
    params: &crate::_src::core::JaxprParams,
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
        &crate::_src::core::JaxprParams,
    ) -> Result<AbstractValueRef, SourceError>
    + Send
    + Sync
    + 'static,
) {
    let rule = std::sync::Arc::new(rule);
    primitive.def_abstract_eval(std::sync::Arc::new(
        move |args: &[crate::_src::core::CoreIrValue],
              params: &crate::_src::core::JaxprParams| {
            let mut avals = Vec::with_capacity(args.len());
            for arg in args {
                let aval = value_as_aval(arg)?;
                avals.push(aval);
            }
            let refs: Vec<&AbstractValueRef> = avals.iter().collect();
            let out = rule(&refs, params).map_err(CoreIrError::Source)?;
            Ok(std::sync::Arc::new(out) as crate::_src::core::CoreIrValue)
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
    params: &crate::_src::core::JaxprParams,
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
        crate::_src::core::SourceErrorClass::TypeError,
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
            crate::_src::core::SourceErrorClass::TypeError,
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
    params: &crate::_src::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    if avals.is_empty() {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
            crate::_src::core::SourceErrorClass::TypeError,
            "concatenate requires a dimension parameter",
        )
    })?;
    let ndim = shapes[0].len();
    let dimension_index = usize::try_from(dimension.clone()).unwrap_or(usize::MAX);
    if dimension_index >= ndim {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
                    crate::_src::core::SourceErrorClass::TypeError,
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
    params: &crate::_src::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    if avals.len() != 2 {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            "pad requires an operand and a padding value",
        ));
    }
    let operand = operand_comparison(avals[0])?;
    let padding_value = operand_comparison(avals[1])?;
    if !padding_value.shape.is_empty() {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            format!(
                "padding_value must be a scalar; got np.shape(padding_value)={}",
                python_tuple(&padding_value.shape)
            ),
        ));
    }
    if operand.dtype != padding_value.dtype {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            format!(
                "pad operand and padding_value must be same dtype: got {} and {}.",
                operand.dtype, padding_value.dtype
            ),
        ));
    }
    let config = param_padding_config(params, "padding_config")?.ok_or_else(|| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            "pad requires a padding_config parameter",
        )
    })?;
    if config.len() != operand.shape.len() {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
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
            crate::_src::core::SourceErrorClass::ValueError,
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
            crate::_src::core::SourceErrorClass::ValueError,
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
    params: &crate::_src::core::JaxprParams,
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
            crate::_src::core::SourceErrorClass::TypeError,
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
                    crate::_src::core::SourceErrorClass::TypeError,
                    format!("parameter {key} must contain (low, high, interior) triples"),
                )
            })?;
        if triple.len() != 3 {
            return Err(SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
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
                    crate::_src::core::SourceErrorClass::TypeError,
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
                crate::_src::core::SourceErrorClass::ValueError,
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
                crate::_src::core::SourceErrorClass::ValueError,
                format!(
                    "dimensions outside range [0, ndim): {}",
                    python_tuple(dimensions)
                ),
            ));
        }
        if shape[index] != BigInt::from(1) {
            return Err(SourceError::new(
                crate::_src::core::SourceErrorClass::ValueError,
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
    params: &crate::_src::core::JaxprParams,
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
    params: &crate::_src::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let comparison = operand_comparison(avals[0])?;
    let start_indices = param_ints(params, "start_indices")?.ok_or_else(|| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            "slice requires a start_indices parameter",
        )
    })?;
    let limit_indices = param_ints(params, "limit_indices")?.ok_or_else(|| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            "slice requires a limit_indices parameter",
        )
    })?;
    let strides = param_ints(params, "strides")?;
    if comparison.shape.len() != start_indices.len() {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
            crate::_src::core::SourceErrorClass::TypeError,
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
                crate::_src::core::SourceErrorClass::TypeError,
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
            crate::_src::core::SourceErrorClass::TypeError,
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
                crate::_src::core::SourceErrorClass::TypeError,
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
                    crate::_src::core::SourceErrorClass::TypeError,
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
                    crate::_src::core::SourceErrorClass::TypeError,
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
    params: &crate::_src::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let comparison = operand_comparison(avals[0])?;
    let slice_sizes = param_ints(params, "slice_sizes")?.ok_or_else(|| {
        SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            "dynamic_slice requires a slice_sizes parameter",
        )
    })?;
    for (dim, size) in comparison.shape.iter().zip(slice_sizes.iter()) {
        if size > dim {
            return Err(SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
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
            crate::_src::core::SourceErrorClass::TypeError,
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
                crate::_src::core::SourceErrorClass::TypeError,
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
    _params: &crate::_src::core::JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let operand = operand_comparison(avals[0])?;
    let update = operand_comparison(avals[1])?;
    if operand.shape.len() != update.shape.len() {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
            crate::_src::core::SourceErrorClass::TypeError,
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
                crate::_src::core::SourceErrorClass::TypeError,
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
    params: &crate::_src::core::JaxprParams,
) -> Result<Vec<AbstractValueRef>, SourceError> {
    if avals.is_empty() || !avals.len().is_multiple_of(2) {
        return Err(SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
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
            crate::_src::core::SourceErrorClass::ValueError,
            format!("reduce found non-scalar initial value: [{rendered}]"),
        ));
    }
    for (operand, init) in operand_comparisons.iter().zip(init_comparisons.iter()) {
        if operand.dtype != init.dtype {
            return Err(SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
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

pub(super) fn register_single_param_primitive(
    primitive: &Primitive,
    rule: impl Fn(
        &[&AbstractValueRef],
        &crate::_src::core::JaxprParams,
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
            |args: &[CoreIrValue], params: &crate::_src::core::JaxprParams| {
                let mut avals = Vec::with_capacity(args.len());
                for arg in args {
                    avals.push(value_as_aval(arg)?);
                }
                let refs: Vec<&AbstractValueRef> = avals.iter().collect();
                let outs = reduce_abstract_eval(&refs, params).map_err(CoreIrError::Source)?;
                let items: Vec<crate::_src::tree_util::RustTreeValue> = outs
                    .into_iter()
                    .map(|aval| std::sync::Arc::new(aval) as crate::_src::tree_util::RustTreeValue)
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
            crate::_src::core::SourceErrorClass::ValueError,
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
            crate::_src::core::SourceErrorClass::ValueError,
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
    comparison: &crate::_src::core::AvalComparison,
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
    operand: &crate::_src::core::CoreIrValue,
    axes: &[usize],
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        primitive,
        std::slice::from_ref(operand),
        host_params(vec![("axes", usizes(axes))]),
    )
}

/// `lax.reduce_sum`.
pub fn reduce_sum(
    operand: &crate::_src::core::CoreIrValue,
    axes: &[usize],
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    bind_reduce_op(reduce_sum_p(), operand, axes)
}

/// `lax.reduce_or`.
pub fn reduce_or(
    operand: &crate::_src::core::CoreIrValue,
    axes: &[usize],
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    bind_reduce_op(reduce_or_p(), operand, axes)
}

/// `lax.reduce_and`.
pub fn reduce_and(
    operand: &crate::_src::core::CoreIrValue,
    axes: &[usize],
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    bind_reduce_op(reduce_and_p(), operand, axes)
}

/// `lax.reduce_max`.
pub fn reduce_max(
    operand: &crate::_src::core::CoreIrValue,
    axes: &[usize],
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    bind_reduce_op(reduce_max_p(), operand, axes)
}

/// `lax.reduce_min`.
pub fn reduce_min(
    operand: &crate::_src::core::CoreIrValue,
    axes: &[usize],
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    bind_reduce_op(reduce_min_p(), operand, axes)
}

/// `lax.reduce_prod`.
pub fn reduce_prod(
    operand: &crate::_src::core::CoreIrValue,
    axes: &[usize],
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    bind_reduce_op(reduce_prod_p(), operand, axes)
}

