//! Port of `jax/_src/lax/windowed_reductions.py`: windowed reductions, their
//! shape rules, the monoid fast paths, batching registration and the
//! `reduce_window_sum` transpose rule.
//!
//! Provider boundaries: `select_and_scatter*` and `select_and_gather_add` have
//! shape/abstract rules only and report that the native backend is required
//! for execution, matching the existing `lax.reduce` boundary.

use crate::_src::core::{type_error};
use std::sync::{Arc, LazyLock};

use num_bigint::BigInt;

use crate::_src::core::{value_error, 
    AbstractValueRef, CoreIrError, CoreIrValue, Jaxpr, JaxprParams, Primitive, PrimitiveRef,
    ShapedArray, SourceError, SourceErrorClass,
};
use crate::_src::dtypes::{DType, DTypeKind, isdtype};
use crate::_src::interpreters::ad;
use crate::_src::interpreters::batching::{self, BatchDim};

use super::convolution::{PaddingSpec, conv_vjp_lhs_padding};
use super::lax;



fn dtype_of(value: &CoreIrValue) -> Result<DType, CoreIrError> {
    crate::_src::numpy::lax_numpy::value_dtype(value)
}

pub(super) fn bigints(values: &[usize]) -> Vec<BigInt> {
    values.iter().map(|&value| BigInt::from(value)).collect()
}

fn usize_shape(values: &[BigInt]) -> Vec<usize> {
    values
        .iter()
        .map(|value| value.to_string().parse::<usize>().unwrap_or(0))
        .collect()
}

use crate::_src::util::python_tuple;

/// Source `padtype_to_pads` adapter over host-sized shapes.
pub fn padtype_to_pads(
    in_shape: &[usize],
    window_shape: &[usize],
    window_strides: &[usize],
    padding: &str,
) -> Result<Vec<(usize, usize)>, CoreIrError> {
    let rank = in_shape.len();
    if window_shape.len() != rank || window_strides.len() != rank {
        return Err(value_error(
            "in_shape, window_shape, and window_strides must have equal rank",
        ));
    }
    let kind = lax::PaddingType::parse(padding).map_err(CoreIrError::Source)?;
    let pads = lax::padtype_to_pads(
        &bigints(in_shape),
        &bigints(window_shape),
        &bigints(window_strides),
        kind,
    )
    .map_err(CoreIrError::Source)?;
    Ok(pads
        .into_iter()
        .map(|(low, high)| {
            (
                low.to_string().parse::<usize>().unwrap_or(0),
                high.to_string().parse::<usize>().unwrap_or(0),
            )
        })
        .collect())
}

/// Source `lax._check_shapelike`.
fn check_shapelike(
    fun_name: &str,
    arg_name: &str,
    values: &[usize],
    non_zero_shape: bool,
) -> Result<(), CoreIrError> {
    let lower_bound = usize::from(non_zero_shape);
    if values.iter().any(|&value| value < lower_bound) {
        return Err(type_error(format!(
            "{fun_name} {arg_name} must have every element be {}, got {}.",
            if non_zero_shape {
                "strictly positive"
            } else {
                "nonnegative"
            },
            python_tuple(values)
        )));
    }
    Ok(())
}

/// Source `lax._dilate_shape` over host-sized shapes.
fn dilate_shape(shape: &[usize], dilation: &[usize]) -> Result<Vec<usize>, CoreIrError> {
    if dilation.iter().any(|&factor| factor == 0) {
        return Err(type_error(format!(
            "All dilations must be positive, got {}.",
            python_tuple(dilation)
        )));
    }
    let dilated =
        lax::dilate_shape(&bigints(shape), &bigints(dilation)).map_err(CoreIrError::Source)?;
    Ok(usize_shape(&dilated))
}

/// Source `reduce_window_shape_tuple`.
pub fn reduce_window_shape_tuple(
    operand_shape: &[usize],
    window_dimensions: &[usize],
    window_strides: &[usize],
    padding: &[(isize, isize)],
    base_dilation: Option<&[usize]>,
    window_dilation: Option<&[usize]>,
) -> Result<Vec<usize>, CoreIrError> {
    let mut operand_shape = operand_shape.to_vec();
    let mut window_dimensions = window_dimensions.to_vec();
    if let Some(base_dilation) = base_dilation {
        operand_shape = dilate_shape(&operand_shape, base_dilation)?;
    }
    if let Some(window_dilation) = window_dilation {
        window_dimensions = dilate_shape(&window_dimensions, window_dilation)?;
    }
    let mut out = Vec::with_capacity(operand_shape.len());
    for (index, dim) in operand_shape.iter().enumerate() {
        let (low, high) = padding.get(index).copied().unwrap_or((0, 0));
        let padded = (*dim as isize + low + high).max(0);
        let window = window_dimensions[index] as isize;
        let stride = window_strides[index] as isize;
        let size = if padded < window || stride == 0 {
            0
        } else {
            (padded - window) / stride + 1
        };
        out.push(size.max(0) as usize);
    }
    Ok(out)
}

/// Source `_common_reduce_window_shape_rule`.
pub fn common_reduce_window_shape_rule(
    operand_shape: &[usize],
    window_dimensions: &[usize],
    window_strides: &[usize],
    padding: &[(isize, isize)],
    base_dilation: &[usize],
    window_dilation: &[usize],
) -> Result<Vec<usize>, CoreIrError> {
    check_shapelike(
        "reduce_window",
        "window_dimensions",
        window_dimensions,
        true,
    )?;
    check_shapelike("reduce_window", "window_strides", window_strides, true)?;
    check_shapelike("reduce_window", "base_dilation", base_dilation, false)?;
    check_shapelike("reduce_window", "window_dilation", window_dilation, false)?;
    if operand_shape.len() != window_dimensions.len() {
        return Err(type_error(format!(
            "reduce_window got the wrong number of window_dimensions for operand: got operand \
             shape {} with window_dimensions {}.",
            python_tuple(operand_shape),
            python_tuple(window_dimensions)
        )));
    }
    if window_strides.len() != window_dimensions.len() {
        return Err(type_error(format!(
            "reduce_window got inconsistent window_strides and window_dimensions: got \
             window_strides {} and window_dimensions {}.",
            python_tuple(window_strides),
            python_tuple(window_dimensions)
        )));
    }
    if base_dilation.len() != window_dimensions.len() {
        return Err(type_error(format!(
            "reduce_window got inconsistent base_dilation and window_dimensions: got \
             base_dilation {} and window_dimensions {}.",
            python_tuple(base_dilation),
            python_tuple(window_dimensions)
        )));
    }
    if window_dilation.len() != window_dimensions.len() {
        return Err(type_error(format!(
            "reduce_window got inconsistent window_dilation and window_dimensions: got \
             window_dilation {} and window_dimensions {}.",
            python_tuple(window_dilation),
            python_tuple(window_dimensions)
        )));
    }
    reduce_window_shape_tuple(
        operand_shape,
        window_dimensions,
        window_strides,
        padding,
        Some(base_dilation),
        Some(window_dilation),
    )
}

pub(super) fn read_vec(params: &JaxprParams, key: &str) -> Result<Vec<usize>, SourceError> {
    match lax::param_ints(params, key)? {
        Some(values) => Ok(values
            .iter()
            .map(|value| value.to_string().parse::<usize>().unwrap_or(0))
            .collect()),
        None => Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!("reduce_window requires {key}"),
        )),
    }
}

pub(super) fn read_dilation(params: &JaxprParams, key: &str, rank: usize) -> Result<Vec<usize>, SourceError> {
    Ok(match lax::param_ints(params, key)? {
        Some(values) => values
            .iter()
            .map(|value| value.to_string().parse::<usize>().unwrap_or(0))
            .collect(),
        None => vec![1; rank],
    })
}

pub(super) fn read_padding(params: &JaxprParams) -> Result<Vec<(isize, isize)>, SourceError> {
    let config = lax::param_padding_config(params, "padding")?;
    Ok(config
        .unwrap_or_default()
        .into_iter()
        .map(|(low, high, _)| {
            (
                low.to_string().parse::<isize>().unwrap_or(0),
                high.to_string().parse::<isize>().unwrap_or(0),
            )
        })
        .collect())
}

pub(super) fn comparison_shape(aval: &AbstractValueRef) -> Result<Vec<usize>, SourceError> {
    aval.comparison()
        .map(|comparison| {
            comparison
                .shape
                .iter()
                .map(|dim| dim.to_string().parse::<usize>().unwrap_or(0))
                .collect()
        })
        .ok_or_else(|| SourceError::new(SourceErrorClass::TypeError, "expected a shaped aval"))
}

pub(super) fn input_dtype(aval: &AbstractValueRef) -> Result<DType, SourceError> {
    aval.comparison()
        .map(|comparison| comparison.dtype)
        .ok_or_else(|| SourceError::new(SourceErrorClass::TypeError, "expected a shaped aval"))
}

pub(super) fn shaped_like(shape: Vec<usize>, dtype: DType) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(bigints(&shape), dtype, false))
}

/// Source `_reduce_window_sum_shape_rule` dtype check.
fn reduce_window_sum_dtype_rule(aval: &AbstractValueRef) -> Result<DType, SourceError> {
    let dtype = input_dtype(aval)?;
    if !isdtype(dtype, DTypeKind::Numeric) {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "operand to reduce_window_sum must have a number dtype, got {}",
                super::utils::dtype_to_string(dtype)
            ),
        ));
    }
    Ok(dtype)
}

fn window_abstract_eval(
    name: &str,
    avals: &[&AbstractValueRef],
    params: &JaxprParams,
    dtype_rule: impl Fn(&AbstractValueRef) -> Result<DType, SourceError>,
) -> Result<AbstractValueRef, SourceError> {
    if avals.len() != 1 {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!("{name} requires one operand"),
        ));
    }
    let shape = comparison_shape(avals[0])?;
    let window_dimensions = read_vec(params, "window_dimensions")?;
    let window_strides = read_vec(params, "window_strides")?;
    let padding = read_padding(params)?;
    let base_dilation = read_dilation(params, "base_dilation", shape.len())?;
    let window_dilation = read_dilation(params, "window_dilation", shape.len())?;
    let dtype = dtype_rule(avals[0])?;
    let out_shape = common_reduce_window_shape_rule(
        &shape,
        &window_dimensions,
        &window_strides,
        &padding,
        &base_dilation,
        &window_dilation,
    )
    .map_err(|error| match error {
        CoreIrError::Source(error) => error,
        other => SourceError::new(SourceErrorClass::TypeError, other.to_string()),
    })?;
    Ok(shaped_like(out_shape, dtype))
}

/// Source `reduce_window_sum_p`.
pub fn reduce_window_sum_p() -> &'static PrimitiveRef {
    static REDUCE_WINDOW_SUM_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("reduce_window_sum");
        lax::register_param_abstract_eval(&primitive, |avals, params| {
            window_abstract_eval("reduce_window_sum", avals, params, reduce_window_sum_dtype_rule)
        });
        let primitive_ref = PrimitiveRef::new(primitive.clone());
        install_sum_rules(&primitive);
        install_window_batcher(&primitive, primitive_ref.clone());
        primitive_ref
    });
    &REDUCE_WINDOW_SUM_P
}

/// Source `reduce_window_max_p`.
pub fn reduce_window_max_p() -> &'static PrimitiveRef {
    static REDUCE_WINDOW_MAX_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("reduce_window_max");
        lax::register_param_abstract_eval(&primitive, |avals, params| {
            window_abstract_eval("reduce_window_max", avals, params, input_dtype)
        });
        let primitive_ref = PrimitiveRef::new(primitive.clone());
        install_window_batcher(&primitive, primitive_ref.clone());
        primitive_ref
    });
    &REDUCE_WINDOW_MAX_P
}

/// Source `reduce_window_min_p`.
pub fn reduce_window_min_p() -> &'static PrimitiveRef {
    static REDUCE_WINDOW_MIN_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("reduce_window_min");
        lax::register_param_abstract_eval(&primitive, |avals, params| {
            window_abstract_eval("reduce_window_min", avals, params, input_dtype)
        });
        let primitive_ref = PrimitiveRef::new(primitive.clone());
        install_window_batcher(&primitive, primitive_ref.clone());
        primitive_ref
    });
    &REDUCE_WINDOW_MIN_P
}

fn make_select_primitive(
    name: &'static str,
    operand_count: usize,
    shape_rule: fn(&[Vec<usize>]) -> Result<Vec<usize>, CoreIrError>,
) -> PrimitiveRef {
    let primitive = Primitive::new(name);
    lax::register_param_abstract_eval(&primitive, move |avals, _params| {
        if avals.len() != operand_count {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                format!("{name} requires {operand_count} operands"),
            ));
        }
        let shapes = avals
            .iter()
            .map(|aval| comparison_shape(aval))
            .collect::<Result<Vec<_>, _>>()?;
        let dtype = input_dtype(avals[0])?;
        let out_shape = shape_rule(&shapes).map_err(|error| match error {
            CoreIrError::Source(error) => error,
            other => SourceError::new(SourceErrorClass::TypeError, other.to_string()),
        })?;
        Ok(shaped_like(out_shape, dtype))
    });
    PrimitiveRef::new(primitive)
}

/// Source `_select_and_scatter_shape_rule`.
fn select_and_scatter_shape_rule(shapes: &[Vec<usize>]) -> Result<Vec<usize>, CoreIrError> {
    Ok(shapes[0].clone())
}

/// Source `select_and_scatter_p`.
pub fn select_and_scatter_p() -> &'static PrimitiveRef {
    static SELECT_AND_SCATTER_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        make_select_primitive("select_and_scatter", 3, select_and_scatter_shape_rule)
    });
    &SELECT_AND_SCATTER_P
}

/// Source `_select_and_scatter_add_shape_rule`.
fn select_and_scatter_add_shape_rule(shapes: &[Vec<usize>]) -> Result<Vec<usize>, CoreIrError> {
    Ok(shapes[1].clone())
}

/// Source `select_and_scatter_add_p`.
pub fn select_and_scatter_add_p() -> &'static PrimitiveRef {
    static SELECT_AND_SCATTER_ADD_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        make_select_primitive(
            "select_and_scatter_add",
            2,
            select_and_scatter_add_shape_rule,
        )
    });
    &SELECT_AND_SCATTER_ADD_P
}

/// Source `_select_and_gather_add_shape_rule`.
fn select_and_gather_add_shape_rule(shapes: &[Vec<usize>]) -> Result<Vec<usize>, CoreIrError> {
    if shapes[0] != shapes[1] {
        return Err(type_error(format!(
            "select_and_gather_add tangents and operand shapes must match, got {} and {}.",
            python_tuple(&shapes[0]),
            python_tuple(&shapes[1])
        )));
    }
    Ok(shapes[1].clone())
}

/// Source `select_and_gather_add_p`.
pub fn select_and_gather_add_p() -> &'static PrimitiveRef {
    static SELECT_AND_GATHER_ADD_P: LazyLock<PrimitiveRef> =
        LazyLock::new(|| make_select_primitive("select_and_gather_add", 2, select_and_gather_add_shape_rule));
    &SELECT_AND_GATHER_ADD_P
}

/// Source `_get_max_identity`/`_get_min_identity` check against a concrete scalar.
fn is_identity_value(value: &CoreIrValue, maximum: bool) -> Result<bool, CoreIrError> {
    let arr = crate::Array::from_core(Arc::clone(value))?;
    if arr.as_native().is_none() || !arr.shape().is_empty() {
        return Ok(false);
    }
    match arr.dtype() {
        DType::Float32 => {
            let expected = if maximum { f32::NEG_INFINITY } else { f32::INFINITY };
            Ok(arr.to_host::<f32>()?.first() == Some(&expected))
        }
        DType::Float64 => {
            let expected = if maximum { f64::NEG_INFINITY } else { f64::INFINITY };
            Ok(arr.to_host::<f64>()?.first() == Some(&expected))
        }
        DType::Int8 => {
            let expected = if maximum { i8::MIN } else { i8::MAX };
            Ok(arr.to_host::<i8>()?.first() == Some(&expected))
        }
        DType::Int16 => {
            let expected = if maximum { i16::MIN } else { i16::MAX };
            Ok(arr.to_host::<i16>()?.first() == Some(&expected))
        }
        DType::Int32 => {
            let expected = if maximum { i32::MIN } else { i32::MAX };
            Ok(arr.to_host::<i32>()?.first() == Some(&expected))
        }
        DType::Int64 => {
            let expected = if maximum { i64::MIN } else { i64::MAX };
            Ok(arr.to_host::<i64>()?.first() == Some(&expected))
        }
        DType::Uint8 => {
            let expected = if maximum { u8::MIN } else { u8::MAX };
            Ok(arr.to_host::<u8>()?.first() == Some(&expected))
        }
        DType::Uint16 => {
            let expected = if maximum { u16::MIN } else { u16::MAX };
            Ok(arr.to_host::<u16>()?.first() == Some(&expected))
        }
        DType::Uint32 => {
            let expected = if maximum { u32::MIN } else { u32::MAX };
            Ok(arr.to_host::<u32>()?.first() == Some(&expected))
        }
        DType::Uint64 => {
            let expected = if maximum { u64::MIN } else { u64::MAX };
            Ok(arr.to_host::<u64>()?.first() == Some(&expected))
        }
        DType::Bool => Ok(arr.to_host::<bool>()?.first() == Some(&!maximum)),
        DType::Float16 | DType::Bfloat16 => Ok(false),
        dtype => Err(value_error(format!(
            "Unsupported dtype for {}: {}",
            if maximum { "max" } else { "min" },
            super::utils::dtype_to_string(dtype)
        ))),
    }
}

fn is_zero_value(value: &CoreIrValue) -> Result<bool, CoreIrError> {
    let arr = crate::Array::from_core(Arc::clone(value))?;
    if arr.as_native().is_none() || !arr.shape().is_empty() {
        return Ok(false);
    }
    match arr.dtype() {
        DType::Float32 => Ok(arr.to_host::<f32>()?.first() == Some(&0.0)),
        DType::Float64 => Ok(arr.to_host::<f64>()?.first() == Some(&0.0)),
        DType::Int8 => Ok(arr.to_host::<i8>()?.first() == Some(&0)),
        DType::Int16 => Ok(arr.to_host::<i16>()?.first() == Some(&0)),
        DType::Int32 => Ok(arr.to_host::<i32>()?.first() == Some(&0)),
        DType::Int64 => Ok(arr.to_host::<i64>()?.first() == Some(&0)),
        DType::Uint8 => Ok(arr.to_host::<u8>()?.first() == Some(&0)),
        DType::Uint16 => Ok(arr.to_host::<u16>()?.first() == Some(&0)),
        DType::Uint32 => Ok(arr.to_host::<u32>()?.first() == Some(&0)),
        DType::Uint64 => Ok(arr.to_host::<u64>()?.first() == Some(&0)),
        DType::Bool => Ok(arr.to_host::<bool>()?.first() == Some(&false)),
        DType::Complex64 => {
            Ok(arr.to_host::<num_complex::Complex32>()?.first()
                == Some(&num_complex::Complex32::new(0.0, 0.0)))
        }
        DType::Complex128 => {
            Ok(arr.to_host::<num_complex::Complex64>()?.first()
                == Some(&num_complex::Complex64::new(0.0, 0.0)))
        }
        _ => Ok(false),
    }
}

fn padding_param_value(padding: &[(isize, isize)]) -> CoreIrValue {
    Arc::new(crate::_src::tree_util::RustTreeTuple(
        padding
            .iter()
            .map(|&(low, high)| {
                Arc::new(crate::_src::tree_util::RustTreeTuple(vec![
                    Arc::new(BigInt::from(low)) as CoreIrValue,
                    Arc::new(BigInt::from(high)) as CoreIrValue,
                    Arc::new(BigInt::from(0)) as CoreIrValue,
                ])) as CoreIrValue
            })
            .collect(),
    )) as CoreIrValue
}

fn window_params(
    dimensions: &[usize],
    strides: &[usize],
    padding: &[(isize, isize)],
    base_dilation: &[usize],
    window_dilation: &[usize],
) -> JaxprParams {
    Arc::new(std::sync::RwLock::new(
        [
            ("window_dimensions".to_owned(), lax::usizes(dimensions)),
            ("window_strides".to_owned(), lax::usizes(strides)),
            ("base_dilation".to_owned(), lax::usizes(base_dilation)),
            ("window_dilation".to_owned(), lax::usizes(window_dilation)),
            ("padding".to_owned(), padding_param_value(padding)),
        ]
        .into_iter()
        .collect(),
    ))
}

fn apply_window_primitive(
    primitive: &PrimitiveRef,
    operand: &CoreIrValue,
    window_dimensions: &[usize],
    window_strides: &[usize],
    padding: &[(isize, isize)],
    base_dilation: Option<&[usize]>,
    window_dilation: Option<&[usize]>,
) -> Result<CoreIrValue, CoreIrError> {
    let rank = window_dimensions.len();
    let base_dilation = base_dilation.map(<[usize]>::to_vec).unwrap_or_else(|| vec![1; rank]);
    let window_dilation = window_dilation
        .map(<[usize]>::to_vec)
        .unwrap_or_else(|| vec![1; rank]);
    let params = window_params(
        window_dimensions,
        window_strides,
        padding,
        &base_dilation,
        &window_dilation,
    );
    Ok(crate::_src::numpy::lax_numpy::apply(
        primitive,
        &[operand.clone()],
        params,
    )?)
}

/// Source `_reduce_window_sum`.
pub fn reduce_window_sum(
    operand: &CoreIrValue,
    window_dimensions: &[usize],
    window_strides: &[usize],
    padding: &[(isize, isize)],
    base_dilation: Option<&[usize]>,
    window_dilation: Option<&[usize]>,
) -> Result<CoreIrValue, CoreIrError> {
    apply_window_primitive(
        reduce_window_sum_p(),
        operand,
        window_dimensions,
        window_strides,
        padding,
        base_dilation,
        window_dilation,
    )
}

/// Source `_reduce_window_max`.
pub fn reduce_window_max(
    operand: &CoreIrValue,
    window_dimensions: &[usize],
    window_strides: &[usize],
    padding: &[(isize, isize)],
    base_dilation: Option<&[usize]>,
    window_dilation: Option<&[usize]>,
) -> Result<CoreIrValue, CoreIrError> {
    apply_window_primitive(
        reduce_window_max_p(),
        operand,
        window_dimensions,
        window_strides,
        padding,
        base_dilation,
        window_dilation,
    )
}

/// Source `_reduce_window_min`.
pub fn reduce_window_min(
    operand: &CoreIrValue,
    window_dimensions: &[usize],
    window_strides: &[usize],
    padding: &[(isize, isize)],
    base_dilation: Option<&[usize]>,
    window_dilation: Option<&[usize]>,
) -> Result<CoreIrValue, CoreIrError> {
    apply_window_primitive(
        reduce_window_min_p(),
        operand,
        window_dimensions,
        window_strides,
        padding,
        base_dilation,
        window_dilation,
    )
}

/// The reduction callable of a windowed reduction.
///
/// The source compares the callable's identity against `lax.add`, `lax.max`
/// and `lax.min` to select a monoid fast path; the port represents that choice
/// explicitly and keeps the generic jaxpr form for every other reducer.
pub enum ReduceComputation {
    /// `lax.add`.
    Add,
    /// `lax.max`.
    Max,
    /// `lax.min`.
    Min,
    /// An arbitrary reducer jaxpr.
    Generic(Jaxpr),
}

fn resolve_padding(
    operands: &[CoreIrValue],
    window_dimensions: &[usize],
    window_strides: Option<&[usize]>,
    padding: &PaddingSpec<'_>,
    window_dilation: Option<&[usize]>,
) -> Result<Vec<(isize, isize)>, CoreIrError> {
    Ok(match padding {
        PaddingSpec::Explicit(pairs) => pairs.to_vec(),
        PaddingSpec::Type(kind) => {
            let operand_shape = crate::_src::numpy::lax_numpy::shape(&operands[0])?;
            let dilated_window = match window_dilation {
                None => window_dimensions.to_vec(),
                Some(dilation) => dilate_shape(window_dimensions, dilation)?,
            };
            let pads = lax::padtype_to_pads(
                &bigints(&operand_shape),
                &bigints(&dilated_window),
                &bigints(window_strides.unwrap_or(&[])),
                *kind,
            )
            .map_err(CoreIrError::Source)?;
            pads.into_iter()
                .map(|(low, high)| {
                    (
                        low.to_string().parse::<isize>().unwrap_or(0),
                        high.to_string().parse::<isize>().unwrap_or(0),
                    )
                })
                .collect()
        }
    })
}

/// Cached scalar reducer `Jaxpr` for built-in binary reducers (`lax.add`/`max`/`min`).
/// Keeping each `CoreIrValue` alive in a static map gives `param_fingerprint`'s pointer
/// identity a stable address across calls instead of aliasing freed allocations.
fn monoid_reducer_jaxpr(
    name: &'static str,
    op: fn(&CoreIrValue, &CoreIrValue) -> Result<CoreIrValue, CoreIrError>,
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    static CACHE: LazyLock<
        std::sync::RwLock<std::collections::HashMap<(&'static str, DType), CoreIrValue>>,
    > = LazyLock::new(Default::default);
    if let Some(cached) = CACHE
        .read()
        .expect("monoid reducer jaxpr cache lock poisoned")
        .get(&(name, dtype))
    {
        return Ok(Arc::clone(cached));
    }
    let scalar = ShapedArray::new(Vec::new(), dtype, false);
    let jaxpr = crate::_src::api::make_jaxpr(
        |args| Ok(vec![op(&args[0], &args[1])?]),
        &[scalar.clone(), scalar],
    )?;
    let value: CoreIrValue = Arc::new(jaxpr);
    let mut cache = CACHE
        .write()
        .expect("monoid reducer jaxpr cache lock poisoned");
    Ok(Arc::clone(cache.entry((name, dtype)).or_insert(value)))
}

fn fmt_dtype_list(dtypes: &[DType]) -> String {
    let items: Vec<String> = dtypes
        .iter()
        .map(|&d| format!("dtype('{}')", super::utils::dtype_to_string(d)))
        .collect();
    format!("[{}]", items.join(", "))
}

/// Source `_reduce_window`.
#[allow(clippy::too_many_arguments)]
pub fn reduce_window(
    operands: &[CoreIrValue],
    init_values: &[CoreIrValue],
    computation: &ReduceComputation,
    window_dimensions: &[usize],
    window_strides: Option<&[usize]>,
    padding: &PaddingSpec<'_>,
    base_dilation: Option<&[usize]>,
    window_dilation: Option<&[usize]>,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    if operands.len() != init_values.len() {
        return Err(value_error(format!(
            "Must have same total number of operands as init_values: {} vs. {}",
            operands.len(),
            init_values.len()
        )));
    }
    if operands.is_empty() {
        return Err(value_error("reduce_window must have at least one operand."));
    }
    let resolved_padding = resolve_padding(
        operands,
        window_dimensions,
        window_strides,
        padding,
        window_dilation,
    )?;
    let rank = window_dimensions.len();
    let window_strides = window_strides
        .map(<[usize]>::to_vec)
        .unwrap_or_else(|| vec![1; rank]);
    let base_dilation = base_dilation
        .map(<[usize]>::to_vec)
        .unwrap_or_else(|| vec![1; rank]);
    let window_dilation = window_dilation
        .map(<[usize]>::to_vec)
        .unwrap_or_else(|| vec![1; rank]);

    let monoid = if operands.len() == 1
        && crate::_src::numpy::lax_numpy::shape(&init_values[0])
            .map(|shape| shape.is_empty())
            .unwrap_or(false)
    {
        match computation {
            ReduceComputation::Add => {
                if is_zero_value(&init_values[0])? {
                    Some(reduce_window_sum_p())
                } else {
                    None
                }
            }
            ReduceComputation::Max => {
                if is_identity_value(&init_values[0], true)? {
                    Some(reduce_window_max_p())
                } else {
                    None
                }
            }
            ReduceComputation::Min => {
                if is_identity_value(&init_values[0], false)? {
                    Some(reduce_window_min_p())
                } else {
                    None
                }
            }
            ReduceComputation::Generic(_) => None,
        }
    } else {
        None
    };
    if let Some(primitive) = monoid {
        let out = apply_window_primitive(
            primitive,
            &operands[0],
            window_dimensions,
            &window_strides,
            &resolved_padding,
            Some(&base_dilation),
            Some(&window_dilation),
        )?;
        return Ok(vec![out]);
    }

    let operand_dtypes = operands
        .iter()
        .map(dtype_of)
        .collect::<Result<Vec<_>, _>>()?;
    let init_dtypes = init_values
        .iter()
        .map(dtype_of)
        .collect::<Result<Vec<_>, _>>()?;
    if operand_dtypes != init_dtypes {
        return Err(type_error(format!(
            "reduce_window got inconsistent dtypes for operands and init_values: \
             got operand dtypes {} and init_value dtypes {}.",
            fmt_dtype_list(&operand_dtypes),
            fmt_dtype_list(&init_dtypes)
        )));
    }
    let init_shapes = init_values
        .iter()
        .map(crate::_src::numpy::lax_numpy::shape)
        .collect::<Result<Vec<_>, _>>()?;
    if init_shapes.iter().any(|shape| !shape.is_empty()) {
        let shapes: Vec<String> = init_shapes.iter().map(|s| python_tuple(s)).collect();
        return Err(type_error(format!(
            "reduce_window expected init_values to be scalars but init_values have shapes [{}].",
            shapes.join(", ")
        )));
    }

    let jaxpr_value: CoreIrValue = match computation {
        ReduceComputation::Generic(jaxpr) => Arc::new(jaxpr.clone()),
        ReduceComputation::Add | ReduceComputation::Max | ReduceComputation::Min
            if operands.len() != 1 =>
        {
            return Err(type_error(
                "reduce_window built-in binary reducer expects a single operand",
            ));
        }
        ReduceComputation::Add => monoid_reducer_jaxpr("add", lax::add, init_dtypes[0])?,
        ReduceComputation::Max => monoid_reducer_jaxpr("max", lax::max, init_dtypes[0])?,
        ReduceComputation::Min => monoid_reducer_jaxpr("min", lax::min, init_dtypes[0])?,
    };
    let params = window_params(
        window_dimensions,
        &window_strides,
        &resolved_padding,
        &base_dilation,
        &window_dilation,
    );
    params
        .write()
        .expect("JaxprParams lock poisoned")
        .insert("jaxpr".to_owned(), jaxpr_value);
    let mut args = Vec::with_capacity(operands.len() + init_values.len());
    args.extend(operands.iter().cloned());
    args.extend(init_values.iter().cloned());
    crate::_src::numpy::lax_numpy::apply_multi(lax::reduce_window_p(), &args, params)
}

/// Source `_reduce_window_batch_rule`: insert the mapped batch axis as a
/// window dimension of size one, then bind with the shifted parameters.
fn reduce_window_batch_rule(
    primitive: &PrimitiveRef,
    parent: Option<&CoreIrValue>,
    values: &[CoreIrValue],
    dims: &[BatchDim],
    params: &JaxprParams,
    provider: &dyn batching::BatchProvider,
) -> Result<(CoreIrValue, Vec<BatchDim>), CoreIrError> {
    if values.len() != 1 || dims.len() != 1 {
        return Err(type_error("windowed reduction batching expects one operand"));
    }
    let mut dimensions = read_vec(params, "window_dimensions").map_err(CoreIrError::Source)?;
    let mut strides = read_vec(params, "window_strides").map_err(CoreIrError::Source)?;
    let mut padding = read_padding(params).map_err(CoreIrError::Source)?;
    let mut base_dilation =
        read_dilation(params, "base_dilation", dimensions.len()).map_err(CoreIrError::Source)?;
    let mut window_dilation =
        read_dilation(params, "window_dilation", dimensions.len()).map_err(CoreIrError::Source)?;
    if let BatchDim::Axis(axis) = dims[0] {
        dimensions.insert(axis, 1);
        strides.insert(axis, 1);
        padding.insert(axis, (0, 0));
        base_dilation.insert(axis, 1);
        window_dilation.insert(axis, 1);
    }
    let params = window_params(
        &dimensions,
        &strides,
        &padding,
        &base_dilation,
        &window_dilation,
    );
    let out =
        batching::bind_batch_primitive_with_parent(parent, primitive, values, &params, provider)?;
    Ok((out, vec![dims[0].clone()]))
}

fn install_window_batcher(primitive: &Primitive, primitive_ref: PrimitiveRef) {
    batching::register_primitive_batcher(
        primitive,
        Arc::new(move |parent, values, dims, params, provider| {
            reduce_window_batch_rule(&primitive_ref, parent, values, dims, params, provider)
        }),
    );
}

/// Source `_reduce_window_sum_transpose_rule`, registered through
/// `ad.deflinear2`.
fn install_sum_rules(primitive: &Primitive) {
    ad::deflinear2(
        primitive,
        Arc::new(|cotangent, primals, params, _provider| {
            let operand = primals.first().ok_or_else(|| {
                type_error("reduce_window_sum transpose requires the operand")
            })?;
            let operand_shape =
                if let Some(undefined) = (&**operand as &dyn std::any::Any)
                    .downcast_ref::<ad::UndefinedPrimal>()
                {
                    undefined
                        .aval
                        .comparison()
                        .map(|comparison| usize_shape(&comparison.shape))
                        .ok_or_else(|| type_error("expected a shaped operand"))?
                } else {
                    crate::_src::numpy::lax_numpy::shape(operand)?
                };
            let window_dimensions =
                read_vec(params, "window_dimensions").map_err(CoreIrError::Source)?;
            let window_strides =
                read_vec(params, "window_strides").map_err(CoreIrError::Source)?;
            let padding = read_padding(params).map_err(CoreIrError::Source)?;
            let base_dilation = read_dilation(params, "base_dilation", window_dimensions.len())
                .map_err(CoreIrError::Source)?;
            let window_dilation = read_dilation(params, "window_dilation", window_dimensions.len())
                .map_err(CoreIrError::Source)?;
            let cotangent_shape = crate::_src::numpy::lax_numpy::shape(&cotangent)?;
            let pads = conv_vjp_lhs_padding(
                &operand_shape,
                &window_dimensions,
                &window_strides,
                &cotangent_shape,
                &padding,
                &base_dilation,
                &window_dilation,
            );
            let ones = vec![1usize; operand_shape.len()];
            let padding_config: Vec<(isize, isize, isize)> = pads
                .iter()
                .zip(window_strides.iter())
                .map(|(&(low, high), &stride)| (low, high, stride as isize - 1))
                .collect();
            let zero = crate::_src::numpy::array_creation::zeros(&[], dtype_of(&cotangent)?)?;
            let pad_cotangent = lax::pad(&cotangent, &zero, &padding_config)?;
            let result = reduce_window_sum(
                &pad_cotangent,
                &window_dimensions,
                &base_dilation,
                &vec![(0isize, 0isize); operand_shape.len()],
                Some(&ones),
                Some(&window_dilation),
            )?;
            Ok(vec![Some(result)])
        }),
    );
}


