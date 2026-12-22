//! Port of `jax/_src/pallas/primitives.py`.
//!
//! Scope: the Pallas kernel primitives' type-level behavior —
//! `program_id`/`num_programs`/`multiple_of`, uninitialized values with the
//! dynamic-slice padding helpers, `load`/`swap` abstract evaluation, `dot`,
//! `reciprocal`, `debug_print` format validation, `run_scoped`/`get_global`
//! abstract evaluation, device-id canonicalization and the semaphore/delay
//! effects.
//!
//! Provider boundaries kept explicit (matching the state layer's boundaries):
//! - value-level `load`/`swap`/`store`, the discharge rules and the semaphore
//!   primitives need the tracing context, value-level ref transforms
//!   (`Transform::transform_array`) and native lowerings, which are not
//!   translated; the abstract rules and effect types are ported.
//! - `debug_print` reports the unported backend debugging hooks.

use std::any::Any;
use std::sync::{Arc, LazyLock};

use num_bigint::BigInt;

use crate::_src::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, JaxprParams, Primitive, PrimitiveRef, ShapedArray,
    SourceError, SourceErrorClass,
};
use crate::_src::dtypes::{self, DType, DTypeKind, DtypeConfig};
use crate::_src::effects::{self, Effect, EffectValue, IntoEffectValue};
use crate::_src::host_array::{HostArray, Num, nums_to_storage};
use crate::_src::state::types::{ReadEffect, Transform, WriteEffect};

use super::core::{GridMappingDim, current_grid_env};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn overflow_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, message))
}

fn type_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::TypeError, message)
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::NotImplementedError, message))
}

fn int32_scalar() -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(Vec::new(), DType::Int32, false))
}

// ---------------------------------------------------------------------------
// program_id / num_programs / multiple_of
// ---------------------------------------------------------------------------

/// Source `program_id_p`.
pub fn program_id_p() -> &'static PrimitiveRef {
    static PROGRAM_ID_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("program_id");
        crate::_src::lax::lax::register_param_abstract_eval(&primitive, |avals, _params| {
            if !avals.is_empty() {
                return Err(type_error("program_id takes no operands"));
            }
            Ok(int32_scalar())
        });
        PrimitiveRef::new(primitive)
    });
    &PROGRAM_ID_P
}

/// `pl.program_id`: the kernel's position along `axis`.
///
/// The source consults the local grid env (returning the concrete index) and
/// then the grid frame to validate the axis. Outside a grid env the value is
/// only known natively, which the port reports.
pub fn program_id(axis: usize) -> Result<CoreIrValue, CoreIrError> {
    if let Some(env) = current_grid_env() {
        let grid_axis = env
            .get(axis)
            .ok_or_else(|| value_error(format!("Axis {axis} is out of bounds for grid env")))?;
        return Ok(grid_axis.index().clone());
    }
    let frame = super::core::axis_frame()?;
    let _ = frame.size(axis)?;
    Err(not_implemented(
        "program_id outside a local grid env needs the native backend",
    ))
}

/// Source `num_programs_p`.
pub fn num_programs_p() -> &'static PrimitiveRef {
    static NUM_PROGRAMS_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("num_programs");
        crate::_src::lax::lax::register_param_abstract_eval(&primitive, |avals, _params| {
            if !avals.is_empty() {
                return Err(type_error("num_programs takes no operands"));
            }
            Ok(int32_scalar())
        });
        PrimitiveRef::new(primitive)
    });
    &NUM_PROGRAMS_P
}

/// Result of [`num_programs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumPrograms {
    /// A statically known grid size.
    Static(usize),
    /// `dynamic_grid_dim`: known only at run time.
    Dynamic,
}

/// Source `num_programs`: the grid size along `axis`.
pub fn num_programs(axis: usize) -> Result<NumPrograms, CoreIrError> {
    if let Some(env) = current_grid_env() {
        let grid_axis = env
            .get(axis)
            .ok_or_else(|| value_error(format!("Axis {axis} is out of bounds for grid env")))?;
        return Ok(NumPrograms::Static(grid_axis.size()));
    }
    let frame = super::core::axis_frame()?;
    match frame.size(axis)? {
        GridMappingDim::Static(size) => Ok(NumPrograms::Static(size)),
        GridMappingDim::Dynamic(_) => Ok(NumPrograms::Dynamic),
    }
}

/// Source `multiple_of_p`.
pub fn multiple_of_p() -> &'static PrimitiveRef {
    static MULTIPLE_OF_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("multiple_of");
        crate::_src::lax::lax::register_param_abstract_eval(&primitive, |avals, _params| {
            avals
                .first()
                .map(|aval| (*aval).clone())
                .ok_or_else(|| type_error("multiple_of requires one operand"))
        });
        PrimitiveRef::new(primitive)
    });
    &MULTIPLE_OF_P
}

/// `pl.multiple_of`: a compiler hint; the eager value is unchanged
/// (source `multiple_of_p.def_impl` is the identity).
pub fn multiple_of(operand: &CoreIrValue, _values: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    Ok(operand.clone())
}

// ---------------------------------------------------------------------------
// Uninitialized values and dynamic-slice padding
// ---------------------------------------------------------------------------

fn full(shape: &[usize], value: Num, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    let size = shape
        .iter()
        .try_fold(1usize, |size, &dim| size.checked_mul(dim))
        .ok_or_else(|| overflow_error("uninitialized value shape exceeds usize"))?;
    let storage = nums_to_storage(&vec![value; size], dtype);
    let array = HostArray::from_storage(shape.to_vec(), storage).map_err(|error| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            error.to_string(),
        ))
    })?;
    Ok(Arc::new(array) as CoreIrValue)
}

/// Source `uninitialized_value`: NaN for floats, zero for the semaphore
/// interpret dtype, the dtype minimum for integers and `False` for booleans.
pub fn uninitialized_value(shape: &[usize], dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    if dtypes::isdtype(dtype, DTypeKind::RealFloating) {
        return full(shape, Num::F(f64::NAN), dtype);
    }
    if dtype == super::core::SEMAPHORE_INTERPRET_DTYPE {
        return full(shape, Num::I(0), dtype);
    }
    if dtypes::isdtype(dtype, DTypeKind::Integral) {
        let minimum: i128 = match dtype {
            DType::Int8 => i8::MIN as i128,
            DType::Int16 => i16::MIN as i128,
            DType::Int32 => i32::MIN as i128,
            DType::Int64 => i64::MIN as i128,
            _ => 0,
        };
        return full(shape, Num::I(minimum), dtype);
    }
    if dtype == DType::Bool {
        return full(shape, Num::I(0), dtype);
    }
    Err(not_implemented(format!(
        "uninitialized_value has no value for dtype {}",
        crate::_src::lax::utils::dtype_to_string(dtype)
    )))
}

fn host_dtype(value: &CoreIrValue) -> Result<DType, CoreIrError> {
    crate::_src::lax::eval::value_as_host_array(value).map(|array| array.dtype())
}

/// Source `_pad_values_to_avoid_dynamic_slice_oob_shift`.
///
/// Pads each dimension with `slice_size` trailing uninitialized values so a
/// `dynamic_slice` starting inside the array never overruns.
pub fn pad_values_to_avoid_dynamic_slice_oob_shift(
    value: &CoreIrValue,
    slice_sizes: &[usize],
    unpad: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let dtype = host_dtype(value)?;
    let mut padding_config: Vec<(isize, isize, isize)> = slice_sizes
        .iter()
        .map(|&size| {
            isize::try_from(size)
                .map(|size| (0, size, 0))
                .map_err(|_| overflow_error("dynamic-slice padding exceeds isize"))
        })
        .collect::<Result<_, _>>()?;
    if unpad {
        padding_config = padding_config
            .into_iter()
            .map(|(low, high, interior)| (-low, -high, -interior))
            .collect();
    }
    let padding_value = uninitialized_value(&[], dtype)?;
    crate::_src::lax::lax::pad(value, &padding_value, &padding_config)
}

/// Source `_unpad_values_to_avoid_dynamic_slice_oob_shift`.
pub fn unpad_values_to_avoid_dynamic_slice_oob_shift(
    value: &CoreIrValue,
    slice_sizes: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    pad_values_to_avoid_dynamic_slice_oob_shift(value, slice_sizes, true)
}

// ---------------------------------------------------------------------------
// load / swap abstract evaluation
// ---------------------------------------------------------------------------

/// The static ref transforms of a `load`/`swap` application.
#[derive(Clone)]
pub struct TransformsParam(pub Vec<Arc<dyn Transform>>);

impl std::fmt::Debug for TransformsParam {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "TransformsParam({})", self.0.len())
    }
}

fn transforms_from_params(params: &JaxprParams) -> Result<TransformsParam, SourceError> {
    params
        .read()
        .expect("JaxprParams lock poisoned")
        .get("transforms")
        .and_then(|value| {
            (&**value as &dyn Any)
                .downcast_ref::<TransformsParam>()
                .cloned()
        })
        .ok_or_else(|| type_error("load/swap require a transforms parameter"))
}

/// The `TransformedRef` type after applying the static transforms.
pub fn transformed_ref_aval(
    ref_aval: &AbstractValueRef,
    transforms: &[Arc<dyn Transform>],
) -> Result<AbstractValueRef, CoreIrError> {
    let mut aval = ref_aval.clone();
    for transform in transforms {
        aval = transform.transform_type(&aval)?;
    }
    Ok(aval)
}

fn shaped_parts(aval: &AbstractValueRef) -> Result<(Vec<BigInt>, DType), SourceError> {
    aval.comparison()
        .map(|comparison| (comparison.shape, comparison.dtype))
        .ok_or_else(|| type_error("expected a shaped aval"))
}

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => SourceError::new(SourceErrorClass::TypeError, other.to_string()),
    }
}

fn shapes_broadcast(left: &[BigInt], right: &[BigInt]) -> bool {
    let rank = left.len().max(right.len());
    for offset in 0..rank {
        let left_dim = if offset < left.len() {
            left[left.len() - 1 - offset].clone()
        } else {
            BigInt::from(1)
        };
        let right_dim = if offset < right.len() {
            right[right.len() - 1 - offset].clone()
        } else {
            BigInt::from(1)
        };
        if left_dim != right_dim && left_dim != BigInt::from(1) && right_dim != BigInt::from(1) {
            return false;
        }
    }
    true
}

/// Validate the source `load` mask broadcast contract for concrete shapes.
pub fn validate_load_mask_shape(
    mask_shape: &[usize],
    load_shape: &[usize],
) -> Result<(), SourceError> {
    let mask: Vec<BigInt> = mask_shape.iter().map(|&dim| BigInt::from(dim)).collect();
    let load: Vec<BigInt> = load_shape.iter().map(|&dim| BigInt::from(dim)).collect();
    if mask != load && !shapes_broadcast(&mask, &load) {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!("Cannot broadcast mask shape {mask_shape:?} to load shape {load_shape:?}"),
        ));
    }
    Ok(())
}

/// Source `_load_abstract_eval`: the load result type, with the mask checked
/// against the transformed ref shape.
pub fn load_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let ref_aval = avals
        .first()
        .ok_or_else(|| type_error("load requires a ref operand"))?;
    let transforms = transforms_from_params(params)?;
    let transformed = transformed_ref_aval(ref_aval, &transforms.0).map_err(source_error)?;
    let (shape, dtype) = shaped_parts(&transformed)?;
    if let Some(mask_aval) = avals.get(1) {
        let (mask_shape, _) = shaped_parts(mask_aval)?;
        if mask_shape != shape && !shapes_broadcast(&mask_shape, &shape) {
            return Err(SourceError::new(SourceErrorClass::ValueError, format!(
                "Cannot broadcast mask shape {mask_shape:?} to load shape {shape:?}"
            )));
        }
    }
    Ok(AbstractValueRef::new(ShapedArray::new(shape, dtype, false)))
}

/// Source `load_p`.
pub fn load_p() -> &'static PrimitiveRef {
    static LOAD_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("masked_load");
        primitive.def_effectful_abstract_eval(Arc::new(|args, params| {
            let avals: Vec<AbstractValueRef> = args
                .iter()
                .map(crate::_src::lax::lax::value_as_aval)
                .collect::<Result<_, _>>()?;
            let refs: Vec<&AbstractValueRef> = avals.iter().collect();
            let output = load_abstract_eval(&refs, params).map_err(CoreIrError::Source)?;
            let mut effects = effects::Effects::new();
            effects.insert(ReadEffect::new(0).into_effect_value());
            Ok(Arc::new(crate::_src::core::JaxprTuple::new(vec![
                Arc::new(output) as CoreIrValue,
                Arc::new(effects) as CoreIrValue,
            ])) as CoreIrValue)
        }));
        PrimitiveRef::new(primitive)
    });
    &LOAD_P
}

/// Source `_swap_abstract_eval`: the swapped-out type, with shape/dtype checks
/// against the value operand.
pub fn swap_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    let ref_aval = avals
        .first()
        .ok_or_else(|| type_error("swap requires a ref operand"))?;
    let transforms = transforms_from_params(params)?;
    let transformed = transformed_ref_aval(ref_aval, &transforms.0).map_err(source_error)?;
    let (shape, dtype) = shaped_parts(&transformed)?;
    let value_aval = avals
        .get(1)
        .ok_or_else(|| type_error("swap requires a value operand"))?;
    let (value_shape, value_dtype) = shaped_parts(value_aval)?;
    if shape != value_shape {
        return Err(SourceError::new(SourceErrorClass::ValueError, format!(
            "Invalid shape for `swap`. Ref shape: {shape:?}. Value shape: {value_shape:?}. \
             Transforms: {}.",
            transforms.0.len()
        )));
    }
    if dtype != value_dtype {
        return Err(SourceError::new(SourceErrorClass::ValueError, format!(
            "Invalid dtype for `swap`. Ref dtype: {}. Value dtype: {}.",
            crate::_src::lax::utils::dtype_to_string(dtype),
            crate::_src::lax::utils::dtype_to_string(value_dtype)
        )));
    }
    Ok(AbstractValueRef::new(ShapedArray::new(shape, dtype, false)))
}

/// Source `swap_p`.
pub fn swap_p() -> &'static PrimitiveRef {
    static SWAP_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("masked_swap");
        primitive.def_effectful_abstract_eval(Arc::new(|args, params| {
            let avals: Vec<AbstractValueRef> = args
                .iter()
                .map(crate::_src::lax::lax::value_as_aval)
                .collect::<Result<_, _>>()?;
            let refs: Vec<&AbstractValueRef> = avals.iter().collect();
            let output = swap_abstract_eval(&refs, params).map_err(CoreIrError::Source)?;
            let mut effects = effects::Effects::new();
            effects.insert(WriteEffect::new(0).into_effect_value());
            Ok(Arc::new(crate::_src::core::JaxprTuple::new(vec![
                Arc::new(output) as CoreIrValue,
                Arc::new(effects) as CoreIrValue,
            ])) as CoreIrValue)
        }));
        PrimitiveRef::new(primitive)
    });
    &SWAP_P
}

/// Build the `transforms` primitive parameter.
pub fn transforms_param(transforms: Vec<Arc<dyn Transform>>) -> CoreIrValue {
    Arc::new(TransformsParam(transforms)) as CoreIrValue
}

// ---------------------------------------------------------------------------
// dot / reciprocal
// ---------------------------------------------------------------------------

/// Source `_handle_small`: int4 widens to int8, float8_e4m3b11fnuz to bf16.
pub fn handle_small(dtype: DType) -> DType {
    match dtype {
        DType::Int4 => DType::Int8,
        DType::Float8E4M3B11Fnuz => DType::Bfloat16,
        other => other,
    }
}

/// `pl.dot`: a 2-D dot product with optional transposes.
pub fn dot(
    a: &CoreIrValue,
    b: &CoreIrValue,
    trans_a: bool,
    trans_b: bool,
    allow_tf32: Option<bool>,
    precision: Option<&crate::_src::lax::lax::PrecisionLike>,
) -> Result<CoreIrValue, CoreIrError> {
    let a_dtype = host_dtype(a)?;
    let a_shape = crate::_src::lax::eval::value_as_host_array(a)
        .map_err(|error| error)?
        .shape()
        .to_vec();
    let b_dtype = host_dtype(b)?;
    let b_shape = crate::_src::lax::eval::value_as_host_array(b)
        .map_err(|error| error)?
        .shape()
        .to_vec();
    if a_shape.len() != 2 || b_shape.len() != 2 {
        return Err(value_error("`a` and `b` must be 2D arrays."));
    }
    let lhs_contract_dim = if trans_a { 0 } else { 1 };
    let rhs_contract_dim = usize::from(trans_b);
    let precision = match (allow_tf32, precision) {
        (Some(_), Some(_)) => {
            return Err(value_error(
                "Only one of allow_tf32 and precision can be specified",
            ))
        }
        (Some(allow), None) => Some(crate::_src::lax::lax::PrecisionLike::Single(if allow {
            crate::_src::lax::lax::Precision::High
        } else {
            crate::_src::lax::lax::Precision::Highest
        })),
        (None, precision) => precision.cloned(),
    };
    crate::_src::lax::lax::canonicalize_precision(precision.as_ref())
        .map_err(CoreIrError::Source)?;
    let promoted = dtypes::promote_types(
        &DtypeConfig::default(),
        dtypes::DTypeInput::Array(dtypes::ArrayDType::strong(handle_small(a_dtype))),
        dtypes::DTypeInput::Array(dtypes::ArrayDType::strong(handle_small(b_dtype))),
    )
    .map_err(|error| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            error.to_string(),
        ))
    })?;
    let out_dtype = if dtypes::isdtype(promoted, DTypeKind::Integral) {
        DType::Int32
    } else if promoted == DType::Float64 {
        DType::Float64
    } else {
        DType::Float32
    };
    let dimension_numbers = (
        (vec![lhs_contract_dim], vec![rhs_contract_dim]),
        (Vec::new(), Vec::new()),
    );
    let result = crate::_src::lax::lax::dot_general(a, b, &dimension_numbers)?;
    if host_dtype(&result)? == out_dtype {
        Ok(result)
    } else {
        crate::_src::lax::lax::convert_element_type(&result, out_dtype)
    }
}

/// Source `reciprocal_p`.
pub fn reciprocal_p() -> &'static PrimitiveRef {
    static RECIPROCAL_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("reciprocal");
        crate::_src::lax::lax::register_param_abstract_eval(&primitive, |avals, _params| {
            avals
                .first()
                .map(|aval| (*aval).clone())
                .ok_or_else(|| type_error("reciprocal requires one operand"))
        });
        PrimitiveRef::new(primitive)
    });
    &RECIPROCAL_P
}

/// `pl.reciprocal`: the reciprocal value (`approx`/`full_range` are lowering
/// precision options).
pub fn reciprocal(
    operand: &CoreIrValue,
    _approx: bool,
    _full_range: bool,
) -> Result<CoreIrValue, CoreIrError> {
    crate::_src::lax::lax::reciprocal(operand)
}

// ---------------------------------------------------------------------------
// debug_print
// ---------------------------------------------------------------------------

/// Source `debug_print`.
pub fn debug_print(fmt: &str, _args: &[CoreIrValue]) -> Result<(), CoreIrError> {
    let _ = fmt;
    Err(not_implemented(
        "pl.debug_print requires the backend debugging hooks, which are not translated",
    ))
}

/// Source `check_debug_print_format`: placeholders must be bare `{}`.
pub fn check_debug_print_format(fmt: &str, arg_count: usize) -> Result<(), CoreIrError> {
    let mut placeholders = 0usize;
    let mut chars = fmt.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '{' => {
                if chars.peek() == Some(&'{') {
                    chars.next();
                    continue;
                }
                placeholders += 1;
                let mut field = String::new();
                let mut spec_or_conversion = false;
                loop {
                    match chars.next() {
                        Some('}') => break,
                        Some(':') | Some('!') => spec_or_conversion = true,
                        Some(other) => field.push(other),
                        None => {
                            return Err(value_error("Single '{' encountered in format string"));
                        }
                    }
                }
                if spec_or_conversion {
                    return Err(value_error(
                        "The format string should not contain any format specs or conversions",
                    ));
                }
                if !field.is_empty() {
                    return Err(value_error(
                        "The format string should not reference arguments by position or name",
                    ));
                }
            }
            '}' => {
                if chars.peek() == Some(&'}') {
                    chars.next();
                } else {
                    return Err(value_error("Single '}' encountered in format string"));
                }
            }
            _ => {}
        }
    }
    if arg_count != placeholders {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "The format string expects {placeholders} argument{}, but got {arg_count}",
                if placeholders == 1 { "" } else { "s" }
            ),
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// run_scoped
// ---------------------------------------------------------------------------

fn read_jaxpr(params: &JaxprParams) -> Result<crate::_src::core::Jaxpr, CoreIrError> {
    params
        .read()
        .expect("JaxprParams lock poisoned")
        .get("jaxpr")
        .and_then(|value| {
            (&**value as &dyn Any)
                .downcast_ref::<crate::_src::core::Jaxpr>()
                .cloned()
        })
        .ok_or_else(|| value_error("run_scoped requires a jaxpr parameter"))
}

/// Source `_run_scoped_abstract_eval`: the scoped jaxpr's outputs.
pub fn run_scoped_abstract_eval(
    _avals: &[&AbstractValueRef],
    params: &JaxprParams,
) -> Result<Vec<AbstractValueRef>, SourceError> {
    let jaxpr = read_jaxpr(params).map_err(source_error)?;
    Ok(jaxpr
        .outvars()
        .read()
        .expect("jaxpr outvars lock poisoned")
        .iter()
        .map(|atom| atom.aval())
        .collect())
}

/// Source `run_scoped_p`.
pub fn run_scoped_p() -> &'static PrimitiveRef {
    static RUN_SCOPED_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("run_scoped");
        primitive.set_multiple_results(true);
        let rule = Arc::new(
            |args: &[CoreIrValue], params: &JaxprParams| -> Result<CoreIrValue, CoreIrError> {
                let mut avals = Vec::with_capacity(args.len());
                for arg in args {
                    avals.push(crate::_src::lax::lax::value_as_aval(arg)?);
                }
                let refs: Vec<&AbstractValueRef> = avals.iter().collect();
                let outs = run_scoped_abstract_eval(&refs, params).map_err(CoreIrError::Source)?;
                let items: Vec<crate::_src::tree_util::RustTreeValue> = outs
                    .into_iter()
                    .map(|aval| Arc::new(aval) as crate::_src::tree_util::RustTreeValue)
                    .collect();
                Ok(Arc::new(crate::_src::tree_util::RustTreeTuple(items)) as CoreIrValue)
            },
        );
        primitive.def_abstract_eval(rule);
        PrimitiveRef::new(primitive)
    });
    &RUN_SCOPED_P
}

/// Source `run_scoped`: the `collective_axes` parameter as stored on the
/// primitive.
pub fn collective_axes_param(axes: &[String]) -> CoreIrValue {
    Arc::new(crate::_src::tree_util::RustTreeTuple(
        axes.iter()
            .map(|axis| Arc::new(axis.clone()) as CoreIrValue)
            .collect(),
    )) as CoreIrValue
}

// ---------------------------------------------------------------------------
// get_global
// ---------------------------------------------------------------------------

/// Source `_get_global_abstract_eval`: the scratch buffer's array type.
pub fn get_global_abstract_eval(
    what: &super::core::ScratchShape,
) -> Result<AbstractValueRef, CoreIrError> {
    match what {
        super::core::ScratchShape::Aval(aval) => Ok(aval.clone()),
        super::core::ScratchShape::MemorySpace(space, shape, dtype) => {
            space.array(shape, *dtype).get_array_aval()
        }
        super::core::ScratchShape::BlockSpec(_) => Err(CoreIrError::Source(type_error(
            "get_global does not accept a BlockSpec scratch shape",
        ))),
    }
}

/// Source `get_global_p`.
pub fn get_global_p() -> &'static PrimitiveRef {
    static GET_GLOBAL_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("get_global");
        crate::_src::lax::lax::register_param_abstract_eval(&primitive, |avals, params| {
            if !avals.is_empty() {
                return Err(type_error("get_global takes no operands"));
            }
            let what = params
                .read()
                .expect("JaxprParams lock poisoned")
                .get("what")
                .and_then(|value| {
                    (&**value as &dyn Any)
                        .downcast_ref::<super::core::ScratchShape>()
                        .cloned()
                })
                .ok_or_else(|| type_error("get_global requires a scratch shape"))?;
            get_global_abstract_eval(&what).map_err(source_error)
        });
        PrimitiveRef::new(primitive)
    });
    &GET_GLOBAL_P
}

// ---------------------------------------------------------------------------
// Effects, device ids, semaphore checks and delay
// ---------------------------------------------------------------------------

/// Source `SemaphoreEffect`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SemaphoreEffect;

impl Effect for SemaphoreEffect {}

/// Source `sem_effect`.
pub fn sem_effect() -> EffectValue {
    static SEM_EFFECT: LazyLock<EffectValue> = LazyLock::new(|| EffectValue::new(SemaphoreEffect));
    SEM_EFFECT.clone()
}

/// Source `DelayEffect`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DelayEffect;

impl Effect for DelayEffect {}

/// Source `delay_effect`.
pub fn delay_effect() -> EffectValue {
    static DELAY_EFFECT: LazyLock<EffectValue> = LazyLock::new(|| EffectValue::new(DelayEffect));
    DELAY_EFFECT.clone()
}

/// Source `DeviceIdType`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceIdType {
    /// A logical device id.
    Logical,
    /// A physical device id.
    Physical,
    /// A mesh mapping from axis names to ids.
    Mesh(Vec<(String, usize)>),
}

/// Source `DeviceId`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceId {
    /// The device id type.
    pub id_type: DeviceIdType,
    /// The id value.
    pub id: usize,
}

/// Source `canonicalize_device_id`.
pub fn canonicalize_device_id(device_id: DeviceId) -> Result<DeviceId, CoreIrError> {
    Ok(device_id)
}

/// Source `check_sem_avals`: a semaphore ref must be scalar or 1-D.
pub fn check_sem_avals(ref_aval: &AbstractValueRef) -> Result<(), CoreIrError> {
    let comparison = ref_aval
        .comparison()
        .ok_or_else(|| value_error("Semaphore ref must have a shaped aval"))?;
    if comparison.dtype != super::core::SEMAPHORE_INTERPRET_DTYPE {
        return Err(value_error(format!(
            "Semaphore ref must use the interpreted semaphore dtype {}, got {}.",
            super::core::SEMAPHORE_INTERPRET_DTYPE,
            comparison.dtype
        )));
    }
    if comparison.shape.len() > 1 {
        return Err(value_error(format!(
            "Semaphore should be a scalar ref or contain a single dimension, got shape {:?}.",
            comparison.shape
        )));
    }
    Ok(())
}

/// Source `_transform_semaphore`: validate the semaphore ref and apply the
/// static transforms.
pub fn transform_semaphore(
    ref_aval: &AbstractValueRef,
    transforms: &[Arc<dyn Transform>],
) -> Result<AbstractValueRef, CoreIrError> {
    check_sem_avals(ref_aval)?;
    transformed_ref_aval(ref_aval, transforms)
}

/// Source `_delay_abstract_eval`: `delay` takes a scalar nanos operand.
pub fn delay_abstract_eval(nanos: &AbstractValueRef) -> Result<AbstractValueRef, SourceError> {
    let comparison = nanos
        .comparison()
        .ok_or_else(|| type_error("delay requires a shaped operand"))?;
    if !comparison.shape.is_empty() {
        return Err(type_error("delay requires a scalar operand"));
    }
    Ok((*nanos).clone())
}

/// `pl.delay_p` effects: the delay effect.
pub fn delay_effects() -> effects::Effects {
    let mut effects = effects::Effects::new();
    effects.insert(delay_effect());
    effects
}




/// Source `_semaphore_read_abstract_eval`: reading a semaphore yields a
/// scalar `int32` value.
pub fn semaphore_read_abstract_eval() -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(Vec::new(), DType::Int32, false))
}

/// Source `_semaphore_signal_abstract_eval` value check.
pub fn check_semaphore_signal_value(dtype: DType) -> Result<(), CoreIrError> {
    if dtype != DType::Int32 {
        return Err(value_error(format!(
            "Must signal an int32 value, but got {dtype}"
        )));
    }
    Ok(())
}

/// Source `_semaphore_wait_abstract_eval` value check.
pub fn check_semaphore_wait_value(dtype: DType) -> Result<(), CoreIrError> {
    if dtype != DType::Int32 {
        return Err(value_error("Must wait an int32 value."));
    }
    Ok(())
}

/// Source `_semaphore_signal_abstract_eval` device-id checks.
pub fn check_semaphore_device_id(dtype: DType) -> Result<(), CoreIrError> {
    if dtype != DType::Int32 {
        return Err(value_error(format!(
            "`device_id`s must be an int32 value, but got {dtype}"
        )));
    }
    Ok(())
}

/// Source semaphore-signal abstract evaluation: validate the ref, increment,
/// and optional remote device ids before returning the semaphore effect.
pub fn semaphore_signal_abstract_eval(
    sem_aval: &AbstractValueRef,
    transforms: &[Arc<dyn Transform>],
    value_dtype: DType,
    device_id_dtypes: &[DType],
) -> Result<effects::Effects, SourceError> {
    let transformed = transformed_ref_aval(sem_aval, transforms).map_err(source_error)?;
    check_sem_avals(&transformed).map_err(source_error)?;
    check_semaphore_signal_value(value_dtype).map_err(source_error)?;
    for dtype in device_id_dtypes {
        check_semaphore_device_id(*dtype).map_err(source_error)?;
    }
    let mut result = effects::Effects::new();
    result.insert(sem_effect());
    if !device_id_dtypes.is_empty() {
        result.insert(super::core::comms_effect());
    }
    Ok(result)
}

/// Source semaphore-wait abstract evaluation: validate the ref and wait value
/// and return the semaphore effect.
pub fn semaphore_wait_abstract_eval(
    sem_aval: &AbstractValueRef,
    transforms: &[Arc<dyn Transform>],
    value_dtype: DType,
) -> Result<effects::Effects, SourceError> {
    let transformed = transformed_ref_aval(sem_aval, transforms).map_err(source_error)?;
    check_sem_avals(&transformed).map_err(source_error)?;
    check_semaphore_wait_value(value_dtype).map_err(source_error)?;
    let mut result = effects::Effects::new();
    result.insert(sem_effect());
    Ok(result)
}
