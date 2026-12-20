//! Port of `jax/_src/lax/parallel.py`: collective axis validation, the
//! all-reduce/all-to-all abstract-evaluation rules, the collective primitives
//! and the concrete `psum`/`pmean`/`pmax`/`pmin`/`pxor` entry points.
//!
//! Unported provider dependency: the source reads axis sizes and indices from
//! `core.get_axis_env()`/the mesh. This port has no concrete axis environment,
//! so `psum`/`pmean` take the axis-size map explicitly (`AxisSizes`) for the
//! source's concrete fast path, and named-axis collectives that need a mapped
//! context report that boundary instead of guessing the axis size. `axis_index`
//! and `pargmin`/`pargmax` need the per-device index and remain unimplemented.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock};

use num_bigint::BigInt;

use crate::_src::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, JaxprParams, Primitive, PrimitiveRef, ShapedArray,
    SourceError, SourceErrorClass,
};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, HostScalar};

use super::eval::value_as_host_array;
use super::lax;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn name_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::NameError, message))
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

fn dtype_of(value: &CoreIrValue) -> Result<DType, CoreIrError> {
    value_as_host_array(value).map(|array| array.dtype())
}

/// A collective axis name: a named mesh axis or a positional array axis.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum AxisName {
    /// A named mapped axis (`'i'`).
    Named(String),
    /// A positional axis (`0`), which reduces over array axes locally.
    Positional(usize),
}

impl AxisName {
    /// Named axis constructor.
    pub fn named(name: impl Into<String>) -> Self {
        Self::Named(name.into())
    }

    /// Whether this is a positional (integer) axis.
    pub fn is_positional(&self) -> bool {
        matches!(self, Self::Positional(_))
    }
}

impl std::fmt::Display for AxisName {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Named(name) => formatter.write_str(name),
            Self::Positional(axis) => write!(formatter, "{axis}"),
        }
    }
}

/// Axis sizes of the surrounding mapped context.
///
/// The source reads these from `core.get_axis_env()`; this port keeps them
/// explicit until the axis environment is translated.
#[derive(Clone, Debug, Default)]
pub struct AxisSizes {
    sizes: HashMap<String, usize>,
}

impl AxisSizes {
    /// Empty map.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one named axis size.
    pub fn with(mut self, name: impl Into<String>, size: usize) -> Self {
        self.sizes.insert(name.into(), size);
        self
    }

    /// Insert one named axis size.
    pub fn insert(&mut self, name: impl Into<String>, size: usize) {
        self.sizes.insert(name.into(), size);
    }

    /// Look up one named axis size.
    pub fn get(&self, name: &str) -> Option<usize> {
        self.sizes.get(name).copied()
    }
}

/// Source `_validate_reduce_axis_index_groups`: the groups must cover every
/// index exactly once.
pub fn validate_reduce_axis_index_groups(
    axis_index_groups: Option<&[Vec<usize>]>,
) -> Result<(), CoreIrError> {
    let Some(groups) = axis_index_groups else {
        return Ok(());
    };
    let axis_space: HashSet<usize> = (0..groups.iter().map(Vec::len).sum()).collect();
    let mut covered = HashSet::new();
    let mut duplicate = false;
    for group in groups {
        for &index in group {
            if !covered.insert(index) {
                duplicate = true;
            }
        }
    }
    if duplicate || covered != axis_space {
        return Err(value_error("axis_index_groups must cover all indices exactly once"));
    }
    Ok(())
}

/// Source `_canonicalize_axis_index_groups`.
pub fn canonicalize_axis_index_groups(
    axis_index_groups: Option<&[Vec<usize>]>,
) -> Option<Vec<Vec<usize>>> {
    axis_index_groups.map(|groups| groups.iter().map(|group| group.clone()).collect())
}

/// Source "axis_index_groups only supported for sums over just named axes" and
/// the group coverage check shared by `psum`/`pmax`/`pmin`.
pub fn validate_collective_axes(
    axes: &[AxisName],
    axis_index_groups: Option<&[Vec<usize>]>,
) -> Result<Option<Vec<Vec<usize>>>, CoreIrError> {
    if axis_index_groups.is_some() && axes.iter().any(AxisName::is_positional) {
        return Err(value_error(
            "axis_index_groups only supported for sums over just named axes",
        ));
    }
    validate_reduce_axis_index_groups(axis_index_groups)?;
    Ok(canonicalize_axis_index_groups(axis_index_groups))
}

fn axes_param(axes: &[AxisName]) -> CoreIrValue {
    Arc::new(crate::_src::tree_util::RustTreeTuple(
        axes.iter()
            .map(|axis| match axis {
                AxisName::Named(name) => Arc::new(name.clone()) as CoreIrValue,
                AxisName::Positional(axis) => Arc::new(BigInt::from(*axis)) as CoreIrValue,
            })
            .collect(),
    )) as CoreIrValue
}

fn groups_param(groups: Option<&[Vec<usize>]>) -> Option<CoreIrValue> {
    groups.map(|groups| {
        Arc::new(crate::_src::tree_util::RustTreeTuple(
            groups
                .iter()
                .map(|group| lax::usizes(group))
                .collect(),
        )) as CoreIrValue
    })
}

fn read_axes(params: &JaxprParams) -> Result<Vec<AxisName>, SourceError> {
    let value = params
        .read()
        .expect("JaxprParams lock poisoned")
        .get("axes")
        .cloned()
        .ok_or_else(|| SourceError::new(SourceErrorClass::TypeError, "collective requires axes"))?;
    let items = (&*value as &dyn std::any::Any)
        .downcast_ref::<crate::_src::tree_util::RustTreeTuple>()
        .ok_or_else(|| {
            SourceError::new(SourceErrorClass::TypeError, "collective axes must be a sequence")
        })?;
    let mut axes = Vec::with_capacity(items.0.len());
    for item in items.0.iter() {
        if let Some(name) = (&**item as &dyn std::any::Any).downcast_ref::<String>() {
            axes.push(AxisName::Named(name.clone()));
        } else if let Some(axis) = (&**item as &dyn std::any::Any).downcast_ref::<BigInt>() {
            axes.push(AxisName::Positional(
                axis.to_string().parse::<usize>().unwrap_or(0),
            ));
        } else {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "collective axis must be a name or an integer",
            ));
        }
    }
    Ok(axes)
}

fn read_groups(params: &JaxprParams) -> Result<Option<Vec<Vec<usize>>>, SourceError> {
    let Some(value) = params
        .read()
        .expect("JaxprParams lock poisoned")
        .get("axis_index_groups")
        .cloned()
    else {
        return Ok(None);
    };
    let items = (&*value as &dyn std::any::Any)
        .downcast_ref::<crate::_src::tree_util::RustTreeTuple>()
        .ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "axis_index_groups must be a sequence of sequences",
            )
        })?;
    let mut groups = Vec::with_capacity(items.0.len());
    for group in items.0.iter() {
        let group = (&**group as &dyn std::any::Any)
            .downcast_ref::<crate::_src::tree_util::RustTreeTuple>()
            .ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::TypeError,
                    "axis_index_groups must be a sequence of sequences",
                )
            })?;
        groups.push(
            group.0
                .iter()
                .filter_map(|item| {
                    (&**item as &dyn std::any::Any)
                        .downcast_ref::<BigInt>()
                        .and_then(|value| value.to_string().parse::<usize>().ok())
                })
                .collect(),
        );
    }
    Ok(Some(groups))
}

/// Source `_allreduce_effectful_abstract_eval` (effects are carried by the
/// primitive kind; the port returns the shaped output).
pub fn allreduce_abstract_eval(
    operand: &AbstractValueRef,
    axes: &[AxisName],
    axis_index_groups: Option<&[Vec<usize>]>,
) -> Result<AbstractValueRef, CoreIrError> {
    validate_collective_axes(axes, axis_index_groups)?;
    let comparison = operand.comparison().ok_or_else(|| {
        type_error("collective requires a shaped operand")
    })?;
    let pos_axes: Vec<BigInt> = axes
        .iter()
        .filter_map(|axis| match axis {
            AxisName::Positional(axis) => Some(BigInt::from(*axis)),
            AxisName::Named(_) => None,
        })
        .collect();
    let shape = lax::reduce_op_shape_rule(&comparison, &pos_axes).map_err(CoreIrError::Source)?;
    Ok(AbstractValueRef::new(ShapedArray::new(
        shape,
        comparison.dtype,
        comparison.weak_type,
    )))
}

/// Source `_pmin_pmax_abstract_eval`.
pub fn pmin_pmax_abstract_eval(
    _name: &str,
    operand: &AbstractValueRef,
    axes: &[AxisName],
    axis_index_groups: Option<&[Vec<usize>]>,
) -> Result<AbstractValueRef, CoreIrError> {
    allreduce_abstract_eval(operand, axes, axis_index_groups)
}

fn make_reduce_collective(
    name: &'static str,
    pmin_pmax: bool,
) -> PrimitiveRef {
    let primitive = Primitive::new(name);
    lax::register_param_abstract_eval(&primitive, move |avals, params| {
        let operand = avals.first().ok_or_else(|| {
            SourceError::new(SourceErrorClass::TypeError, format!("{name} requires one operand"))
        })?;
        let axes = read_axes(params)?;
        let groups = read_groups(params)?;
        let out = if pmin_pmax {
            pmin_pmax_abstract_eval(name, operand, &axes, groups.as_deref())
        } else {
            allreduce_abstract_eval(operand, &axes, groups.as_deref())
        }
        .map_err(|error| match error {
            CoreIrError::Source(error) => error,
            other => SourceError::new(SourceErrorClass::TypeError, other.to_string()),
        })?;
        Ok(out)
    });
    PrimitiveRef::new(primitive)
}

/// Source `psum_p`.
pub fn psum_p() -> &'static PrimitiveRef {
    static PSUM_P: LazyLock<PrimitiveRef> = LazyLock::new(|| make_reduce_collective("psum", false));
    &PSUM_P
}

/// Source `pmax_p`.
pub fn pmax_p() -> &'static PrimitiveRef {
    static PMAX_P: LazyLock<PrimitiveRef> = LazyLock::new(|| make_reduce_collective("pmax", true));
    &PMAX_P
}

/// Source `pmin_p`.
pub fn pmin_p() -> &'static PrimitiveRef {
    static PMIN_P: LazyLock<PrimitiveRef> = LazyLock::new(|| make_reduce_collective("pmin", true));
    &PMIN_P
}

/// Source `pxor_p`.
pub fn pxor_p() -> &'static PrimitiveRef {
    static PXOR_P: LazyLock<PrimitiveRef> = LazyLock::new(|| make_reduce_collective("pxor", true));
    &PXOR_P
}

fn const_like(example: &CoreIrValue, value: usize) -> Result<CoreIrValue, CoreIrError> {
    let dtype = dtype_of(example)?;
    let scalar = match dtype {
        DType::Float32 => HostScalar::F32(value as f32),
        DType::Float64 => HostScalar::F64(value as f64),
        DType::Complex64 | DType::Complex128 => {
            HostScalar::F64(value as f64)
        }
        DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64 => {
            HostScalar::U64(value as u64)
        }
        _ => HostScalar::I64(value as i64),
    };
    let array = HostArray::scalar(scalar)
        .and_then(|array| array.cast(dtype))
        .map_err(|error| {
            CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, error.to_string()))
        })?;
    Ok(Arc::new(array) as CoreIrValue)
}

fn bind_collective(
    primitive: &PrimitiveRef,
    operand: &CoreIrValue,
    axes: &[AxisName],
    groups: Option<&[Vec<usize>]>,
) -> Result<CoreIrValue, CoreIrError> {
    let mut entries = vec![("axes".to_owned(), axes_param(axes))];
    if let Some(groups) = groups_param(groups) {
        entries.push(("axis_index_groups".to_owned(), groups));
    }
    let params: JaxprParams = Arc::new(std::sync::RwLock::new(entries.into_iter().collect()));
    super::eval::eval_primitive_host(primitive, std::slice::from_ref(operand), params)?
        .into_iter()
        .next()
        .ok_or_else(|| value_error("collective produced no result"))
}

fn positional_axes(axes: &[AxisName]) -> Vec<usize> {
    axes.iter()
        .filter_map(|axis| match axis {
            AxisName::Positional(axis) => Some(*axis),
            AxisName::Named(_) => None,
        })
        .collect()
}

fn axis_size_of(
    axes: &[AxisName],
    groups: Option<&[Vec<usize>]>,
    axis_sizes: &AxisSizes,
    api_name: &str,
) -> Result<usize, CoreIrError> {
    if let Some(groups) = groups {
        return Ok(groups.first().map(Vec::len).unwrap_or(0));
    }
    let mut size = 1usize;
    for axis in axes {
        if let AxisName::Named(name) = axis {
            let axis_size = axis_sizes.get(name).ok_or_else(|| {
                name_error(format!(
                    "Found an unbound axis name: {name}. To fix this, please call {api_name} \
                     under `jax.shard_map`."
                ))
            })?;
            size *= axis_size;
        }
    }
    Ok(size)
}

/// `lax.psum`: all-reduce sum over the named/positional axes.
///
/// The source's concrete fast path multiplies the positionally reduced operand
/// by the total axis size; named axes require their sizes, which this port
/// takes from the explicit [`AxisSizes`] map.
pub fn psum(
    operand: &CoreIrValue,
    axes: &[AxisName],
    axis_index_groups: Option<&[Vec<usize>]>,
    axis_sizes: &AxisSizes,
) -> Result<CoreIrValue, CoreIrError> {
    let groups = validate_collective_axes(axes, axis_index_groups)?;
    if axes.is_empty() {
        return Ok(operand.clone());
    }
    // Inputs of boolean dtype are converted to integers before the reduction.
    let operand = if dtype_of(operand)? == DType::Bool {
        lax::convert_element_type(operand, DType::Int32)?
    } else {
        operand.clone()
    };
    let pos_axes = positional_axes(axes);
    let pos_reduced = if pos_axes.is_empty() {
        operand
    } else {
        lax::reduce_sum(&operand, &pos_axes)?
    };
    let size = axis_size_of(axes, groups.as_deref(), axis_sizes, "jax.lax.psum")?;
    let size_scalar = const_like(&pos_reduced, size)?;
    lax::mul(&size_scalar, &pos_reduced)
}

/// `lax.pmean`: `psum(axis) / axis_size`.
pub fn pmean(
    operand: &CoreIrValue,
    axes: &[AxisName],
    axis_index_groups: Option<&[Vec<usize>]>,
    axis_sizes: &AxisSizes,
) -> Result<CoreIrValue, CoreIrError> {
    let groups = validate_collective_axes(axes, axis_index_groups)?;
    let summed = psum(operand, axes, axis_index_groups, axis_sizes)?;
    let size = axis_size_of(axes, groups.as_deref(), axis_sizes, "jax.lax.pmean")?;
    let divisor = const_like(&summed, size)?;
    lax::div(&summed, &divisor)
}

fn chooser(
    primitive: &PrimitiveRef,
    reduce: fn(&CoreIrValue, &[usize]) -> Result<CoreIrValue, CoreIrError>,
    operand: &CoreIrValue,
    axes: &[AxisName],
    axis_index_groups: Option<&[Vec<usize>]>,
) -> Result<CoreIrValue, CoreIrError> {
    let groups = validate_collective_axes(axes, axis_index_groups)?;
    if axes.is_empty() {
        return Ok(operand.clone());
    }
    if groups.is_none() && axes.iter().all(AxisName::is_positional) {
        // Source `_allreduce_impl` reduces positional axes with the local
        // reducer instead of binding a collective.
        return reduce(operand, &positional_axes(axes));
    }
    bind_collective(primitive, operand, axes, groups.as_deref())
}

/// `lax.pmax`: all-reduce max over the named/positional axes.
pub fn pmax(
    operand: &CoreIrValue,
    axes: &[AxisName],
    axis_index_groups: Option<&[Vec<usize>]>,
) -> Result<CoreIrValue, CoreIrError> {
    chooser(pmax_p(), lax::reduce_max, operand, axes, axis_index_groups)
}

/// `lax.pmin`: all-reduce min over the named/positional axes.
pub fn pmin(
    operand: &CoreIrValue,
    axes: &[AxisName],
    axis_index_groups: Option<&[Vec<usize>]>,
) -> Result<CoreIrValue, CoreIrError> {
    chooser(pmin_p(), lax::reduce_min, operand, axes, axis_index_groups)
}

/// `lax.pxor`: all-reduce xor over the named/positional axes.
pub fn pxor(
    operand: &CoreIrValue,
    axes: &[AxisName],
    axis_index_groups: Option<&[Vec<usize>]>,
) -> Result<CoreIrValue, CoreIrError> {
    let groups = validate_collective_axes(axes, axis_index_groups)?;
    if axes.is_empty() {
        return Ok(operand.clone());
    }
    bind_collective(pxor_p(), operand, axes, groups.as_deref())
}


/// Source `check_unreduced_kind`.
pub fn check_unreduced_kind(
    name: &str,
    unreduced_kind: &str,
    kind: &str,
) -> Result<(), CoreIrError> {
    if unreduced_kind != kind {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "{name} cannot accept args with unreduced_kind={unreduced_kind}. Expected unreduced_kind={kind}"
            ),
        )));
    }
    Ok(())
}

fn canonicalize_axis_index(axis: isize, ndim: usize) -> Result<usize, CoreIrError> {
    let canonical =
        crate::_src::util::canonicalize_axis(&axis, &ndim).map_err(|error| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                error.to_string(),
            ))
        })?;
    usize::try_from(canonical).map_err(|_| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "canonicalized axis is negative",
        ))
    })
}

/// Source `_all_to_all_is_async` axis checks and adjustment.
///
/// Returns the canonical `(split_axis, concat_axis)` used when binding the
/// collective: for untiled all-to-all, a `concat_axis` after `split_axis` is
/// shifted past the removed axis.
pub fn all_to_all_axes(
    shape: &[usize],
    split_axis: isize,
    concat_axis: isize,
    group_size: usize,
    axis_name_label: &str,
    tiled: bool,
) -> Result<(usize, usize), CoreIrError> {
    let split_axis = canonicalize_axis_index(split_axis, shape.len())?;
    let mut concat_axis = canonicalize_axis_index(concat_axis, shape.len())?;
    if tiled {
        if shape[split_axis] % group_size != 0 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "The size of all_to_all split_axis ({}) has to be divisible by the size of the named axis {axis_name_label} ({group_size})",
                    shape[split_axis]
                ),
            )));
        }
    } else {
        if group_size != shape[split_axis] {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "all_to_all requires the size of the mapped axis axis_name to equal x.shape[split_axis], but they are {group_size} and {} respectively.",
                    shape[split_axis]
                ),
            )));
        }
        if split_axis < concat_axis {
            concat_axis += 1;
        }
    }
    Ok((split_axis, concat_axis))
}

/// Source `_pbroadcast_dynamic_abstract_eval` dtype/shape checks.
///
/// The source also consults the mapped-axis contexts and unreduced kinds;
/// those checks need the axis environment and are not modeled here.
pub fn pbroadcast_dynamic_checks(
    source_dtype: crate::_src::dtypes::DType,
    source_ndim: usize,
) -> Result<(), CoreIrError> {
    if source_dtype != crate::_src::dtypes::DType::Int32 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "pbroadcast dynamic source must be an i32 array, got {source_dtype}"
            ),
        )));
    }
    if source_ndim != 0 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("pbroadcast dynamic source must be a scalar, got shape ({source_ndim} dims)"),
        )));
    }
    Ok(())
}

/// Source `_precv_abstract_eval` output aval (without the axis effects).
pub fn precv_abstract_value(
    out_shape: &[usize],
    dtype: crate::_src::dtypes::DType,
) -> crate::_src::core::AbstractValueRef {
    crate::_src::core::AbstractValueRef::new(crate::_src::core::ShapedArray::new(
        out_shape
            .iter()
            .map(|&dim| num_bigint::BigInt::from(dim))
            .collect(),
        dtype,
        false,
    ))
}
