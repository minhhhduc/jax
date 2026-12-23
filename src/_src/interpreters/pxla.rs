//! Multi-device / mesh executable lowering metadata and execution dispatch
//! (upstream `jax/_src/interpreters/pxla.py`).

use std::sync::Arc;

use jaxlib::pjrt_client::PjrtDevice;
use jaxlib::pjrt_executable::PjrtLoadedExecutable;
use num_bigint::BigInt;

use crate::_src::array::Array;
use crate::_src::core::{AbstractValueRef, CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dispatch::execute_compiled;
use crate::_src::layout::Layout;
use crate::_src::mesh::{Mesh, MeshDevice};
use crate::_src::partition_spec::{KindUpdate, Partition, PartitionInput, PartitionSpec};
use crate::_src::tree_util::RustTreeTuple;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

fn name_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::NameError, message))
}

fn assertion_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::AssertionError, message))
}

/// Source `identity`.
pub fn identity<T>(value: T) -> T {
    value
}

/// Contract-only argument validation for the native sharding boundary.
/// `Array` values are already canonical Rust values; placement and copying are
/// delegated to PJRT while this function preserves source ordering and checks
/// the parallel argument lengths before dispatch.
pub fn shard_args<'a>(
    args: &'a [&'a Array],
    shardings_len: usize,
    layouts_len: usize,
    copy_semantics_len: usize,
    _canonicalize: bool,
) -> Result<Vec<&'a Array>, CoreIrError> {
    if args.len() != shardings_len
        || args.len() != layouts_len
        || args.len() != copy_semantics_len
    {
        return Err(value_error(format!(
            "shard_args expected equal argument, sharding, layout, and copy_semantics lengths; got args={}, shardings={}, layouts={}, copy_semantics={}",
            args.len(), shardings_len, layouts_len, copy_semantics_len
        )));
    }
    Ok(args.to_vec())
}

fn checked_product(values: &[usize]) -> Result<usize, CoreIrError> {
    values.iter().try_fold(1usize, |product, &value| {
        product
            .checked_mul(value)
            .ok_or_else(|| value_error("mesh shape product overflows usize"))
    })
}

fn decode_index(mut index: usize, shape: &[usize]) -> Vec<usize> {
    let mut coords = vec![0; shape.len()];
    for axis in (0..shape.len()).rev() {
        if shape[axis] != 0 {
            coords[axis] = index % shape[axis];
            index /= shape[axis];
        }
    }
    coords
}

fn flatten_index(coords: &[usize], shape: &[usize]) -> usize {
    coords
        .iter()
        .zip(shape.iter())
        .fold(0usize, |index, (&coord, &size)| index * size + coord)
}

/// Source `_axis_groups`, with the NumPy reshape/moveaxis order made explicit.
pub fn axis_groups_from_spec(
    mesh_spec: &[usize],
    mesh_axes: &[usize],
) -> Result<Vec<Vec<usize>>, CoreIrError> {
    let mut seen = vec![false; mesh_spec.len()];
    for &axis in mesh_axes {
        if axis >= mesh_spec.len() {
            return Err(value_error(format!(
                "mesh axis {axis} is out of bounds for mesh rank {}",
                mesh_spec.len()
            )));
        }
        if std::mem::replace(&mut seen[axis], true) {
            return Err(value_error(format!("mesh axis {axis} is repeated")));
        }
    }

    let selected_shape: Vec<usize> = mesh_axes.iter().map(|&axis| mesh_spec[axis]).collect();
    let remaining_axes: Vec<usize> = (0..mesh_spec.len()).filter(|axis| !seen[*axis]).collect();
    let remaining_shape: Vec<usize> = remaining_axes.iter().map(|&axis| mesh_spec[axis]).collect();
    let selected_size = checked_product(&selected_shape)?;
    let remaining_size = checked_product(&remaining_shape)?;
    let mut groups = Vec::with_capacity(remaining_size);

    for remaining_index in 0..remaining_size {
        let remaining_coords = decode_index(remaining_index, &remaining_shape);
        let mut group = Vec::with_capacity(selected_size);
        for selected_index in 0..selected_size {
            let selected_coords = decode_index(selected_index, &selected_shape);
            let mut coords = vec![0; mesh_spec.len()];
            for (coord, &axis) in selected_coords.iter().zip(mesh_axes) {
                coords[axis] = *coord;
            }
            for (coord, &axis) in remaining_coords.iter().zip(&remaining_axes) {
                coords[axis] = *coord;
            }
            group.push(flatten_index(&coords, mesh_spec));
        }
        groups.push(group);
    }
    Ok(groups)
}

/// Source `axis_groups` for a concrete mesh.
pub fn axis_groups<D: MeshDevice>(
    mesh: &Mesh<D>,
    names: &[&str],
) -> Result<Vec<Vec<usize>>, CoreIrError> {
    let mesh_axes = names
        .iter()
        .map(|name| {
            mesh.axis_names()
                .iter()
                .position(|axis| axis == name)
                .ok_or_else(|| name_error(format!("unbound axis name: {name}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let axis_product = checked_product(mesh.axis_sizes())?;
    if axis_product == 0 {
        return Err(assertion_error("mesh axis sizes must have a positive product"));
    }
    let (trailing_size, remainder) = (mesh.size() / axis_product, mesh.size() % axis_product);
    if remainder != 0 {
        return Err(assertion_error("mesh size is not divisible by its axis sizes"));
    }
    let mut mesh_spec = mesh.axis_sizes().to_vec();
    mesh_spec.push(trailing_size);
    axis_groups_from_spec(&mesh_spec, &mesh_axes)
}

fn axis_size(axis_sizes: &[(String, usize)], name: &str) -> Result<usize, CoreIrError> {
    axis_sizes
        .iter()
        .find_map(|(axis, size)| (axis == name).then_some(*size))
        .ok_or_else(|| name_error(format!("unbound axis name: {name}")))
}

fn update_aval_shape(
    aval: &AbstractValueRef,
    shape: Vec<BigInt>,
) -> Result<AbstractValueRef, CoreIrError> {
    let values = shape
        .into_iter()
        .map(|dimension| Arc::new(dimension) as CoreIrValue)
        .collect();
    aval.update(&[(
        "shape".to_owned(),
        Arc::new(RustTreeTuple(values)) as CoreIrValue,
    )])
}

/// Source `tile_aval_nd`; `axis_sizes` and `in_axes` are the typed Rust form
/// of the source mappings.
pub fn tile_aval_nd(
    axis_sizes: &[(String, usize)],
    in_axes: &[(String, usize)],
    aval: &AbstractValueRef,
) -> Result<AbstractValueRef, CoreIrError> {
    let mut shape = aval
        .comparison()
        .ok_or(CoreIrError::UnsupportedProvider {
            operation: "tile_aval_nd requires a shaped abstract value",
        })?
        .shape;
    for (name, axis) in in_axes {
        let size = axis_size(axis_sizes, name)?;
        if size == 0 {
            return Err(value_error(format!("axis size for {name} must be positive")));
        }
        let dimension = shape
            .get_mut(*axis)
            .ok_or_else(|| value_error(format!("axis {axis} is out of bounds")))?;
        let divisor = BigInt::from(size);
        if *dimension < BigInt::from(0) || &*dimension % &divisor != BigInt::from(0) {
            return Err(value_error(format!(
                "aval dimension {:?} is not divisible by axis size {size}",
                dimension
            )));
        }
        *dimension /= divisor;
    }
    update_aval_shape(aval, shape)
}

/// Source `untile_aval_nd`.
pub fn untile_aval_nd(
    axis_sizes: &[(String, usize)],
    out_axes: &[(String, usize)],
    aval: &AbstractValueRef,
) -> Result<AbstractValueRef, CoreIrError> {
    let mut shape = aval
        .comparison()
        .ok_or(CoreIrError::UnsupportedProvider {
            operation: "untile_aval_nd requires a shaped abstract value",
        })?
        .shape;
    for (name, axis) in out_axes {
        let size = axis_size(axis_sizes, name)?;
        if size == 0 {
            return Err(value_error(format!("axis size for {name} must be positive")));
        }
        let dimension = shape
            .get_mut(*axis)
            .ok_or_else(|| value_error(format!("axis {axis} is out of bounds")))?;
        *dimension *= BigInt::from(size);
    }
    update_aval_shape(aval, shape)
}

fn partition_input(partition: &Partition) -> PartitionInput {
    match partition {
        Partition::None => PartitionInput::None,
        Partition::Unconstrained => PartitionInput::Unconstrained,
        Partition::Axis(name) => PartitionInput::Axis(name.clone()),
        Partition::Axes(names) => PartitionInput::Axes(names.clone()),
    }
}

/// Source `batch_spec`: insert a partition after padding missing dimensions.
pub fn batch_spec(
    spec: &PartitionSpec,
    dim: usize,
    value: PartitionInput,
) -> Result<Arc<PartitionSpec>, SourceError> {
    let mut partitions: Vec<PartitionInput> = spec
        .partitions()
        .iter()
        .map(partition_input)
        .collect();
    while partitions.len() < dim {
        partitions.push(PartitionInput::None);
    }
    partitions.insert(dim, value);
    spec.update(Some(partitions), None, None, KindUpdate::Keep)
}

/// Source `check_arg_avals_for_call` without the Python debug-info object.
pub fn check_arg_avals_for_call(
    reference: &[AbstractValueRef],
    actual: &[AbstractValueRef],
    arg_names: &[&str],
) -> Result<(), CoreIrError> {
    if reference.len() != actual.len() {
        return Err(type_error(format!(
            "Computation compiled for {} inputs but called with {}",
            reference.len(),
            actual.len()
        )));
    }
    let mut errors = Vec::new();
    for (index, (reference_aval, actual_aval)) in reference.iter().zip(actual).enumerate() {
        let mismatch = match (reference_aval.comparison(), actual_aval.comparison()) {
            (Some(reference), Some(actual)) => {
                reference.shape != actual.shape || reference.dtype != actual.dtype
            }
            _ => reference_aval.str_short(false, false).ok()
                != actual_aval.str_short(false, false).ok(),
        };
        if mismatch {
            let name = arg_names.get(index).copied().unwrap_or("");
            errors.push(format!(
                "Argument '{name}' compiled with {} and called with {}",
                reference_aval
                    .str_short(false, false)
                    .map_err(CoreIrError::Source)?,
                actual_aval
                    .str_short(false, false)
                    .map_err(CoreIrError::Source)?,
            ));
        }
    }
    if errors.is_empty() {
        return Ok(());
    }
    let max_num_errors = 5;
    let shown = errors.iter().take(max_num_errors).cloned().collect::<Vec<_>>();
    let count = if errors.len() >= max_num_errors {
        format!("The first {max_num_errors} of {}", errors.len())
    } else {
        "The".to_owned()
    };
    Err(type_error(format!(
        "Argument types differ from the types for which this computation was compiled. Perhaps you are calling the compiled executable with a different enable_x64 mode than when it was AOT compiled? {count} mismatches are:\n{}",
        shown.join("\n")
    )))
}

/// Source layout comparison used after the native executable reports layouts.
pub fn is_user_xla_layout_equal(user: Option<&Layout>, auto_layout: bool, xla: &Layout) -> bool {
    if auto_layout {
        return false;
    }
    let Some(user) = user else {
        return false;
    };
    if user.tiling.is_none() {
        user.major_to_minor == xla.major_to_minor
    } else {
        user == xla
    }
}

/// Partitioned/replicated execution metadata matching `pxla.MeshExecutable`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MeshExecutableInfo {
    pub num_replicas: usize,
    pub num_partitions: usize,
    pub num_devices: usize,
}

impl MeshExecutableInfo {
    /// Construct and validate mesh executable topology metadata.
    pub fn new(num_replicas: usize, num_partitions: usize) -> Result<Self, CoreIrError> {
        if num_replicas == 0 || num_partitions == 0 {
            return Err(value_error(
                "num_replicas and num_partitions must be positive",
            ));
        }
        let num_devices = num_replicas
            .checked_mul(num_partitions)
            .ok_or_else(|| value_error("num_replicas * num_partitions overflows usize"))?;
        Ok(Self {
            num_replicas,
            num_partitions,
            num_devices,
        })
    }

    /// Extract topology metadata directly from a compiled [`PjrtLoadedExecutable`].
    pub fn from_loaded(loaded: &PjrtLoadedExecutable) -> Result<Self, CoreIrError> {
        let executable = loaded.get_executable().map_err(|e| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::RuntimeError,
                format!("PJRT get_executable error: {e}"),
            ))
        })?;
        let num_replicas = executable.num_replicas().map_err(|e| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::RuntimeError,
                format!("PJRT num_replicas error: {e}"),
            ))
        })?;
        let num_partitions = executable.num_partitions().map_err(|e| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::RuntimeError,
                format!("PJRT num_partitions error: {e}"),
            ))
        })?;
        Self::new(num_replicas, num_partitions)
    }
}

/// A compiled mesh executable pairing its [`PjrtLoadedExecutable`] with its
/// validated topology metadata.
pub struct MeshExecutable {
    info: MeshExecutableInfo,
    loaded: PjrtLoadedExecutable,
}

impl MeshExecutable {
    /// Wrap a compiled executable after reading its replica/partition topology.
    pub fn from_loaded(loaded: PjrtLoadedExecutable) -> Result<Self, CoreIrError> {
        let info = MeshExecutableInfo::from_loaded(&loaded)?;
        Ok(Self { info, loaded })
    }

    /// Return the executable topology metadata.
    pub fn info(&self) -> &MeshExecutableInfo {
        &self.info
    }

    /// Execute on the supplied device-backed [`Array`] inputs.
    pub fn call(
        &self,
        args: &[&Array],
        device: Option<&PjrtDevice>,
    ) -> Result<Vec<Array>, CoreIrError> {
        execute_compiled(&self.loaded, args, device)
    }
}
