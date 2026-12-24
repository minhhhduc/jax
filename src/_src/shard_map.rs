//! Port of `jax/_src/shard_map.py` frontend contracts.

use std::collections::{BTreeMap, BTreeSet};

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::mesh::AxisType;
use crate::_src::partition_spec::{Partition, PartitionSpec};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardMapOptions {
    pub check_rep: bool,
    pub auto_axes: Vec<String>,
}

impl Default for ShardMapOptions {
    fn default() -> Self {
        Self {
            check_rep: true,
            auto_axes: Vec::new(),
        }
    }
}

impl ShardMapOptions {
    pub fn new<I, S>(check_rep: bool, auto_axes: I) -> Result<Self, String>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let auto_axes = auto_axes.into_iter().map(Into::into).collect::<Vec<_>>();
        if auto_axes.iter().any(|axis| axis.is_empty()) {
            return Err("shard_map auto axis names must be non-empty".into());
        }
        Ok(Self {
            check_rep,
            auto_axes,
        })
    }
}

/// Deprecated `experimental.shard_map` callable boundary.
#[derive(Debug, Clone)]
pub struct ShardMap<F> {
    function: F,
    options: ShardMapOptions,
}

impl<F> ShardMap<F> {
    pub fn options(&self) -> &ShardMapOptions {
        &self.options
    }
}

impl<F> ShardMap<F> {
    pub fn apply<T, U>(&self, input: T) -> U
    where
        F: Fn(T) -> U,
    {
        (self.function)(input)
    }
}

pub fn shard_map<F>(function: F, options: ShardMapOptions) -> ShardMap<F> {
    ShardMap { function, options }
}

/// Which side of `shard_map` a spec validates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpecErrorType {
    Input,
    Output,
}

/// Return the array-dimension to mesh-axis mapping used by `_spec_to_names`.
pub fn spec_to_names(spec: &PartitionSpec) -> BTreeMap<usize, Vec<String>> {
    spec.partitions()
        .iter()
        .enumerate()
        .filter_map(|(index, partition)| {
            let names = match partition {
                Partition::Axis(name) => vec![name.clone()],
                Partition::Axes(names) => names.clone(),
                Partition::None | Partition::Unconstrained => return None,
            };
            Some((index, names))
        })
        .collect()
}

/// Return mesh axes mentioned by a `PartitionSpec`, including V/U/R metadata.
pub fn used_axis_names(spec: &PartitionSpec) -> BTreeSet<String> {
    let mut names = spec
        .partitions()
        .iter()
        .flat_map(|partition| match partition {
            Partition::Axis(name) => vec![name.clone()],
            Partition::Axes(names) => names.clone(),
            Partition::None | Partition::Unconstrained => Vec::new(),
        })
        .collect::<BTreeSet<_>>();
    names.extend(spec.unreduced().iter().cloned());
    names.extend(spec.reduced().iter().cloned());
    names
}

/// Validate `axis_names` and remove axes already marked manual by the mesh.
pub fn validate_axis_names(
    mesh_axis_names: &[String],
    mesh_manual_axes: &BTreeSet<String>,
    axis_names: &BTreeSet<String>,
) -> Result<BTreeSet<String>, CoreIrError> {
    let mesh_axes = mesh_axis_names.iter().cloned().collect::<BTreeSet<_>>();
    let selected = if axis_names.is_empty() {
        mesh_axes.clone()
    } else {
        axis_names.clone()
    };
    if !selected.is_subset(&mesh_axes) {
        return Err(value_error(format!(
            "jax.shard_map requires axis_names={selected:?} to be a subset of mesh.axis_names={mesh_axes:?}"
        )));
    }
    let manual = selected
        .difference(mesh_manual_axes)
        .cloned()
        .collect::<BTreeSet<_>>();
    if manual.is_empty() {
        return Err(value_error(
            "shard_map requires at least one mesh axis name to go manual over",
        ));
    }
    Ok(manual)
}

/// Enforce the `Infer` rule: inferred input specs require explicit mesh axes.
pub fn validate_infer_axes(
    in_specs_infer: bool,
    mesh_axis_names: &[String],
    mesh_axis_types: &[AxisType],
    manual_axes: &BTreeSet<String>,
) -> Result<(), CoreIrError> {
    if !in_specs_infer {
        return Ok(());
    }
    if mesh_axis_names.len() != mesh_axis_types.len() {
        return Err(value_error(
            "mesh axis names and axis types must have the same length",
        ));
    }
    let non_explicit = mesh_axis_names
        .iter()
        .zip(mesh_axis_types)
        .filter(|(name, ty)| manual_axes.contains(*name) && **ty != AxisType::Explicit)
        .map(|(name, ty)| format!("{name}={ty}"))
        .collect::<Vec<_>>();
    if !non_explicit.is_empty() {
        return Err(type_error(format!(
            "shard_map in_specs inference requires Explicit mesh axes, got {}",
            non_explicit.join(", ")
        )));
    }
    Ok(())
}

/// Check that every partition entry names a selected manual mesh axis.
pub fn validate_specs(
    error_type: SpecErrorType,
    specs: Option<&[&PartitionSpec]>,
    manual_axes: &BTreeSet<String>,
) -> Result<(), CoreIrError> {
    let prefix = match error_type {
        SpecErrorType::Input => "in",
        SpecErrorType::Output => "out",
    };
    let specs = match specs {
        Some(specs) => specs,
        None if error_type == SpecErrorType::Input => {
            return Err(type_error(
                "shard_map in_specs argument must be a rusttree of `jax.sharding.PartitionSpec` instances, but it was None.\nInstead of `in_specs=None`, did you mean `in_specs=P()`, where `P = jax.sharding.PartitionSpec`?",
            ));
        }
        None => {
            return Err(type_error(format!(
                "shard_map {prefix}_specs must contain PartitionSpec values"
            )));
        }
    };
    for spec in specs {
        for name in used_axis_names(spec) {
            if !manual_axes.contains(&name) {
                return Err(value_error(format!(
                    "shard_map {prefix}_specs refers to axis {name:?}, but selected manual axes are {manual_axes:?}"
                )));
            }
        }
    }
    Ok(())
}

/// Validate spec rank and per-dimension divisibility before native lowering.
pub fn validate_spec_shapes(
    error_type: SpecErrorType,
    specs: &[&PartitionSpec],
    shapes: &[&[usize]],
    mesh_axis_names: &[String],
    mesh_axis_sizes: &[usize],
) -> Result<(), CoreIrError> {
    if specs.len() != shapes.len() {
        return Err(value_error(format!(
            "shard_map specs and values must have the same number of leaves, got {} and {}",
            specs.len(),
            shapes.len()
        )));
    }
    if mesh_axis_names.len() != mesh_axis_sizes.len() {
        return Err(value_error(
            "mesh axis names and axis sizes must have the same length",
        ));
    }
    let prefix = match error_type {
        SpecErrorType::Input => "in",
        SpecErrorType::Output => "out",
    };
    for (spec, shape) in specs.iter().zip(shapes) {
        spec.check_compatible_wrt_shape(shape)
            .map_err(CoreIrError::Source)?;
        for (dimension, names) in spec_to_names(spec) {
            let divisor = names.iter().try_fold(1usize, |product, name| {
                let index = mesh_axis_names.iter().position(|candidate| candidate == name);
                let size = index.and_then(|i| mesh_axis_sizes.get(i)).copied();
                size.and_then(|size| product.checked_mul(size))
            });
            let divisor = divisor.ok_or_else(|| {
                value_error(format!("unknown or overflowing mesh axis in {prefix}_specs: {names:?}"))
            })?;
            if divisor != 0 && shape[dimension] % divisor != 0 {
                return Err(value_error(format!(
                    "shard_map {prefix}_specs dimension {dimension} with shape {} is not divisible by mesh axis sizes {names:?}",
                    shape[dimension]
                )));
            }
        }
    }
    Ok(())
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}
