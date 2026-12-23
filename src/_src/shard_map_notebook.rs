//! Frontend contracts from `jax/docs/notebooks/shard_map.py`.
//!
//! The notebook's matrix multiplication, neural-network arithmetic, and device
//! execution remain native/provider work.  This module validates the mesh/spec
//! descriptors and collective metadata that those examples pass downstream.

use std::collections::BTreeSet;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::lax::parallel::{
    all_gather_output_shape, reduce_scatter_output_shape, validate_collective_axes,
    validate_pcast_contract, validate_ppermute_pairs, AxisName,
};
use crate::_src::mesh::AbstractMesh;
use crate::_src::partition_spec::PartitionSpec;
use crate::_src::shard_map::{
    validate_axis_names, validate_infer_axes, validate_spec_shapes, validate_specs, SpecErrorType,
};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

/// The complete descriptor validated before a notebook `shard_map` body is
/// handed to the native sharding path.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShardMapNotebookContract {
    pub mesh_axes: Vec<String>,
    pub manual_axes: BTreeSet<String>,
    pub check_vma: bool,
    pub in_specs_inferred: bool,
}

pub fn shard_map_contract(
    mesh: &AbstractMesh,
    in_specs: Option<&[&PartitionSpec]>,
    out_specs: &[&PartitionSpec],
    axis_names: &BTreeSet<String>,
    check_vma: bool,
) -> Result<ShardMapNotebookContract, CoreIrError> {
    let mesh_manual = mesh.meta().manual_axes().into_iter().collect::<BTreeSet<_>>();
    let manual_axes = validate_axis_names(mesh.axis_names(), &mesh_manual, axis_names)?;
    validate_infer_axes(
        in_specs.is_none(),
        mesh.axis_names(),
        mesh.axis_types(),
        &manual_axes,
    )?;
    validate_specs(SpecErrorType::Input, in_specs, &manual_axes)?;
    validate_specs(SpecErrorType::Output, Some(out_specs), &manual_axes)?;
    Ok(ShardMapNotebookContract {
        mesh_axes: mesh.axis_names().to_vec(),
        manual_axes,
        check_vma,
        in_specs_inferred: in_specs.is_none(),
    })
}

impl ShardMapNotebookContract {
    pub fn validate_shapes(
        &self,
        side: SpecErrorType,
        specs: &[&PartitionSpec],
        shapes: &[&[usize]],
        mesh_axis_sizes: &[usize],
    ) -> Result<(), CoreIrError> {
        validate_spec_shapes(side, specs, shapes, &self.mesh_axes, mesh_axis_sizes)
    }
}

/// The collective families used by the notebook examples.  This is metadata,
/// not an implementation of communication.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NotebookCollective {
    Psum,
    Pmean,
    AllGather,
    PsumScatter,
    Ppermute,
    AxisIndex,
    Pcast,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CollectiveContract {
    pub kind: NotebookCollective,
    pub axis_name: String,
    pub axis_size: usize,
    pub tiled: bool,
}

fn collective(
    kind: NotebookCollective,
    axis_name: &str,
    axis_size: usize,
    tiled: bool,
) -> Result<CollectiveContract, CoreIrError> {
    if axis_name.is_empty() {
        return Err(type_error("collective axis_name must not be empty"));
    }
    if axis_size == 0 {
        return Err(value_error("collective axis size must be positive"));
    }
    Ok(CollectiveContract {
        kind,
        axis_name: axis_name.to_owned(),
        axis_size,
        tiled,
    })
}

pub fn psum_contract(axis_name: &str, axis_size: usize) -> Result<CollectiveContract, CoreIrError> {
    collective(NotebookCollective::Psum, axis_name, axis_size, false)
}

pub fn pmean_contract(axis_name: &str, axis_size: usize) -> Result<CollectiveContract, CoreIrError> {
    collective(NotebookCollective::Pmean, axis_name, axis_size, false)
}

pub fn all_gather_contract(
    axis_name: &str,
    input_shape: &[usize],
    axis: isize,
    axis_size: usize,
    tiled: bool,
) -> Result<(CollectiveContract, Vec<usize>), CoreIrError> {
    let contract = collective(NotebookCollective::AllGather, axis_name, axis_size, tiled)?;
    Ok((
        contract,
        all_gather_output_shape(input_shape, axis, axis_size, tiled)?,
    ))
}

pub fn psum_scatter_contract(
    axis_name: &str,
    input_shape: &[usize],
    scatter_dimension: isize,
    axis_size: usize,
    tiled: bool,
) -> Result<(CollectiveContract, Vec<usize>), CoreIrError> {
    let contract = collective(NotebookCollective::PsumScatter, axis_name, axis_size, tiled)?;
    Ok((
        contract,
        reduce_scatter_output_shape(
            "psum_scatter",
            input_shape,
            scatter_dimension,
            axis_size,
            tiled,
        )?,
    ))
}

pub fn ppermute_contract(
    axis_name: &str,
    axis_size: usize,
    permutation: &[(usize, usize)],
) -> Result<CollectiveContract, CoreIrError> {
    let contract = collective(NotebookCollective::Ppermute, axis_name, axis_size, false)?;
    validate_ppermute_pairs(permutation)?;
    if permutation
        .iter()
        .any(|(source, destination)| *source >= axis_size || *destination >= axis_size)
    {
        return Err(value_error("ppermute index is outside the mesh axis"));
    }
    Ok(contract)
}

pub fn pcast_contract(axis_name: &str, from: &str, to: &str) -> Result<(), CoreIrError> {
    validate_pcast_contract(axis_name, false, axis_name.is_empty(), from, to)
}

pub fn validate_collective_groups(
    axes: &[AxisName],
    groups: Option<&[Vec<usize>]>,
) -> Result<(), CoreIrError> {
    validate_collective_axes(axes, groups).map(|_| ())
}

/// Python decorator application is inner-to-outer: the body first enters
/// `shard_map`, then the outer `jit` stages that resulting callable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NotebookTransform {
    ShardMap,
    Jit,
    Grad,
    Remat,
}

pub const fn jit_shard_map_order() -> [NotebookTransform; 2] {
    [NotebookTransform::ShardMap, NotebookTransform::Jit]
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PipelineShape {
    pub layers_per_stage: usize,
    pub microbatches: usize,
    pub microbatches_per_stage: usize,
}

/// Validate the divisibility assertions in the notebook's SPMD pipeline.
pub fn pipeline_shape(
    inner_layers: usize,
    stages: usize,
    batch_size: usize,
    microbatch_size: usize,
) -> Result<PipelineShape, CoreIrError> {
    if stages == 0 || inner_layers % stages != 0 {
        return Err(value_error("S (number of stages) must divide L (number of inner layers)"));
    }
    if microbatch_size == 0 || batch_size % microbatch_size != 0 {
        return Err(value_error("B (size of each microbatch) must divide total batch size"));
    }
    let microbatches = batch_size / microbatch_size;
    if microbatches % stages != 0 {
        return Err(value_error("S (number of stages) must divide number of microbatches"));
    }
    Ok(PipelineShape {
        layers_per_stage: inner_layers / stages,
        microbatches,
        microbatches_per_stage: microbatches / stages,
    })
}

