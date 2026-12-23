//! Argument contracts for `jaxlib._pathways` native operations.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathwaysError {
    LengthMismatch {
        operation: &'static str,
        left: usize,
        right: usize,
    },
    InvalidMeshAxis { axis: usize, rank: usize },
    MissingProcessIndex { device_id: i32 },
}

impl fmt::Display for PathwaysError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch {
                operation,
                left,
                right,
            } => write!(formatter, "{operation} length mismatch: {left} != {right}"),
            Self::InvalidMeshAxis { axis, rank } => {
                write!(formatter, "mesh axis {axis} is out of range for rank {rank}")
            }
            Self::MissingProcessIndex { device_id } => {
                write!(formatter, "missing process index for device {device_id}")
            }
        }
    }
}

impl std::error::Error for PathwaysError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransferPlan {
    pub array_count: usize,
    pub sharding_count: usize,
    pub donate: bool,
}

pub fn _transfer_to_shardings<T, S>(
    arrays: &[T],
    out_shardings: &[S],
    donate: bool,
) -> Result<TransferPlan, PathwaysError> {
    if arrays.len() != out_shardings.len() {
        return Err(PathwaysError::LengthMismatch {
            operation: "_transfer_to_shardings",
            left: arrays.len(),
            right: out_shardings.len(),
        });
    }
    Ok(TransferPlan {
        array_count: arrays.len(),
        sharding_count: out_shardings.len(),
        donate,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitPlan {
    pub array_count: usize,
    pub mesh_axis: usize,
    pub sections: Vec<usize>,
    pub donate: bool,
}

pub fn _split_by_mesh_axis<T, S>(
    arrays: &[T],
    sharded_dim_idxs: &[usize],
    mesh_axis_sizes: &[usize],
    mesh_axis_idx: usize,
    mesh_axis_sections: &[usize],
    submesh_shardings: &[Vec<S>],
    donate: bool,
) -> Result<SplitPlan, PathwaysError> {
    if mesh_axis_idx >= mesh_axis_sizes.len() {
        return Err(PathwaysError::InvalidMeshAxis {
            axis: mesh_axis_idx,
            rank: mesh_axis_sizes.len(),
        });
    }
    if arrays.len() != sharded_dim_idxs.len() {
        return Err(PathwaysError::LengthMismatch {
            operation: "_split_by_mesh_axis",
            left: arrays.len(),
            right: sharded_dim_idxs.len(),
        });
    }
    if arrays.len() != submesh_shardings.len() {
        return Err(PathwaysError::LengthMismatch {
            operation: "_split_by_mesh_axis",
            left: arrays.len(),
            right: submesh_shardings.len(),
        });
    }
    Ok(SplitPlan {
        array_count: arrays.len(),
        mesh_axis: mesh_axis_idx,
        sections: mesh_axis_sections.to_vec(),
        donate,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConcatenatePlan {
    pub array_count: usize,
    pub mesh_axis: usize,
    pub sections: Vec<usize>,
    pub donate: bool,
}

pub fn _concatenate_by_mesh_axis<T, S>(
    arrays: &[T],
    sharded_dim_idxs: &[usize],
    mesh_axis_sizes: &[usize],
    mesh_axis_idx: usize,
    mesh_axis_sections: &[usize],
    out_shardings: &[S],
    donate: bool,
) -> Result<ConcatenatePlan, PathwaysError> {
    if mesh_axis_idx >= mesh_axis_sizes.len() {
        return Err(PathwaysError::InvalidMeshAxis {
            axis: mesh_axis_idx,
            rank: mesh_axis_sizes.len(),
        });
    }
    if arrays.len() != sharded_dim_idxs.len() {
        return Err(PathwaysError::LengthMismatch {
            operation: "_concatenate_by_mesh_axis",
            left: arrays.len(),
            right: sharded_dim_idxs.len(),
        });
    }
    if arrays.len() != out_shardings.len() {
        return Err(PathwaysError::LengthMismatch {
            operation: "_concatenate_by_mesh_axis",
            left: arrays.len(),
            right: out_shardings.len(),
        });
    }
    Ok(ConcatenatePlan {
        array_count: arrays.len(),
        mesh_axis: mesh_axis_idx,
        sections: mesh_axis_sections.to_vec(),
        donate,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuClientPlan {
    pub addressable_devices: Vec<i32>,
    pub device_id_to_process_index: BTreeMap<i32, i32>,
}

pub fn _create_cpu_client(
    addressable_devices: &BTreeSet<i32>,
    device_id_to_process_index: &BTreeMap<i32, i32>,
) -> Result<CpuClientPlan, PathwaysError> {
    for device_id in addressable_devices {
        if !device_id_to_process_index.contains_key(device_id) {
            return Err(PathwaysError::MissingProcessIndex {
                device_id: *device_id,
            });
        }
    }
    Ok(CpuClientPlan {
        addressable_devices: addressable_devices.iter().copied().collect(),
        device_id_to_process_index: device_id_to_process_index.clone(),
    })
}
