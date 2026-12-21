//! Source translation of `jax/_src/pallas/mosaic_gpu/interpret/shared_memory.py`
//! (frontend allocation/location/thread descriptors; native shared-memory
//! execution remains at the callback boundary).

use std::fmt;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Unique key identifying a simulated GPU host allocation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct HostAllocationKey {
    pub memory_space_idx: usize,
    pub allocation_id: usize,
}

/// Source `HostAllocationRequest`, the five-field callback ABI descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct HostAllocationRequest {
    pub memory_space_id: usize,
    pub device_id: usize,
    pub block_id: usize,
    pub thread_id: usize,
    pub initial_ref_count: usize,
}

impl HostAllocationRequest {
    pub const FIELD_COUNT: usize = 5;

    pub fn as_array(&self) -> [usize; Self::FIELD_COUNT] {
        [
            self.memory_space_id,
            self.device_id,
            self.block_id,
            self.thread_id,
            self.initial_ref_count,
        ]
    }

    pub fn from_array(values: &[usize]) -> Result<Self, CoreIrError> {
        if values.len() != Self::FIELD_COUNT {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "Expected shape ({},) but got ({},)",
                    Self::FIELD_COUNT,
                    values.len()
                ),
            )));
        }
        Ok(Self {
            memory_space_id: values[0],
            device_id: values[1],
            block_id: values[2],
            thread_id: values[3],
            initial_ref_count: values[4],
        })
    }
}

impl HostAllocationKey {
    pub fn from_request(request: &HostAllocationRequest, buffer_id: usize) -> Self {
        Self {
            memory_space_idx: request.memory_space_id,
            allocation_id: buffer_id,
        }
    }
}

/// Maps the source memory-space values to the callback ABI index.
pub fn get_memory_space_idx(space: Option<&str>) -> Result<usize, CoreIrError> {
    match space {
        Some("gmem") => Ok(0),
        Some("smem") | Some("default") => Ok(1),
        Some("tmem") => Ok(2),
        Some("regs") => Ok(3),
        None => Ok(1),
        Some(other) => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("Unsupported memory space: {other}"),
        ))),
    }
}

/// A location in a Mosaic GPU mesh.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MeshLocation {
    pub device_coords: Vec<i64>,
    pub cluster_coords: Vec<i64>,
    pub block_coords: Vec<i64>,
    pub thread_id: i64,
    pub warp_id: Option<i64>,
}

impl MeshLocation {
    pub fn new(
        device_coords: Vec<i64>,
        cluster_coords: Vec<i64>,
        block_coords: Vec<i64>,
        thread_id: i64,
        warp_id: Option<i64>,
    ) -> Self {
        Self {
            device_coords,
            cluster_coords,
            block_coords,
            thread_id,
            warp_id,
        }
    }
}

/// A physical device in the interpreted mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Device {
    pub device_id: i64,
}

impl Device {
    pub const fn new(device_id: i64) -> Self {
        Self { device_id }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "Device({})", self.device_id)
    }
}

/// A physical warpgroup with flattened IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Warpgroup {
    pub device_id: i64,
    pub cluster_id: i64,
    pub block_id: i64,
    pub warpgroup_id: i64,
}

impl Warpgroup {
    pub const NUM_WARPS_PER_WARPGROUP: usize = 4;

    pub const fn new(device_id: i64, cluster_id: i64, block_id: i64, warpgroup_id: i64) -> Self {
        Self {
            device_id,
            cluster_id,
            block_id,
            warpgroup_id,
        }
    }

    pub const fn warp(self, warp_id: i64) -> Warp {
        Warp {
            device_id: self.device_id,
            cluster_id: self.cluster_id,
            block_id: self.block_id,
            warpgroup_id: self.warpgroup_id,
            warp_id,
        }
    }

    pub fn warps(self) -> Vec<Warp> {
        (0..Self::NUM_WARPS_PER_WARPGROUP)
            .map(|warp_id| self.warp(warp_id as i64))
            .collect()
    }

    pub const fn warpgroup(self) -> Self {
        self
    }
}

/// A physical warp with flattened IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Warp {
    pub device_id: i64,
    pub cluster_id: i64,
    pub block_id: i64,
    pub warpgroup_id: i64,
    pub warp_id: i64,
}

impl Warp {
    pub const fn warpgroup(self) -> Warpgroup {
        Warpgroup::new(
            self.device_id,
            self.cluster_id,
            self.block_id,
            self.warpgroup_id,
        )
    }
}

/// The source `Thread = Warpgroup | Warp` union.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Thread {
    Warpgroup(Warpgroup),
    Warp(Warp),
}
