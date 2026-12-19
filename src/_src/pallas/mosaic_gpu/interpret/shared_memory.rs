//! Source translation of `jax/_src/pallas/mosaic_gpu/interpret/shared_memory.py`
//! (`HostAllocationKey` and `MeshLocation`).

/// Unique key identifying a simulated GPU host allocation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct HostAllocationKey {
    pub memory_space_idx: usize,
    pub allocation_id: usize,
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
