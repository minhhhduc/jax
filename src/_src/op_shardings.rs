//! Port of `jax/_src/op_shardings.py` (HLO sharding index and replication helpers).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

/// Subgroup type tags mirroring `xla_client.OpSharding.Type`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum OpShardingSubgroupType {
    Replicated,
    Unreduced,
    Manual,
    Other,
}

/// Minimal host-side representation of `xla_client.HloSharding` metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HloSharding {
    replicated: bool,
    manual: bool,
    unreduced: bool,
    replicate_on_last_tile_dim: bool,
    tile_assignment_dimensions: Vec<usize>,
    tile_assignment_devices: Vec<usize>,
    subgroup_types: Vec<OpShardingSubgroupType>,
}

impl HloSharding {
    /// Construct a replicated sharding across `num_devices`.
    pub fn replicated(num_devices: usize) -> Self {
        Self {
            replicated: true,
            manual: false,
            unreduced: false,
            replicate_on_last_tile_dim: false,
            tile_assignment_dimensions: Vec::new(),
            tile_assignment_devices: (0..num_devices).collect(),
            subgroup_types: Vec::new(),
        }
    }

    /// Construct a tiled sharding with explicit dimensions, device ordering, and subgroups.
    pub fn tiled(
        tile_assignment_dimensions: Vec<usize>,
        tile_assignment_devices: Vec<usize>,
        subgroup_types: Vec<OpShardingSubgroupType>,
        replicate_on_last_tile_dim: bool,
    ) -> Self {
        Self {
            replicated: false,
            manual: false,
            unreduced: false,
            replicate_on_last_tile_dim,
            tile_assignment_dimensions,
            tile_assignment_devices,
            subgroup_types,
        }
    }

    pub fn is_replicated(&self) -> bool {
        self.replicated
    }

    pub fn is_manual(&self) -> bool {
        self.manual
    }

    pub fn is_unreduced(&self) -> bool {
        self.unreduced
    }

    pub fn num_devices(&self) -> usize {
        self.tile_assignment_devices.len()
    }
}

/// A 1-D index range mirroring Python `slice(start, stop)` (`None` means full axis).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct DimSlice {
    pub start: Option<usize>,
    pub stop: Option<usize>,
}

impl DimSlice {
    pub const FULL: Self = Self {
        start: None,
        stop: None,
    };

    pub const fn range(start: usize, stop: usize) -> Self {
        Self {
            start: Some(start),
            stop: Some(stop),
        }
    }
}

/// Return `(per_dim_partitions, num_replicas)` matching `get_num_ways_dim_sharded`.
pub fn get_num_ways_dim_sharded(hlo_sharding: &HloSharding) -> Result<(Vec<usize>, usize), CoreIrError> {
    if hlo_sharding.is_manual() {
        return Err(value_error("manual sharding is not supported by get_num_ways_dim_sharded"));
    }
    if hlo_sharding.is_replicated() || hlo_sharding.is_unreduced() {
        return Ok((Vec::new(), 1));
    }
    let dims = &hlo_sharding.tile_assignment_dimensions;
    let subgroups = &hlo_sharding.subgroup_types;

    if *subgroups == [OpShardingSubgroupType::Replicated] {
        if dims.is_empty() {
            return Err(value_error(
                "replicated OpSharding is missing tile assignment dimensions",
            ));
        }
        return Ok((dims[..dims.len() - 1].to_vec(), dims[dims.len() - 1]));
    }
    if *subgroups == [OpShardingSubgroupType::Unreduced] {
        if dims.is_empty() {
            return Err(value_error(
                "unreduced OpSharding is missing tile assignment dimensions",
            ));
        }
        return Ok((dims[..dims.len() - 1].to_vec(), 1));
    }
    if subgroups.len() == 2
        && subgroups.contains(&OpShardingSubgroupType::Replicated)
        && subgroups.contains(&OpShardingSubgroupType::Unreduced)
    {
        if dims.len() < 2 {
            return Err(value_error(
                "OpSharding subgroup dimensions must contain two entries",
            ));
        }
        let rep_loc = subgroups
            .iter()
            .position(|&s| s == OpShardingSubgroupType::Replicated)
            .expect("contains Replicated");
        let tail = &dims[dims.len() - 2..];
        return Ok((dims[..dims.len() - 2].to_vec(), tail[rep_loc]));
    }
    if hlo_sharding.replicate_on_last_tile_dim {
        if dims.is_empty() {
            return Err(value_error(
                "replicated OpSharding is missing tile assignment dimensions",
            ));
        }
        return Ok((dims[..dims.len() - 1].to_vec(), dims[dims.len() - 1]));
    }
    if !subgroups.is_empty() {
        return Err(not_implemented(format!(
            "Unhandled OpSharding subgroup types: {subgroups:?}"
        )));
    }
    Ok((dims.clone(), 1))
}

/// Source `is_hlo_sharding_replicated`.
pub fn is_hlo_sharding_replicated(hc: &HloSharding) -> bool {
    hc.num_devices() == 1 || hc.is_replicated()
}

/// Source `are_hlo_shardings_equal`.
pub fn are_hlo_shardings_equal(hc1: &HloSharding, hc2: &HloSharding) -> bool {
    if is_hlo_sharding_replicated(hc1) && is_hlo_sharding_replicated(hc2) {
        return true;
    }
    hc1 == hc2
}

/// Source `op_sharding_to_indices`.
pub fn op_sharding_to_indices(
    hlo_sharding: &HloSharding,
    shape: &[usize],
    num_devices: usize,
) -> Result<Vec<Vec<DimSlice>>, CoreIrError> {
    if is_hlo_sharding_replicated(hlo_sharding) {
        return Ok(vec![vec![DimSlice::FULL; shape.len()]; num_devices]);
    }
    if num_devices != hlo_sharding.num_devices() {
        return Err(value_error(format!(
            "num_devices {num_devices} does not match sharding device count {}",
            hlo_sharding.num_devices()
        )));
    }
    let (partitions, num_replicas) = get_num_ways_dim_sharded(hlo_sharding)?;
    if partitions.len() != shape.len() {
        return Err(value_error(format!(
            "partition rank {} does not match shape rank {}",
            partitions.len(),
            shape.len()
        )));
    }
    let mut axis_indices: Vec<Vec<DimSlice>> = Vec::with_capacity(shape.len());
    for (&dim, &n_shards) in shape.iter().zip(partitions.iter()) {
        if n_shards == 1 {
            axis_indices.push(vec![DimSlice::FULL]);
        } else if n_shards > 1 {
            if dim % n_shards != 0 {
                return Err(value_error(format!(
                    "dimension {dim} is not evenly divisible by {n_shards} shards"
                )));
            }
            let shard_size = dim / n_shards;
            axis_indices.push(
                (0..n_shards)
                    .map(|i| DimSlice::range(i * shard_size, (i + 1) * shard_size))
                    .collect(),
            );
        } else {
            return Err(value_error("unrecognized number of shards: 0"));
        }
    }

    let mut out: Vec<Vec<DimSlice>> = vec![Vec::new(); num_devices];
    let mut dev_iter = hlo_sharding.tile_assignment_devices.iter().copied();
    let mut current = Vec::with_capacity(axis_indices.len());
    assign_product(&axis_indices, 0, &mut current, num_replicas, &mut dev_iter, &mut out)?;
    if dev_iter.next().is_some() {
        return Err(value_error(
            "tile_assignment_devices contains more entries than the sharding dimensions",
        ));
    }
    Ok(out)
}

fn assign_product(
    axes: &[Vec<DimSlice>],
    depth: usize,
    current: &mut Vec<DimSlice>,
    num_replicas: usize,
    dev_iter: &mut impl Iterator<Item = usize>,
    out: &mut [Vec<DimSlice>],
) -> Result<(), CoreIrError> {
    if depth == axes.len() {
        for _ in 0..num_replicas {
            let dev = dev_iter
                .next()
                .ok_or_else(|| value_error("tile_assignment_devices exhausted early"))?;
            if dev >= out.len() {
                return Err(value_error("device index out of bounds"));
            }
            out[dev] = current.clone();
        }
        return Ok(());
    }
    for &slice in &axes[depth] {
        current.push(slice);
        assign_product(axes, depth + 1, current, num_replicas, dev_iter, out)?;
        current.pop();
    }
    Ok(())
}
