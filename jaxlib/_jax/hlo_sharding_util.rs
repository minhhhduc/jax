//! Contract for `jaxlib._jax.hlo_sharding_util`.

use crate::mlir::NativeBoundaryError;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HloSharding {
    pub tile_assignment_dimensions: Vec<usize>,
    pub tile_assignment_devices: Vec<usize>,
    pub replicate_on_last_tile_dim: bool,
}

impl HloSharding {
    pub fn tiled(
        tile_assignment_dimensions: Vec<usize>,
        tile_assignment_devices: Vec<usize>,
        replicate_on_last_tile_dim: bool,
    ) -> Self {
        Self {
            tile_assignment_dimensions,
            tile_assignment_devices,
            replicate_on_last_tile_dim,
        }
    }
}

#[allow(non_snake_case)]
pub fn PartiallyReplicateTiledShardingOnDims(
    _sharding: HloSharding,
    dims: &[i64],
) -> Result<HloSharding, NativeBoundaryError> {
    if dims.iter().any(|dimension| *dimension < 0) {
        return Err(NativeBoundaryError::invalid(
            "jaxlib._jax.hlo_sharding_util.PartiallyReplicateTiledShardingOnDims",
            "dims must be non-negative",
        ));
    }
    Err(NativeBoundaryError::unsupported(
        "jaxlib._jax.hlo_sharding_util.PartiallyReplicateTiledShardingOnDims",
    ))
}
