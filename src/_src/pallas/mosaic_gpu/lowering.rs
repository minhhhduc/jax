//! Port of `jax/_src/pallas/mosaic_gpu/lowering.py` (core constants and barrier helpers).

/// Upstream `WARPGROUP_SIZE = 128`.
pub const WARPGROUP_SIZE: usize = 128;

/// Upstream `mgpu.LoweringSemantics` subset.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum LoweringSemantics {
    Lane,
    Warpgroup,
}

/// Upstream `ResourceEstimatorContext` metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResourceEstimatorContext {
    pub reduction_scratch_bytes: usize,
    pub lowering_semantics: LoweringSemantics,
}

impl ResourceEstimatorContext {
    pub fn arrival_multiplier(&self) -> usize {
        match self.lowering_semantics {
            LoweringSemantics::Lane => WARPGROUP_SIZE,
            LoweringSemantics::Warpgroup => 1,
        }
    }
}

/// Barrier descriptor matching `_get_barrier`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BarrierSpec {
    pub num_arrivals: usize,
    pub num_barriers: usize,
    pub orders_tensor_core: bool,
}

/// Exact translation of `_get_barrier` arrival/count computation.
pub fn get_barrier_spec(
    num_arrivals: usize,
    shape: &[usize],
    orders_tensor_core: bool,
    arrival_multiplier: usize,
) -> BarrierSpec {
    let num_barriers: usize = shape.iter().product();
    let effective_arrivals = if orders_tensor_core {
        num_arrivals
    } else {
        num_arrivals * arrival_multiplier
    };
    BarrierSpec {
        num_arrivals: effective_arrivals,
        num_barriers,
        orders_tensor_core,
    }
}

pub const MODULE_NAME: &str = "lowering";
