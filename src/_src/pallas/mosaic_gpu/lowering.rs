//! Port of `jax/_src/pallas/mosaic_gpu/lowering.py` (core constants and barrier helpers).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::pallas::mosaic_gpu::core::SMEM_ALIGNMENT;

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

fn align_resource(value: usize, alignment: usize) -> Result<usize, CoreIrError> {
    let remainder = value % alignment;
    if remainder == 0 {
        return Ok(value);
    }
    value.checked_add(alignment - remainder).ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::OverflowError,
            "resource size exceeds usize",
        ))
    })
}

/// Source `Resources` descriptor used before native GPU lowering.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Resources {
    pub smem_scratch_bytes: usize,
    pub tmem_scratch_cols: usize,
    pub tmem_collective_scratch_cols: usize,
    pub barrier_counts: Vec<BarrierSpec>,
    pub scoped_gmem_semaphores: Vec<(Vec<String>, usize)>,
    pub use_barrier_semaphore: bool,
}

impl Resources {
    pub fn new(
        smem_scratch_bytes: usize,
        tmem_scratch_cols: usize,
        tmem_collective_scratch_cols: usize,
    ) -> Result<Self, CoreIrError> {
        Ok(Self {
            smem_scratch_bytes: align_resource(smem_scratch_bytes, SMEM_ALIGNMENT)?,
            tmem_scratch_cols: align_resource(tmem_scratch_cols, 8)?,
            tmem_collective_scratch_cols: align_resource(tmem_collective_scratch_cols, 8)?,
            ..Self::default()
        })
    }

    /// Source `Resources.__add__` for the resource fields crossing the boundary.
    pub fn add(&self, other: &Self) -> Result<Self, CoreIrError> {
        let mut out = Self::new(
            self.smem_scratch_bytes
                .checked_add(other.smem_scratch_bytes)
                .ok_or_else(|| resource_overflow())?,
            self.tmem_scratch_cols
                .checked_add(other.tmem_scratch_cols)
                .ok_or_else(|| resource_overflow())?,
            self.tmem_collective_scratch_cols
                .checked_add(other.tmem_collective_scratch_cols)
                .ok_or_else(|| resource_overflow())?,
        )?;
        out.barrier_counts = self
            .barrier_counts
            .iter()
            .chain(&other.barrier_counts)
            .copied()
            .collect();
        out.scoped_gmem_semaphores = self
            .scoped_gmem_semaphores
            .iter()
            .chain(&other.scoped_gmem_semaphores)
            .cloned()
            .collect();
        out.use_barrier_semaphore = self.use_barrier_semaphore || other.use_barrier_semaphore;
        Ok(out)
    }
}

fn resource_overflow() -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::OverflowError,
        "resource size exceeds usize",
    ))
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
