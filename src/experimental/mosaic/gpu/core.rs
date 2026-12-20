//! Source translation of `jax/experimental/mosaic/gpu/core.py`
//! (IR version and shared memory limit guard).

pub const KERNEL_NAME: &str = "core";
/// Tracks the latest Mosaic GPU IR version with a monthly delay.
pub const FWD_COMPAT_IR_VERSION: usize = 9;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SharedMemoryConfig {
    pub artificial_limit: Option<usize>,
}

impl SharedMemoryConfig {
    pub fn with_limit(limit: usize) -> Self {
        Self {
            artificial_limit: Some(limit),
        }
    }
}

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::{DType, itemsize_bits};
use crate::experimental::mosaic::gpu::utils::WARP_SIZE;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Source `Union`: an iteration order over heterogeneous members.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Union<T> {
    /// The members.
    pub members: Vec<T>,
}

impl<T> Union<T> {
    /// Iterate over the members.
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.members.iter()
    }
}

/// Source `Barrier` (Mosaic GPU).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Barrier {
    /// The arrival count.
    pub arrival_count: usize,
    /// The number of barriers.
    pub num_barriers: usize,
    /// Whether the barrier orders TensorCore operations.
    pub orders_tensor_core: bool,
}

impl Barrier {
    /// Source `__post_init__`.
    pub fn new(
        arrival_count: usize,
        num_barriers: usize,
        orders_tensor_core: bool,
    ) -> Result<Self, CoreIrError> {
        if arrival_count < 1 {
            return Err(value_error(format!(
                "Arrival count must be at least 1, but got {arrival_count}"
            )));
        }
        Ok(Self {
            arrival_count,
            num_barriers,
            orders_tensor_core,
        })
    }
}

/// One collective dimension of a [`ClusterBarrier`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CollectiveDim {
    /// A single dimension.
    Dim(String),
    /// A sequence of dimensions.
    Dims(Vec<String>),
}

/// Source `ClusterBarrier` (Mosaic GPU).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterBarrier {
    /// The collective dimensions.
    pub collective_dims: Vec<CollectiveDim>,
    /// The arrival count.
    pub arrival_count: usize,
    /// The number of barriers.
    pub num_barriers: usize,
    /// Whether the barrier orders TensorCore operations.
    pub orders_tensor_core: bool,
    /// Whether the leader tracks the barrier.
    pub leader_tracked: bool,
}

impl Default for ClusterBarrier {
    fn default() -> Self {
        Self {
            collective_dims: Vec::new(),
            arrival_count: 1,
            num_barriers: 1,
            orders_tensor_core: false,
            leader_tracked: false,
        }
    }
}

/// Source `CtaBarrier` (Mosaic GPU).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CtaBarrier {
    /// The arrival count.
    pub arrival_count: usize,
    /// The number of barriers.
    pub num_barriers: usize,
}

impl CtaBarrier {
    /// Source `__post_init__`.
    pub fn new(arrival_count: usize, num_barriers: usize) -> Result<Self, CoreIrError> {
        if arrival_count < 1 || !arrival_count.is_multiple_of(WARP_SIZE) {
            return Err(value_error(format!(
                "Arrival count must be a multiple of {WARP_SIZE}, but got {arrival_count}"
            )));
        }
        if num_barriers < 1 {
            return Err(value_error(format!(
                "Num barriers must be at least 1, but got {num_barriers}"
            )));
        }
        Ok(Self {
            arrival_count,
            num_barriers,
        })
    }
}

/// Source `TMEM`: tensor-memory allocation metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TMEM {
    /// The allocation shape.
    pub shape: (usize, usize),
    /// The element dtype.
    pub dtype: DType,
    /// The TMEM layout columns, when an explicit layout is used.
    pub layout_cols: Option<usize>,
    /// Whether the allocation is collective.
    pub collective: bool,
    /// The packing factor.
    pub packing: Option<usize>,
}

impl TMEM {
    /// Source `__post_init__`: layouts cannot be combined with packing, and
    /// layout type checks need the tcgen05 layout machinery.
    pub fn new(
        shape: (usize, usize),
        dtype: DType,
        layout_cols: Option<usize>,
        collective: bool,
        packing: Option<usize>,
    ) -> Result<Self, CoreIrError> {
        if layout_cols.is_some() {
            if packing.is_some() {
                return Err(value_error("Cannot specify both layout and packing"));
            }
            return Err(CoreIrError::UnsupportedProvider {
                operation: "mosaic_gpu.core.TMEM layout type check (tcgen05)",
            });
        }
        Ok(Self {
            shape,
            dtype,
            layout_cols,
            collective,
            packing,
        })
    }
}

/// Source `_count_buffer_bytes`.
pub fn count_buffer_bytes(shape: &[usize], dtype: DType) -> Result<usize, CoreIrError> {
    let bits = usize::from(itemsize_bits(dtype).map_err(|error| value_error(error.to_string()))?);
    Ok(shape.iter().product::<usize>() * bits / 8)
}

/// Source `is_single_process_multi_device_topology`: device-dependent.
pub fn is_single_process_multi_device_topology() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "mosaic_gpu.is_single_process_multi_device_topology (devices)",
    }
}
