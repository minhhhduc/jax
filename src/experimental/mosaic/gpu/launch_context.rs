//! Source translation of `jax/experimental/mosaic/gpu/launch_context.py`
//! (constants, TMA reduction ops, and attribute keys).

pub const TMA_DESCRIPTOR_BYTES: usize = 128;
pub const TMA_DESCRIPTOR_ALIGNMENT: usize = 64;
pub const HBM_ALIGNMENT: usize = 256;
pub const COLLECTIVE_METADATA_SIZE: usize = 4;
pub const MAX_BARRIER_SEMAPHORES: usize = 1024;
pub const MAX_COLLECTIVE_IDS: usize = 32;

pub const COLLECTIVE_ATTR: &str = "mosaic_gpu.collective_metadata_used";
pub const KERNEL_ARG_ID_ATTR: &str = "mosaic_gpu.from_kernel_arg_idx";
pub const ORIGINAL_KERNEL_ARG_ATTR: &str = "mosaic_gpu.original_kernel_arg";
pub const DEVICE_ID_ATTR: &str = "mosaic_gpu.device_id_load";
pub const USES_MULTIMEM_ATTR: &str = "mosaic_gpu.multimem_used";
pub const SYMMETRIC_MEMORY_ARGS_ATTR: &str = "mosaic_gpu.symmetric_memory_args";

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LaunchContext {
    pub grid: [usize; 3],
}

/// Exact translation of `_reduction_op_to_ptx`.
pub fn reduction_op_to_ptx(reduction_op: &str) -> &str {
    let len = reduction_op.len();
    if len > 3 {
        &reduction_op[len - 3..]
    } else {
        reduction_op
    }
}

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::{DType, DTypeKind, itemsize_bits};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Source `GlobalBroadcast` / `GLOBAL_BROADCAST`: the broadcast peer marker.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GlobalBroadcast;

/// Source `CopyPartition`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyPartition {
    /// The copy is partitioned along `axis`.
    Partitioned {
        /// The partitioned axis.
        axis: usize,
    },
    /// The copy is replicated.
    Replicated,
}

/// Source `Rounding` (launch-context version).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rounding {
    /// Round up.
    Up,
    /// Round down.
    Down,
}

/// Source `AsyncCopyImplementation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsyncCopyImplementation {
    /// TMA async copies.
    Tma,
    /// cp.async copies.
    CpAsync,
}

/// Source `OOBFillMode` (discriminants preserved).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OOBFillMode {
    /// Undefined behaviour.
    Undefined,
    /// Promise in bounds.
    PromiseInBounds,
    /// Fill with zeros.
    Zeros,
}

impl OOBFillMode {
    /// The source `IntEnum` value.
    pub const fn value(self) -> u8 {
        match self {
            Self::Undefined => 0,
            Self::PromiseInBounds => 1,
            Self::Zeros => 2,
        }
    }
}

/// Source `get_collective_metadata_size`.
pub fn get_collective_metadata_size(num_params: usize, num_peers: usize) -> usize {
    COLLECTIVE_METADATA_SIZE + num_peers * num_params + num_params
}

/// Source `_is_tma_reduction_op_supported`.
pub fn is_tma_reduction_op_supported(
    reduction_op: Option<&str>,
    dtype: DType,
) -> bool {
    let Some(reduction_op) = reduction_op else {
        return true;
    };
    match reduction_op {
        "add" => matches!(
            dtype,
            DType::Float16 | DType::Float32 | DType::Bfloat16 | DType::Int32 | DType::Int64
        ),
        "max" | "min" => matches!(dtype, DType::Float16 | DType::Bfloat16),
        "umax" | "umin" | "smax" | "smin" => {
            matches!(dtype, DType::Int32 | DType::Int64)
        }
        "inc" | "dec" => dtype == DType::Int32,
        "and" | "or" | "xor" => matches!(dtype, DType::Int32 | DType::Int64),
        _ => false,
    }
}

/// Source `_tma_dma_type`.
pub fn tma_dma_type(
    dtype: DType,
    reduction_op: Option<&str>,
) -> Result<i64, CoreIrError> {
    let signed_minmax = matches!(reduction_op, Some("smin") | Some("smax"));
    match dtype.kind() {
        DTypeKind::SignedInteger | DTypeKind::UnsignedInteger => {
            let bitwidth = itemsize_bits(dtype)
                .map_err(|error| value_error(error.to_string()))?;
            let tma_dtype = match bitwidth {
                2 | 4 | 8 => 1,
                16 => 2,
                32 => {
                    if signed_minmax {
                        9
                    } else {
                        3
                    }
                }
                64 => {
                    if signed_minmax {
                        10
                    } else {
                        4
                    }
                }
                other => {
                    return Err(value_error(format!(
                        "Unsupported integer bitwidth: {other}"
                    )));
                }
            };
            Ok(tma_dtype)
        }
        DTypeKind::Bool => Err(value_error(
            "Unsupported integer bitwidth: 1".to_owned(),
        )),
        _ => match dtype {
            DType::Float16 => Ok(5),
            DType::Float32 => Ok(6),
            DType::Bfloat16 => Ok(7),
            // Narrow floats are treated as integers.
            DType::Float8E5M2
            | DType::Float8E4M3Fn
            | DType::Float8E8M0Fnu
            | DType::Float4E2M1Fn
            | DType::Float8E5M3Fnu => Ok(1),
            _ => Err(value_error(format!("unsupported TMA dtype {dtype}"))),
        },
    }
}
