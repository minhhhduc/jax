//! Source translation of `jax/_src/pallas/mosaic_gpu/interpret/gpu_callbacks.py`
//! (frontend callback descriptors; callback execution stays native).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::pallas::mosaic_gpu::interpret::shared_memory::{
    GpuLoggingInfo, HostAllocationRequest,
};

/// The source callback token is a scalar int32.
pub const TOKEN_DTYPE: &str = "int32";
pub const TOKEN_SHAPE: &[usize] = &[];

pub fn ordering_barrier<T>(token: T) -> T {
    token
}

pub fn validate_allocation_request(request: &HostAllocationRequest) -> Result<(), CoreIrError> {
    if request.initial_ref_count == 0 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "initial_ref_count must be at least 1",
        )));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BarrierContract {
    pub num_arrivals: usize,
    pub orders_tensor_core: bool,
    pub flat_num_barriers: usize,
    pub ref_count: usize,
}

impl BarrierContract {
    pub fn validate(&self) -> Result<(), CoreIrError> {
        if self.num_arrivals == 0 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "num_arrivals must be at least 1",
            )));
        }
        if self.flat_num_barriers == 0 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "flat_num_barriers must be at least 1",
            )));
        }
        validate_allocation_request(&HostAllocationRequest {
            initial_ref_count: self.ref_count,
            ..HostAllocationRequest::default()
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallbackDescriptor {
    pub operation: String,
    pub token_dtype: &'static str,
    pub logging: Option<GpuLoggingInfo>,
}

impl CallbackDescriptor {
    pub fn new(operation: impl Into<String>, logging: Option<GpuLoggingInfo>) -> Self {
        Self {
            operation: operation.into(),
            token_dtype: TOKEN_DTYPE,
            logging,
        }
    }
}

/// Transform kinds accepted by `_validate_transforms` before a callback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuTransform {
    Indexer { dynamic: bool },
    Transpose,
    Unsupported(String),
}

/// Returns `true` if `space` is `None` or `"gmem"`.
pub fn is_gmem_memory_space(space: Option<&str>) -> bool {
    matches!(space, None | Some("gmem"))
}

/// Matches the interpreter's dynamic-index and transform validation.
pub fn validate_transforms(transforms: &[GpuTransform]) -> Result<(), CoreIrError> {
    for transform in transforms {
        match transform {
            GpuTransform::Indexer { dynamic: true } => {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    "Dynamic indexing not supported in GPU interpret mode",
                )));
            }
            GpuTransform::Indexer { dynamic: false } | GpuTransform::Transpose => {}
            GpuTransform::Unsupported(name) => {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!("Unsupported transform: {name}"),
                )));
            }
        }
    }
    Ok(())
}

pub fn validate_tma_destination(transforms: &[GpuTransform]) -> Result<(), CoreIrError> {
    if transforms
        .iter()
        .any(|transform| matches!(transform, GpuTransform::Transpose))
    {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "Transposed TMA destination not supported.",
        )));
    }
    validate_transforms(transforms)
}
