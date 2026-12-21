//! Source translation of `jax/_src/pallas/mosaic_gpu/interpret/gpu_callbacks.py`
//! (frontend callback descriptors; callback execution stays native).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// The source callback token is a scalar int32.
pub const TOKEN_DTYPE: &str = "int32";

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
