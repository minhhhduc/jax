//! Port of `jax/_src/cudnn/scaled_matmul_stablehlo.py`.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Upstream `block_scaled_dot_name = "__op$block_scaled_dot"`.
pub const BLOCK_SCALED_DOT_NAME: &str = "__op$block_scaled_dot";

/// Upstream `BlockScaleConfig` descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockScaleConfig {
    pub mode: String,
    pub block_size: usize,
    pub data_type: String,
    pub scale_type: String,
    pub infer_only: bool,
}

/// Upstream `default_layouts(*shapes)` returning reversed axis order per shape.
pub fn default_layouts(shapes: &[&[usize]]) -> Vec<Vec<usize>> {
    shapes
        .iter()
        .map(|s| (0..s.len()).rev().collect())
        .collect()
}

/// Upstream `element_type_to_backend_config_type(dtype)`.
pub fn element_type_to_backend_config_type(dtype: &str) -> Result<&'static str, CoreIrError> {
    match dtype {
        "bf16" | "bfloat16" => Ok("BF16"),
        "f16" | "float16" => Ok("F16"),
        "f32" | "float32" => Ok("F32"),
        other => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::KeyError,
            format!("Unsupported backend config element type: {other}"),
        ))),
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScaledMatmulConfig {
    pub preferred_element_type: Option<String>,
}

impl ScaledMatmulConfig {
    pub fn with_dtype(dtype: impl Into<String>) -> Self {
        Self {
            preferred_element_type: Some(dtype.into()),
        }
    }

    pub fn is_fp8(&self) -> bool {
        self.preferred_element_type
            .as_deref()
            .is_some_and(|d| d.starts_with("f8_"))
    }
}
