//! Port of `jax/_src/cudnn/scaled_matmul_stablehlo.py`.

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
}
