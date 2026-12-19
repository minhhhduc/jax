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

    pub fn is_fp8(&self) -> bool {
        self.preferred_element_type
            .as_deref()
            .is_some_and(|d| d.starts_with("f8_"))
    }
}
