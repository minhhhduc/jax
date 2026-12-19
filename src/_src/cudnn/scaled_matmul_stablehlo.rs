//! Port of `jax/_src/cudnn/scaled_matmul_stablehlo.py`.

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScaledMatmulConfig {
    pub preferred_element_type: Option<String>,
}
