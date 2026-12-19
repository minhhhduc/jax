//! Port of `jax/pallas/mosaic_gpu.py` (Mosaic GPU compiler params).

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MosaicGpuCompilerParams {
    pub num_stages: usize,
    pub dimension_semantics: Vec<String>,
}
