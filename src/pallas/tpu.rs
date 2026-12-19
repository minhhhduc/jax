//! Port of `jax/pallas/tpu.py` (Mosaic TPU compiler params).

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TpuCompilerParams {
    pub vmem_limit_bytes: Option<u64>,
    pub dimension_semantics: Vec<String>,
}
