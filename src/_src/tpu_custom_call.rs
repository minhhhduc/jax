//! Port of `jax/_src/tpu_custom_call.py` (Mosaic TPU custom call options).

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TpuCustomCallOptions {
    pub cost_estimate_flops: Option<u64>,
    pub vmem_limit_bytes: Option<u64>,
    pub has_side_effects: bool,
}

impl Default for TpuCustomCallOptions {
    fn default() -> Self {
        Self {
            cost_estimate_flops: None,
            vmem_limit_bytes: None,
            has_side_effects: false,
        }
    }
}
