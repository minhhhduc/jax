//! Source translation of `jax/experimental/pallas/ops/gpu/attention_mgpu.py`
//! (`TuningConfig` and input validation).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

pub const KERNEL_NAME: &str = "attention_mgpu";

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

/// Exact translation of `TuningConfig`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TuningConfig {
    pub block_q: usize,
    pub block_kv: usize,
    pub max_concurrent_steps: usize,
    pub use_schedule_barrier: bool,
    pub causal: bool,
    pub compute_wgs_bwd: usize,
    pub block_q_dkv: Option<usize>,
    pub block_kv_dkv: Option<usize>,
    pub block_q_dq: Option<usize>,
    pub block_kv_dq: Option<usize>,
}

impl TuningConfig {
    pub fn validate(&self) -> Result<(), CoreIrError> {
        if !self.block_q.is_multiple_of(64) {
            return Err(value_error(format!(
                "block_q={} must be a multiple of 64",
                self.block_q
            )));
        }
        if !self.block_kv.is_multiple_of(64) {
            return Err(value_error(format!(
                "block_kv={} must be a multiple of 64",
                self.block_kv
            )));
        }
        if self.max_concurrent_steps < 2 {
            return Err(value_error(format!(
                "max_concurrent_steps={} must be at least 2",
                self.max_concurrent_steps
            )));
        }
        let bwd = [
            self.block_q_dkv,
            self.block_kv_dkv,
            self.block_q_dq,
            self.block_kv_dq,
        ];
        let any_set = bwd.iter().any(Option::is_some);
        let all_set = bwd.iter().all(Option::is_some);
        if any_set && !all_set {
            return Err(value_error(
                "Backward block sizes (block_q_dkv, block_kv_dkv, block_q_dq, block_kv_dq) must either all be specified or all be None.",
            ));
        }
        Ok(())
    }

    pub fn has_backward_blocks(&self) -> bool {
        self.block_q_dkv.is_some()
    }
}

/// Derived launch parameters after the public input/config contract passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionPlan {
    pub q_heads_per_kv_head: usize,
    pub max_concurrent_steps: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionCallOptions {
    pub causal: bool,
    pub save_residuals: bool,
    pub cuda_runtime_version: Option<u32>,
}

pub fn validate_attention_call(
    q_shape: &[usize],
    k_shape: &[usize],
    v_shape: &[usize],
    q_dtype: DType,
    k_dtype: DType,
    v_dtype: DType,
    config: &TuningConfig,
    options: AttentionCallOptions,
) -> Result<AttentionPlan, CoreIrError> {
    if let Some(version) = options.cuda_runtime_version {
        validate_causal_cuda_runtime(options.causal, version)?;
    }
    validate_attention_plan(q_shape, k_shape, v_shape, q_dtype, k_dtype, v_dtype, config)
}

/// Validates FlashAttention3 forward input shapes and dtypes.
pub fn validate_attention_inputs(
    q_shape: &[usize],
    k_shape: &[usize],
    v_shape: &[usize],
    q_dtype: DType,
    k_dtype: DType,
    v_dtype: DType,
) -> Result<(), CoreIrError> {
    if q_shape.len() != 4 || k_shape.len() != 4 || v_shape.len() != 4 {
        return Err(value_error(format!(
            "q, k, and v should all be 4D, got: {}, {}, {}",
            q_shape.len(),
            k_shape.len(),
            v_shape.len()
        )));
    }
    let kv_shape = [q_shape[0], k_shape[1], k_shape[2], q_shape[3]];
    if k_shape != kv_shape || v_shape != kv_shape {
        return Err(value_error(format!(
            "Expected k and v shapes to be {kv_shape:?} (inferred from q)"
        )));
    }
    if q_dtype != k_dtype || q_dtype != v_dtype {
        return Err(value_error(format!(
            "q, k, and v should all have the same dtype, got: {q_dtype:?}, {k_dtype:?}, {v_dtype:?}"
        )));
    }
    if k_shape[2] == 0 || !q_shape[2].is_multiple_of(k_shape[2]) {
        return Err(value_error(format!(
            "num_q_heads={} must be divisible by num_kv_heads={}",
            q_shape[2], k_shape[2]
        )));
    }
    if !q_shape[3].is_multiple_of(64) {
        return Err(value_error(format!(
            "head_dim={} must be divisible by 64",
            q_shape[3]
        )));
    }
    if !matches!(q_dtype, DType::Float16 | DType::Bfloat16) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("Only f16 and bf16 are supported, got dtype: {q_dtype:?}"),
        )));
    }
    Ok(())
}

/// Validate the forward launcher contract and derive its pipeline parameters.
pub fn validate_attention_plan(
    q_shape: &[usize],
    k_shape: &[usize],
    v_shape: &[usize],
    q_dtype: DType,
    k_dtype: DType,
    v_dtype: DType,
    config: &TuningConfig,
) -> Result<AttentionPlan, CoreIrError> {
    validate_attention_inputs(q_shape, k_shape, v_shape, q_dtype, k_dtype, v_dtype)?;
    config.validate()?;
    let block_kv = config.block_kv;
    let kv_seq_len = k_shape[1];
    if block_kv == 0 || !kv_seq_len.is_multiple_of(block_kv) {
        return Err(value_error(format!(
            "kv_seq_len={kv_seq_len} must be a multiple of block_kv={block_kv}"
        )));
    }
    Ok(AttentionPlan {
        q_heads_per_kv_head: q_shape[2] / k_shape[2],
        max_concurrent_steps: config.max_concurrent_steps.min(kv_seq_len / block_kv),
    })
}

/// Preserve the source ptxas workaround at the native runtime boundary.
pub fn validate_causal_cuda_runtime(
    causal: bool,
    cuda_runtime_version: u32,
) -> Result<(), CoreIrError> {
    if causal && (12080..12091).contains(&cuda_runtime_version) {
        return Err(value_error(
            "Causal masking not supported with cuda versions between 12.8.0 and 12.9.1 due to a ptxas miscompilation.",
        ));
    }
    Ok(())
}
