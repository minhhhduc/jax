//! Source translation of `jax/experimental/pallas/ops/tpu/flash_attention.py`
//! (constants and `BlockSizes` validation).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const KERNEL_NAME: &str = "flash_attention";
pub const DEFAULT_MASK_VALUE: f32 = -0.7 * f32::MAX;
pub const NUM_LANES: usize = 128;
pub const NUM_SUBLANES: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentIds {
    pub q_shape: Vec<usize>,
    pub kv_shape: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FlashAttentionContract {
    pub q_shape: Vec<usize>,
    pub k_shape: Vec<usize>,
    pub v_shape: Vec<usize>,
    pub bias_shape: Option<Vec<usize>>,
    pub segment_ids: Option<SegmentIds>,
    pub causal: bool,
    pub sm_scale: f64,
    pub block_sizes: BlockSizes,
    pub debug: bool,
}

fn verify_major_minor(
    prefix: &str,
    suffix: &str,
    major: usize,
    minor: usize,
) -> Result<(), CoreIrError> {
    if minor > major {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "{prefix}{suffix}={minor} should be smaller than {prefix}_major{suffix}={major}"
            ),
        )));
    }
    if minor == 0 || !major.is_multiple_of(minor) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("{prefix}{suffix}={minor} should divide {prefix}_major{suffix}={major}"),
        )));
    }
    Ok(())
}

/// Exact translation of `BlockSizes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockSizes {
    pub block_q: usize,
    pub block_k_major: usize,
    pub block_k: usize,
    pub block_b: usize,
    pub block_q_major_dkv: Option<usize>,
    pub block_k_major_dkv: Option<usize>,
    pub block_k_dkv: Option<usize>,
    pub block_q_dkv: Option<usize>,
    pub block_k_major_dq: Option<usize>,
    pub block_k_dq: Option<usize>,
    pub block_q_dq: Option<usize>,
}

impl BlockSizes {
    /// Source `BlockSizes.get_default`.
    pub const fn get_default(
        _batch_size: usize,
        _num_heads: usize,
        _q_seq_len: usize,
        _kv_len: usize,
        _d_model: usize,
    ) -> Self {
        Self {
            block_q: 128,
            block_k_major: 128,
            block_k: 128,
            block_b: 1,
            block_q_major_dkv: Some(128),
            block_k_major_dkv: Some(128),
            block_k_dkv: Some(128),
            block_q_dkv: Some(128),
            block_k_major_dq: Some(128),
            block_k_dq: Some(128),
            block_q_dq: Some(128),
        }
    }

    pub fn validate(&self) -> Result<(), CoreIrError> {
        verify_major_minor("block_k", "", self.block_k_major, self.block_k)?;
        if let (Some(maj), Some(min)) = (self.block_q_major_dkv, self.block_q_dkv) {
            verify_major_minor("block_q", "_dkv", maj, min)?;
        }
        if let (Some(maj), Some(min)) = (self.block_k_major_dkv, self.block_k_dkv) {
            verify_major_minor("block_k", "_dkv", maj, min)?;
        }
        if let (Some(maj), Some(min)) = (self.block_k_major_dq, self.block_k_dq) {
            verify_major_minor("block_k", "_dq", maj, min)?;
        }
        Ok(())
    }

    pub fn has_backward_blocks(&self) -> bool {
        self.block_q_major_dkv.is_some()
            && self.block_k_major_dkv.is_some()
            && self.block_k_dkv.is_some()
            && self.block_q_dkv.is_some()
            && self.block_k_major_dq.is_some()
            && self.block_k_dq.is_some()
            && self.block_q_dq.is_some()
    }
}

/// Validate the public Q/K/V, bias, and segment-id shape contract before the
/// native flash-attention launcher is selected.
pub fn validate_attention_contract(
    q_shape: &[usize],
    k_shape: &[usize],
    v_shape: &[usize],
    bias_shape: Option<&[usize]>,
    q_segment_shape: Option<&[usize]>,
    kv_segment_shape: Option<&[usize]>,
) -> Result<(usize, usize, usize, usize, usize), CoreIrError> {
    let [batch_size, num_heads, q_seq_len, d_model] = q_shape else {
        return Err(value_error(format!(
            "Expected rank-4 Q shape, got {q_shape:?}"
        )));
    };
    let [batch_size_k, num_heads_k, kv_seq_len, d_model_k] = k_shape else {
        return Err(value_error(format!(
            "Expected rank-4 K shape, got {k_shape:?}"
        )));
    };
    let [batch_size_v, num_heads_v, kv_seq_len_v, d_model_v] = v_shape else {
        return Err(value_error(format!(
            "Expected rank-4 V shape, got {v_shape:?}"
        )));
    };
    if batch_size != batch_size_k || batch_size != batch_size_v {
        return Err(value_error(format!(
            "Batch size mismatch: got {batch_size}, {batch_size_k} and {batch_size_v} (for q, k, v respectively)"
        )));
    }
    if num_heads != num_heads_k || num_heads != num_heads_v {
        return Err(value_error(format!(
            "Head count mismatch: got {num_heads}, {num_heads_k}, {num_heads_v}"
        )));
    }
    if d_model != d_model_k {
        return Err(value_error(format!(
            "Model dimension mismatch: got {d_model} and {d_model_k} (for q and k respectively)"
        )));
    }
    if d_model != d_model_v {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "V model dimension unequal to KV model dimension unsupported",
        )));
    }
    if kv_seq_len != kv_seq_len_v {
        return Err(value_error(format!(
            "KV sequence length mismatch: got {kv_seq_len} and {kv_seq_len_v}"
        )));
    }
    if let Some(shape) = bias_shape {
        let expected = [*batch_size, *num_heads, *q_seq_len, *kv_seq_len];
        if shape != expected {
            return Err(value_error(format!(
                "Attention bias shape mismatch: expected {expected:?}, got {shape:?}"
            )));
        }
    }
    if let Some(shape) = q_segment_shape {
        let expected = [*batch_size, *q_seq_len];
        if shape != expected {
            return Err(value_error(format!(
                "Q segment ids shape mismatch: expected {expected:?}, got {shape:?}"
            )));
        }
    }
    if let Some(shape) = kv_segment_shape {
        let expected = [*batch_size, *kv_seq_len];
        if shape != expected {
            return Err(value_error(format!(
                "KV segment ids shape mismatch: expected {expected:?}, got {shape:?}"
            )));
        }
    }
    Ok((*batch_size, *num_heads, *q_seq_len, *kv_seq_len, *d_model))
}

/// Builds the public `flash_attention` descriptor without selecting a native kernel.
#[allow(clippy::too_many_arguments)]
pub fn build_flash_attention_contract(
    q_shape: &[usize],
    k_shape: &[usize],
    v_shape: &[usize],
    bias_shape: Option<&[usize]>,
    segment_shapes: Option<(&[usize], &[usize])>,
    causal: bool,
    sm_scale: f64,
    block_sizes: Option<BlockSizes>,
    debug: bool,
) -> Result<FlashAttentionContract, CoreIrError> {
    let (batch_size, num_heads, q_seq_len, kv_seq_len, d_model) = validate_attention_contract(
        q_shape,
        k_shape,
        v_shape,
        bias_shape,
        segment_shapes.map(|(q, _)| q),
        segment_shapes.map(|(_, kv)| kv),
    )?;
    let block_sizes = block_sizes.unwrap_or(BlockSizes::get_default(
        batch_size,
        num_heads,
        q_seq_len,
        kv_seq_len,
        d_model,
    ));
    block_sizes.validate()?;
    Ok(FlashAttentionContract {
        q_shape: q_shape.to_vec(),
        k_shape: k_shape.to_vec(),
        v_shape: v_shape.to_vec(),
        bias_shape: bias_shape.map(<[usize]>::to_vec),
        segment_ids: segment_shapes.map(|(q, kv)| SegmentIds {
            q_shape: q.to_vec(),
            kv_shape: kv.to_vec(),
        }),
        causal,
        sm_scale,
        block_sizes,
        debug,
    })
}

/// Source `_verify_block` helper.
pub fn verify_block(
    block_name: &str,
    dim_name: &str,
    block: usize,
    dim: usize,
    should_divide: bool,
) -> Result<(), CoreIrError> {
    if block > dim {
        return Err(value_error(format!(
            "{block_name}={block} should be smaller or equal to {dim_name}={dim}"
        )));
    }
    if should_divide && (block == 0 || !dim.is_multiple_of(block)) {
        return Err(value_error(format!(
            "{dim_name}={dim} should be divisible by {block_name}={block}"
        )));
    }
    Ok(())
}

/// Source `below_or_on_diag` helper used by the causal kernel planner.
pub fn below_or_on_diag(r: usize, r_blk_size: usize, c: usize, c_blk_size: usize) -> bool {
    (r + 1) * r_blk_size - 1 > c * c_blk_size
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}
