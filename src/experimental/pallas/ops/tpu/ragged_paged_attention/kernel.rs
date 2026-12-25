//! Source translation of `jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py`
//! (`DEFAULT_MASK_VALUE`, `static_validate_inputs`, and `dynamic_validate_inputs`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::{itemsize_bits, DType};

pub const KERNEL_NAME: &str = "kernel";

/// Exact value `-0.7 * float(jnp.finfo(jnp.float32).max)`.
pub const DEFAULT_MASK_VALUE: f32 = -0.7 * f32::MAX;

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

fn zero_division_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ZeroDivisionError, msg))
}

fn assertion_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::AssertionError, msg))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiPageAsyncCopyDescriptor {
    pub seq_id: usize,
    pub start_page_idx: usize,
    pub end_page_idx: usize,
    pub num_pages: usize,
}

impl MultiPageAsyncCopyDescriptor {
    /// Frontend descriptor for the source ragged page-copy class.
    pub fn new(
        seq_id: usize,
        max_num_seqs: usize,
        start_page_idx: usize,
        end_page_idx: usize,
        num_pages: usize,
    ) -> Result<Self, CoreIrError> {
        if seq_id >= max_num_seqs || start_page_idx > end_page_idx {
            return Err(value_error("invalid ragged page-copy descriptor"));
        }
        Ok(Self {
            seq_id,
            start_page_idx,
            end_page_idx,
            num_pages,
        })
    }
}

/// Source `get_dtype_packing(dtype)` for XLA head packing.
pub fn get_dtype_packing(dtype: DType) -> Result<usize, CoreIrError> {
    // The local metadata catalog stores bfloat16 as a 32-bit host scalar; JAX's
    // XLA packing contract is its 16-bit storage width.
    let bits = if dtype == DType::Bfloat16 {
        16
    } else {
        usize::from(itemsize_bits(dtype).map_err(|error| value_error(error.to_string()))?)
    };
    if bits == 0 || 32 % bits != 0 {
        return Err(value_error(format!("unsupported dtype packing for {dtype}")));
    }
    Ok(32 / bits)
}

fn can_be_xla_fully_tiled(value: usize, packing: usize) -> bool {
    if !value.is_multiple_of(packing) {
        return false;
    }
    let tiled = value / packing;
    matches!(tiled, 1 | 2 | 4 | 8) || tiled.is_multiple_of(8)
}

/// Source `get_min_heads_per_blk`, without querying a device or launching XLA.
pub fn get_min_heads_per_blk(
    num_q_heads: usize,
    num_combined_kv_heads: usize,
    q_dtype: DType,
    kv_dtype: DType,
) -> Result<(usize, usize), CoreIrError> {
    let q_packing = get_dtype_packing(q_dtype)?;
    let kv_packing = get_dtype_packing(kv_dtype)?;
    if !can_be_xla_fully_tiled(num_combined_kv_heads, kv_packing) {
        return Err(value_error(format!(
            "Not implemented: num_combined_kv_heads={num_combined_kv_heads} can not be XLA fully tiled."
        )));
    }
    if !num_combined_kv_heads.is_multiple_of(2) {
        return Err(assertion_error("num_combined_kv_heads must be even"));
    }
    let num_kv_heads = num_combined_kv_heads / 2;
    if num_kv_heads == 0 {
        return Err(zero_division_error("integer division or modulo by zero"));
    }
    if !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(assertion_error("num_q_heads must be divisible by num_kv_heads"));
    }
    let ratio = num_q_heads / num_kv_heads;
    let max_combined_kv_tiling = 8 * kv_packing;
    let min_combined_kv_heads = if num_combined_kv_heads.is_multiple_of(max_combined_kv_tiling) {
        max_combined_kv_tiling
    } else {
        num_combined_kv_heads
    };
    let min_q_heads = min_combined_kv_heads / 2 * ratio;
    Ok(if can_be_xla_fully_tiled(min_q_heads, q_packing) {
        (min_q_heads, min_combined_kv_heads)
    } else {
        (num_q_heads, num_combined_kv_heads)
    })
}

fn py_shape(shape: &[usize]) -> String {
    match shape {
        [] => "()".to_owned(),
        [d] => format!("({d},)"),
        dims => format!(
            "({})",
            dims.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn static_validate_inputs(
    q_shape: (usize, usize, usize),
    kv_pages_shape: (usize, usize, usize, usize),
    kv_lens_shape: &[usize],
    kv_lens_dtype: DType,
    page_indices_shape: (usize, usize),
    page_indices_dtype: DType,
    cu_q_lens_shape: &[usize],
    cu_q_lens_dtype: DType,
    num_seqs_shape: &[usize],
    sliding_window: Option<isize>,
    soft_cap: Option<f64>,
    num_kv_pages_per_block: Option<usize>,
    num_queries_per_block: Option<isize>,
    vmem_limit_bytes: Option<isize>,
) -> Result<(), CoreIrError> {
    let (_, num_q_heads, head_dim) = q_shape;
    let (_, _, num_combined_kv_heads, head_dim_k) = kv_pages_shape;
    if !num_combined_kv_heads.is_multiple_of(2) {
        return Err(assertion_error("num_combined_kv_heads must be even"));
    }
    let num_kv_heads = num_combined_kv_heads / 2;
    let (max_num_seqs, pages_per_seq) = page_indices_shape;

    if num_seqs_shape != [1] {
        return Err(value_error(format!(
            "num_seqs.shape={} must be (1,)",
            py_shape(num_seqs_shape)
        )));
    }
    if head_dim_k != head_dim {
        return Err(value_error(format!(
            "Q head_dim {head_dim} must be the same as that of K/V {head_dim_k}."
        )));
    }
    if kv_lens_shape != [max_num_seqs] {
        return Err(value_error(format!(
            "Expected kv_lens.shape={} to be ({max_num_seqs},) where `max_num_seqs` is `page_indices.shape[0]`.",
            py_shape(kv_lens_shape)
        )));
    }
    let expected_cu_q_lens_len = max_num_seqs
        .checked_add(1)
        .ok_or_else(|| value_error("cu_q_lens shape exceeds host limits"))?;
    if cu_q_lens_shape != [expected_cu_q_lens_len] {
        return Err(value_error(format!(
            "Expected cu_q_lens.shape={} to be ({expected_cu_q_lens_len},)  where `max_num_seqs` is `page_indices.shape[0]`.",
            py_shape(cu_q_lens_shape)
        )));
    }
    if kv_lens_dtype != DType::Int32
        || page_indices_dtype != DType::Int32
        || cu_q_lens_dtype != DType::Int32
    {
        return Err(value_error(format!(
            "The dtype of `kv_lens`, `page_indices`, and `cu_q_lens` must be int32. Got kv_lens.dtype=dtype('{}'), page_indices.dtype=dtype('{}'), cu_q_lens.dtype=dtype('{}').",
            kv_lens_dtype.name(),
            page_indices_dtype.name(),
            cu_q_lens_dtype.name(),
        )));
    }
    if num_kv_heads == 0 {
        return Err(zero_division_error("integer division or modulo by zero"));
    }
    if !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(value_error(format!(
            "num_q_heads={num_q_heads} must be divisible by num_kv_heads={num_kv_heads}"
        )));
    }
    if let Some(sw) = sliding_window {
        if sw <= 0 {
            return Err(value_error(format!("sliding_window={sw} must be positive.")));
        }
    }
    if let Some(sc) = soft_cap {
        if sc == 0.0 {
            let repr = if sc.is_sign_negative() { "-0.0" } else { "0.0" };
            return Err(value_error(format!("soft_cap={repr} must not be 0.0.")));
        }
    }
    if let Some(np) = num_kv_pages_per_block {
        if np == 0 || np > pages_per_seq {
            return Err(value_error(format!(
                "num_kv_pages_per_block={np} must be in range (0, {pages_per_seq}]."
            )));
        }
    }
    if let Some(nq) = num_queries_per_block {
        if nq <= 0 {
            return Err(value_error(format!(
                "num_queries_per_block={nq} must be positive."
            )));
        }
    }
    if let Some(vb) = vmem_limit_bytes {
        if vb <= 0 {
            return Err(value_error(format!(
                "vmem_limit_bytes={vb} must be positive."
            )));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RaggedAttentionContract {
    pub q_shape: (usize, usize, usize),
    pub kv_pages_shape: (usize, usize, usize, usize),
    pub num_q_heads_per_blk: usize,
    pub num_combined_kv_heads_per_blk: usize,
}

/// Builds the static frontend descriptor used by `ragged_paged_attention`.
#[allow(clippy::too_many_arguments)]
pub fn build_ragged_attention_contract(
    q_shape: (usize, usize, usize),
    kv_pages_shape: (usize, usize, usize, usize),
    kv_lens_shape: &[usize],
    kv_lens_dtype: DType,
    page_indices_shape: (usize, usize),
    page_indices_dtype: DType,
    cu_q_lens_shape: &[usize],
    cu_q_lens_dtype: DType,
    num_seqs_shape: &[usize],
    q_dtype: DType,
    kv_dtype: DType,
    sliding_window: Option<isize>,
    soft_cap: Option<f64>,
    num_kv_pages_per_block: Option<usize>,
    num_queries_per_block: Option<isize>,
    vmem_limit_bytes: Option<isize>,
) -> Result<RaggedAttentionContract, CoreIrError> {
    static_validate_inputs(
        q_shape,
        kv_pages_shape,
        kv_lens_shape,
        kv_lens_dtype,
        page_indices_shape,
        page_indices_dtype,
        cu_q_lens_shape,
        cu_q_lens_dtype,
        num_seqs_shape,
        sliding_window,
        soft_cap,
        num_kv_pages_per_block,
        num_queries_per_block,
        vmem_limit_bytes,
    )?;
    let (num_q_heads_per_blk, num_combined_kv_heads_per_blk) = get_min_heads_per_blk(
        q_shape.1,
        kv_pages_shape.2,
        q_dtype,
        kv_dtype,
    )?;
    Ok(RaggedAttentionContract {
        q_shape,
        kv_pages_shape,
        num_q_heads_per_blk,
        num_combined_kv_heads_per_blk,
    })
}

/// Validates runtime sequence counts, page counts, and query/KV lengths.
pub fn dynamic_validate_inputs(
    max_num_batched_tokens: usize,
    page_size: usize,
    max_num_seqs: usize,
    pages_per_seq: usize,
    kv_lens: &[usize],
    cu_q_lens: &[usize],
    num_seqs: usize,
) -> Result<(), CoreIrError> {
    if page_size == 0 {
        return Err(zero_division_error("integer division or modulo by zero"));
    }
    if kv_lens.len() != max_num_seqs {
        return Err(value_error(format!(
            "kv_lens must contain exactly {max_num_seqs} sequence lengths"
        )));
    }
    let required_cu_q_lens_len = max_num_seqs
        .checked_add(1)
        .ok_or_else(|| value_error("cu_q_lens shape exceeds host limits"))?;
    if cu_q_lens.len() != required_cu_q_lens_len {
        return Err(value_error(format!(
            "cu_q_lens must contain exactly {required_cu_q_lens_len} cumulative lengths"
        )));
    }
    if num_seqs > max_num_seqs {
        return Err(value_error(format!(
            "num_seqs[0]={num_seqs} must be less or equal to max_num_seqs={max_num_seqs}"
        )));
    }
    let max_kv_len = kv_lens.iter().copied().max().unwrap_or(0);
    let min_pages_per_seq = max_kv_len.div_ceil(page_size);
    if pages_per_seq < min_pages_per_seq {
        return Err(value_error(format!(
            "pages_per_seq={pages_per_seq} must be greater or equal to min_pages_per_seq={min_pages_per_seq} given max_kv_len={max_kv_len} and page_size={page_size}."
        )));
    }
    if cu_q_lens[num_seqs] > max_num_batched_tokens {
        return Err(value_error(format!(
            "Total q tokens {} must be less or equal to max_num_batched_tokens={max_num_batched_tokens}.",
            cu_q_lens[num_seqs]
        )));
    }
    for i in 0..num_seqs {
        let q_len = cu_q_lens[i + 1].saturating_sub(cu_q_lens[i]);
        let kv_len = kv_lens[i];
        if q_len > kv_len {
            return Err(value_error(format!(
                "q_len={q_len} must be less or equal to kv_len={kv_len} at sequence {i}."
            )));
        }
    }
    Ok(())
}
