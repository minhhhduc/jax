//! Source translation of `jax/experimental/pallas/ops/tpu/paged_attention/paged_attention_kernel.py`
//! (`DEFAULT_MASK_VALUE` and host-side input validation).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

pub const KERNEL_NAME: &str = "paged_attention_kernel";

/// Exact value `-0.7 * float(np.finfo(np.float32).max)`.
pub const DEFAULT_MASK_VALUE: f32 = -0.7 * f32::MAX;

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

fn zero_division_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ZeroDivisionError, msg))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MegacoreMode {
    None,
    Batch,
    KvHead,
}

impl MegacoreMode {
    /// Parses the source `megacore_mode` static argument.
    pub fn parse(value: Option<&str>) -> Result<Self, CoreIrError> {
        match value {
            None => Ok(Self::None),
            Some("kv_head") => Ok(Self::KvHead),
            Some("batch") => Ok(Self::Batch),
            Some(_) => Err(value_error(
                "megacore_mode must be one of ['kv_head', 'batch', None]",
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiPageAsyncCopyDescriptor {
    pub page_indices_start_offset: usize,
    pub num_pages_to_load: usize,
    pub head_index: Option<usize>,
}

impl MultiPageAsyncCopyDescriptor {
    /// Frontend descriptor for the source async page-copy class.
    pub fn new(
        page_indices_len: usize,
        page_indices_start_offset: usize,
        num_pages_to_load: usize,
        head_index: Option<usize>,
    ) -> Result<Self, CoreIrError> {
        let end = page_indices_start_offset
            .checked_add(num_pages_to_load)
            .ok_or_else(|| value_error("page copy range overflows host limits"))?;
        if end > page_indices_len {
            return Err(value_error("page copy range exceeds page_indices"));
        }
        Ok(Self {
            page_indices_start_offset,
            num_pages_to_load,
            head_index,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedAttentionContract {
    pub q_shape: (usize, usize, usize),
    pub k_pages_shape: (usize, usize, usize, usize),
    pub v_pages_shape: (usize, usize, usize, usize),
    pub lengths_shape: Vec<usize>,
    pub page_indices_shape: (usize, usize),
    pub pages_per_compute_block: usize,
    pub megacore_mode: MegacoreMode,
    pub num_cores: usize,
    pub num_groups: usize,
}

/// Validates paged attention inputs and returns `(num_cores, num_groups)`.
#[allow(clippy::too_many_arguments)]
pub fn validate_paged_attention_inputs(
    q_shape: (usize, usize, usize),
    k_pages_shape: (usize, usize, usize, usize),
    v_pages_shape: (usize, usize, usize, usize),
    lengths_shape: &[usize],
    lengths_dtype: DType,
    page_indices_shape: (usize, usize),
    pages_per_compute_block: usize,
    megacore_mode: MegacoreMode,
) -> Result<(usize, usize), CoreIrError> {
    let contract = build_paged_attention_contract(
        q_shape,
        k_pages_shape,
        v_pages_shape,
        lengths_shape,
        lengths_dtype,
        page_indices_shape,
        pages_per_compute_block,
        megacore_mode,
    )?;
    Ok((contract.num_cores, contract.num_groups))
}

/// Builds the source `paged_attention` frontend contract without launching a kernel.
#[allow(clippy::too_many_arguments)]
pub fn build_paged_attention_contract(
    q_shape: (usize, usize, usize),
    k_pages_shape: (usize, usize, usize, usize),
    v_pages_shape: (usize, usize, usize, usize),
    lengths_shape: &[usize],
    lengths_dtype: DType,
    page_indices_shape: (usize, usize),
    pages_per_compute_block: usize,
    megacore_mode: MegacoreMode,
) -> Result<PagedAttentionContract, CoreIrError> {
    let (batch_size, num_q_heads, head_dim) = q_shape;
    let (num_kv_heads, _, _page_size, head_dim_k) = k_pages_shape;
    let (batch_size_paged_indices, pages_per_sequence) = page_indices_shape;

    if k_pages_shape != v_pages_shape {
        return Err(value_error(format!(
            "k_pages and v_pages must have the same shape. Got {k_pages_shape:?} and {v_pages_shape:?}"
        )));
    }
    if num_kv_heads == 0 {
        return Err(zero_division_error("integer division or modulo by zero"));
    }
    if !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(value_error(format!(
            "Number of Q heads must be divisible by number of KV heads. Got {num_q_heads} and {num_kv_heads}."
        )));
    }
    if head_dim_k != head_dim {
        return Err(value_error(format!(
            "head_dim of Q must be the same as that of K/V. Got {head_dim} and {head_dim_k}."
        )));
    }
    if pages_per_compute_block == 0 {
        return Err(zero_division_error("integer division or modulo by zero"));
    }
    if !pages_per_sequence.is_multiple_of(pages_per_compute_block) {
        return Err(value_error(format!(
            "pages_per_compute_block must be divisible by pages per sequence. Got {pages_per_compute_block} and {pages_per_sequence}."
        )));
    }
    if lengths_shape != [batch_size] {
        return Err(value_error(
            "`lengths` and `q` must have the same batch size",
        ));
    }
    if batch_size_paged_indices != batch_size {
        return Err(value_error(
            "`page_indices` and `q` must have the same batch size",
        ));
    }
    if lengths_dtype != DType::Int32 {
        return Err(value_error(format!(
            "The dtype of `lengths` must be int32. Got {lengths_dtype}"
        )));
    }
    let num_cores = match megacore_mode {
        MegacoreMode::KvHead => {
            if !num_kv_heads.is_multiple_of(2) {
                return Err(value_error(
                    "number of KV heads must be even when megacore_mode is 'kv_head'",
                ));
            }
            2
        }
        MegacoreMode::Batch => {
            if !batch_size.is_multiple_of(2) {
                return Err(value_error(
                    "batch size must be even when megacore_mode is 'batch'",
                ));
            }
            2
        }
        MegacoreMode::None => 1,
    };
    Ok(PagedAttentionContract {
        q_shape,
        k_pages_shape,
        v_pages_shape,
        lengths_shape: lengths_shape.to_vec(),
        page_indices_shape,
        pages_per_compute_block,
        megacore_mode,
        num_cores,
        num_groups: num_q_heads / num_kv_heads,
    })
}
