//! Source translation of `jax/experimental/pallas/ops/tpu/ragged_paged_attention/tuned_block_sizes.py`.

pub const KERNEL_NAME: &str = "tuned_block_sizes";
pub const MAX_PAGES_PER_SEQ: usize = 16;

fn value_error(message: impl Into<String>) -> crate::_src::core::CoreIrError {
    crate::_src::core::CoreIrError::Source(crate::_src::core::SourceError::new(
        crate::_src::core::SourceErrorClass::ValueError,
        message,
    ))
}

fn assertion_error(message: impl Into<String>) -> crate::_src::core::CoreIrError {
    crate::_src::core::CoreIrError::Source(crate::_src::core::SourceError::new(
        crate::_src::core::SourceErrorClass::AssertionError,
        message,
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TunedBlockKey<'a> {
    pub q_dtype: &'a str,
    pub kv_dtype: &'a str,
    pub num_q_heads_per_blk: usize,
    pub num_kv_heads_per_blk: usize,
    pub head_dim: usize,
    pub page_size: usize,
    pub max_num_batched_tokens: usize,
    pub max_model_len: usize,
}

/// Representative tuned entries from upstream `TUNED_BLOCK_SIZES['TPU v6']`.
pub fn lookup_tpu_v6(key: TunedBlockKey<'_>) -> Option<(usize, usize)> {
    if key.q_dtype != "bfloat16" || key.kv_dtype != "bfloat16" || key.head_dim != 128 {
        return None;
    }
    match (
        key.num_q_heads_per_blk,
        key.num_kv_heads_per_blk,
        key.page_size,
        key.max_num_batched_tokens,
        key.max_model_len,
    ) {
        (12, 2, 128, 1024, 1024) => Some((8, 32)),
        (12, 2, 128, 1024, 1280) => Some((4, 32)),
        (12, 2, 128, 1024, 2048) => Some((16, 32)),
        (12, 2, 128, 1024, 512) => Some((4, 32)),
        (12, 2, 128, 4096, 512) => Some((4, 64)),
        (12, 2, 16, 1024, 64) => Some((4, 64)),
        (12, 2, 64, 1024, 1024) => Some((16, 32)),
        (12, 2, 64, 1024, 256) => Some((4, 32)),
        (12, 2, 64, 1024, 512) => Some((8, 32)),
        _ => None,
    }
}

/// Source `next_power_of_2`, with an explicit error for the invalid zero input.
pub fn next_power_of_2(value: usize) -> Result<usize, crate::_src::core::CoreIrError> {
    if value == 0 {
        return Err(assertion_error("x must be positive"));
    }
    value
        .checked_next_power_of_two()
        .ok_or_else(|| assertion_error("x must be positive"))
}

/// Source `get_tpu_version` for a resolved device kind.
pub fn get_tpu_version(device_kind: &str) -> Result<i32, crate::_src::core::CoreIrError> {
    if !device_kind.contains("TPU") {
        return Ok(-1);
    }
    if device_kind == "TPU7x" {
        return Ok(7);
    }
    let digits: String = device_kind
        .strip_prefix("TPU")
        .unwrap_or_default()
        .trim_start()
        .strip_prefix('v')
        .unwrap_or_else(|| {
            device_kind
                .strip_prefix("TPU")
                .unwrap_or_default()
                .trim_start()
        })
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits
        .parse::<i32>()
        .map_err(|_| assertion_error(device_kind))
}

/// Source `get_device_name` for a resolved device kind.
pub fn get_device_name(
    device_kind: &str,
    num_devices: Option<usize>,
) -> String {
    let name = match get_tpu_version(device_kind) {
        Ok(version) if version >= 0 => format!("TPU v{version}"),
        _ => device_kind.split_whitespace().take(2).collect::<Vec<_>>().join(" "),
    };
    match num_devices {
        Some(count) => format!("{name}-{count}"),
        None => name,
    }
}

/// Normalize the lookup key using the same power-of-two and 128-wide rounding
/// rules as the source table.
pub fn simplify_key<'a>(
    q_dtype: &'a str,
    kv_dtype: &'a str,
    num_q_heads_per_blk: usize,
    num_kv_heads_per_blk: usize,
    head_dim: usize,
    page_size: usize,
    max_num_batched_tokens: usize,
    pages_per_seq: usize,
) -> Result<TunedBlockKey<'a>, crate::_src::core::CoreIrError> {
    let head_dim = head_dim
        .checked_add(127)
        .ok_or_else(|| value_error("head_dim exceeds host limits"))?
        / 128
        * 128;
    let max_model_len = page_size
        .checked_mul(pages_per_seq)
        .ok_or_else(|| value_error("page_size * pages_per_seq exceeds host limits"))?;
    Ok(TunedBlockKey {
        q_dtype,
        kv_dtype,
        num_q_heads_per_blk: next_power_of_2(num_q_heads_per_blk)?,
        num_kv_heads_per_blk: next_power_of_2(num_kv_heads_per_blk)?,
        head_dim,
        page_size: next_power_of_2(page_size)?,
        max_num_batched_tokens: next_power_of_2(max_num_batched_tokens)?,
        max_model_len: next_power_of_2(max_model_len)?,
    })
}

/// Source `get_tuned_block_sizes` without querying the process-local device.
/// The caller supplies the already resolved TPU version and device name at the
/// native boundary.
pub fn get_tuned_block_sizes(
    tpu_version: i32,
    device_name: &str,
    q_dtype: &str,
    kv_dtype: &str,
    num_q_heads_per_blk: usize,
    num_kv_heads_per_blk: usize,
    head_dim: usize,
    page_size: usize,
    max_num_batched_tokens: usize,
    pages_per_seq: usize,
) -> Result<(usize, usize), crate::_src::core::CoreIrError> {
    if tpu_version < 4 {
        return Err(crate::_src::core::CoreIrError::Source(
            crate::_src::core::SourceError::new(
                crate::_src::core::SourceErrorClass::NotImplementedError,
                "TPU version must be 4 or higher.",
            ),
        ));
    }
    let key = simplify_key(
        q_dtype,
        kv_dtype,
        num_q_heads_per_blk,
        num_kv_heads_per_blk,
        head_dim,
        page_size,
        max_num_batched_tokens,
        pages_per_seq,
    )?;
    let (bkv, bq) = if tpu_version == 4 {
        (32, 32)
    } else {
        if device_name == "TPU v6" {
            lookup_tpu_v6(key).unwrap_or((128, 32))
        } else {
            (128, 32)
        }
    };
    Ok((pages_per_seq.min(bkv), max_num_batched_tokens.min(bq)))
}

/// Source `get_min_page_size`.
pub fn get_min_page_size(
    max_model_len: usize,
    min_page_size: usize,
) -> Result<usize, crate::_src::core::CoreIrError> {
    Ok((next_power_of_2(max_model_len)? / MAX_PAGES_PER_SEQ).max(min_page_size))
}

/// Source default `min_page_size=16` convenience form.
pub fn get_min_page_size_default(
    max_model_len: usize,
) -> Result<usize, crate::_src::core::CoreIrError> {
    get_min_page_size(max_model_len, 16)
}
