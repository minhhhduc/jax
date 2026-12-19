//! Source translation of `jax/experimental/pallas/ops/tpu/ragged_paged_attention/tuned_block_sizes.py`.

pub const KERNEL_NAME: &str = "tuned_block_sizes";
pub const MAX_PAGES_PER_SEQ: usize = 16;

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
