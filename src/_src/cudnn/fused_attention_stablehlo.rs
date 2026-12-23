//! Port of `jax/_src/cudnn/fused_attention_stablehlo.py`.
//!
//! This file owns the frontend contract and StableHLO descriptor construction.
//! cuDNN execution and CUDA lowering remain native provider boundaries.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Upstream `AttentionLayout` enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionLayout {
    Btnh = 0,
    Bnth = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskType {
    NoMask = 0,
    Padding = 1,
    Causal = 2,
    PaddingCausal = 3,
    Alibi = 4,
}

/// Upstream `has_padding(mask_type)`.
pub fn has_padding(mask_type: MaskType) -> bool {
    matches!(mask_type, MaskType::Padding | MaskType::PaddingCausal)
}

/// Upstream `_normalize_layout(layout)`.
pub fn normalize_layout(layout: &str) -> Result<AttentionLayout, CoreIrError> {
    let upper = layout.to_ascii_uppercase();
    match upper.as_str() {
        "BSNH" | "BTNH" => Ok(AttentionLayout::Btnh),
        "BNSH" | "BNTH" => Ok(AttentionLayout::Bnth),
        _ => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("Unsupported qkv_layout: {layout}"),
        ))),
    }
}

/// Upstream `_canonical_bnth_shape(shape, layout)`.
pub fn canonical_bnth_shape(shape: [usize; 4], layout: AttentionLayout) -> [usize; 4] {
    match layout {
        AttentionLayout::Bnth => shape,
        AttentionLayout::Btnh => [shape[0], shape[2], shape[1], shape[3]],
    }
}

/// Upstream `_bnth_output_layout_and_perm(layout)`.
pub fn bnth_output_layout_and_perm(layout: AttentionLayout) -> ([usize; 4], [usize; 4]) {
    match layout {
        AttentionLayout::Bnth => ([3, 2, 1, 0], [0, 1, 2, 3]),
        AttentionLayout::Btnh => ([3, 1, 2, 0], [0, 2, 1, 3]),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FusedAttentionConfig {
    pub scale: f64,
    pub mask_type: MaskType,
    pub is_causal_from_bottom_right: bool,
}

impl FusedAttentionConfig {
    pub fn with_head_dim(head_dim: usize, mask_type: MaskType) -> Self {
        let scale = if head_dim > 0 {
            1.0 / (head_dim as f64).sqrt()
        } else {
            1.0
        };
        Self {
            scale,
            mask_type,
            is_causal_from_bottom_right: false,
        }
    }

    pub fn is_causal(&self) -> bool {
        matches!(self.mask_type, MaskType::Causal | MaskType::PaddingCausal)
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err("attention scale must be finite and positive");
        }
        Ok(())
    }
}

fn source_error(class: SourceErrorClass, message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(class, message))
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    source_error(SourceErrorClass::ValueError, message)
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    source_error(SourceErrorClass::NotImplementedError, message)
}

/// Dtype/shape metadata crossing the attention frontend boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub shape: Vec<usize>,
    pub dtype: String,
}

impl TensorSpec {
    pub fn new(shape: impl Into<Vec<usize>>, dtype: impl Into<String>) -> Self {
        Self {
            shape: shape.into(),
            dtype: dtype.into(),
        }
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }
}

/// The names required by the cuDNN FP8 parameter contract.
pub const FP8_PARAMS_KEYS: &[&str] = &[
    "amax_dQ",
    "amax_dK",
    "amax_dV",
    "amax_dP",
    "descale_q",
    "descale_k",
    "descale_v",
    "descale_s",
    "scale_s",
    "scale_o",
    "descale_o",
    "descale_dO",
    "descale_dP",
    "scale_dQ",
    "scale_dK",
    "scale_dV",
    "scale_dP",
];

pub const FP8_PARAMS_KEYS_FWD: &[&str] = &[
    "descale_q",
    "descale_k",
    "descale_v",
    "descale_s",
    "scale_s",
    "scale_o",
];

pub const FP8_PARAMS_KEYS_BWD: &[&str] = &[
    "descale_q",
    "descale_k",
    "descale_v",
    "descale_o",
    "descale_dO",
    "descale_s",
    "descale_dP",
    "scale_s",
    "scale_dQ",
    "scale_dK",
    "scale_dV",
    "scale_dP",
];

impl AttentionLayout {
    pub const fn source_value(self) -> usize {
        match self {
            Self::Btnh => 0,
            Self::Bnth => 1,
        }
    }

    pub fn from_source_value(value: usize) -> Result<Self, CoreIrError> {
        match value {
            0 => Ok(Self::Btnh),
            1 => Ok(Self::Bnth),
            other => Err(value_error(format!(
                "Unsupported attention layout: {other}"
            ))),
        }
    }
}

impl MaskType {
    pub const fn source_name(self) -> &'static str {
        match self {
            Self::NoMask => "NO_MASK",
            Self::Padding => "PADDING",
            Self::Causal => "CAUSAL",
            Self::PaddingCausal => "PADDING_CAUSAL",
            Self::Alibi => "ALIBI",
        }
    }
}

/// Source _get_large_negative_number, without materializing a device array.
pub fn get_large_negative_number(dtype: &str) -> Result<f64, CoreIrError> {
    match dtype {
        "bfloat16" | "bf16" => Ok(-2.0_f64 * (1_u64 << 40) as f64),
        "float16" | "f16" => Ok(-2.0_f64 * (1_u64 << 14) as f64),
        _ => Err(source_error(
            SourceErrorClass::ValueError,
            "Unsupported dtype for inputs.",
        )),
    }
}

/// Source backend element-type mapping used by cuDNN JSON descriptors.
pub fn element_type_to_backend_config_type_mapping(
    dtype: &str,
) -> Result<&'static str, CoreIrError> {
    match dtype {
        "bf16" | "bfloat16" => Ok("BF16"),
        "f16" | "float16" => Ok("F16"),
        other => Err(source_error(
            SourceErrorClass::KeyError,
            format!("Unsupported backend config element type: {other}"),
        )),
    }
}

/// Source default_layouts(*shapes) for custom-call operands/results.
pub fn default_layouts(shapes: &[&[usize]]) -> Vec<Vec<usize>> {
    shapes
        .iter()
        .map(|shape| (0..shape.len()).rev().collect())
        .collect()
}

/// Return the segment count used by cuDNN for packed sequence metadata.
pub fn get_max_seg_per_batch(offset_shape: Option<&[usize]>) -> usize {
    offset_shape
        .filter(|shape| shape.len() == 2)
        .map_or(1, |shape| shape[1].saturating_sub(1))
}

pub fn check_is_paged_attention(page_table_shape: Option<&[usize]>) -> bool {
    page_table_shape.is_some_and(|shape| shape.len() == 4)
}

fn dimension_entry(
    lhs_contracting: usize,
    rhs_contracting: usize,
    lhs_batch: &[usize],
    rhs_batch: &[usize],
) -> Value {
    json!({
        "lhs_contracting_dimensions": [lhs_contracting.to_string()],
        "rhs_contracting_dimensions": [rhs_contracting.to_string()],
        "lhs_batch_dimensions": lhs_batch.iter().map(ToString::to_string).collect::<Vec<_>>(),
        "rhs_batch_dimensions": rhs_batch.iter().map(ToString::to_string).collect::<Vec<_>>(),
    })
}

fn attention_dot_dimensions(layout: AttentionLayout, is_bwd: bool) -> Vec<(&'static str, Value)> {
    let dimensions = if matches!(layout, AttentionLayout::Bnth) {
        [
            ("bmm1_dot_dimension_numbers", (3, 3, [0, 1], [0, 1])),
            ("bmm2_dot_dimension_numbers", (3, 2, [0, 1], [0, 1])),
            (
                "bmm1_grad_gemm1_dot_dimension_numbers",
                (2, 2, [0, 1], [0, 1]),
            ),
            (
                "bmm1_grad_gemm2_dot_dimension_numbers",
                (3, 2, [0, 1], [0, 1]),
            ),
            (
                "bmm2_grad_gemm1_dot_dimension_numbers",
                (2, 2, [0, 1], [0, 1]),
            ),
            (
                "bmm2_grad_gemm2_dot_dimension_numbers",
                (3, 3, [0, 1], [0, 1]),
            ),
        ]
    } else {
        [
            ("bmm1_dot_dimension_numbers", (3, 3, [0, 2], [0, 2])),
            ("bmm2_dot_dimension_numbers", (3, 1, [0, 1], [0, 2])),
            (
                "bmm1_grad_gemm1_dot_dimension_numbers",
                (2, 1, [0, 1], [0, 2]),
            ),
            (
                "bmm1_grad_gemm2_dot_dimension_numbers",
                (3, 1, [0, 1], [0, 2]),
            ),
            (
                "bmm2_grad_gemm1_dot_dimension_numbers",
                (2, 1, [0, 1], [0, 2]),
            ),
            (
                "bmm2_grad_gemm2_dot_dimension_numbers",
                (3, 3, [0, 2], [0, 2]),
            ),
        ]
    };
    dimensions
        .into_iter()
        .enumerate()
        .filter(|(index, _)| if is_bwd { *index >= 2 } else { *index < 2 })
        .map(|(_, (name, (lc, rc, lb, rb)))| (name, dimension_entry(lc, rc, &lb, &rb)))
        .collect()
}

/// Build the source cuDNN FMHA frontend JSON object.
pub fn create_dot_product_attention_backend_config_base(
    batch: usize,
    num_heads: usize,
    seq_q: usize,
    seq_kv: usize,
    dtype: &str,
    fmha_scale: f64,
    mask_type: MaskType,
    layout: AttentionLayout,
    is_bwd: bool,
) -> Result<Value, CoreIrError> {
    let element_type = element_type_to_backend_config_type_mapping(dtype)?;
    let mut fmha = json!({
        "algorithm": {
            "algo_id": "0",
            "math_type": "TENSOR_OP_MATH",
            "tuning_knobs": {"17": "1", "24": "0"},
            "is_cudnn_frontend": true,
            "workspace_size": "0"
        },
        "fmha_scale": fmha_scale,
        "intermediate_tensor_shape": {
            "element_type": element_type,
            "dimensions": [batch.to_string(), num_heads.to_string(), seq_q.to_string(), seq_kv.to_string()],
            "tuple_shapes": [],
            "layout": {
                "dim_level_types": [],
                "dim_unique": [],
                "dim_ordered": [],
                "minor_to_major": ["3", "2", "1", "0"],
                "tiles": [],
                "element_size_in_bits": "0",
                "memory_space": "0",
                "index_primitive_type": "PRIMITIVE_TYPE_INVALID",
                "pointer_primitive_type": "PRIMITIVE_TYPE_INVALID",
                "dynamic_shape_metadata_prefix_bytes": "0"
            },
            "is_dynamic_dimension": [false, false, false, false]
        },
        "is_flash_attention": true,
        "mask_type": mask_type.source_name()
    });
    let fmha_object = fmha
        .as_object_mut()
        .expect("literal FMHA config is always an object");
    for (name, value) in attention_dot_dimensions(layout, is_bwd) {
        fmha_object.insert(name.to_owned(), value);
    }
    Ok(json!({
        "operation_queue_id": "0",
        "cudnn_fmha_backend_config": fmha
    }))
}

/// Build the source non-FP8 backend-config JSON string.
pub fn create_dot_product_attention_backend_config(
    batch: usize,
    num_heads: usize,
    seq_q: usize,
    seq_kv: usize,
    dtype: &str,
    fmha_scale: f64,
    seed: u64,
    dropout_rate: f64,
    mask_type: MaskType,
    layout: AttentionLayout,
    sliding_window_length: Option<usize>,
    max_seg_per_batch: usize,
    is_paged_attention: bool,
    is_bwd: bool,
) -> Result<String, CoreIrError> {
    let mut config = create_dot_product_attention_backend_config_base(
        batch, num_heads, seq_q, seq_kv, dtype, fmha_scale, mask_type, layout, is_bwd,
    )?;
    config["cudnn_fmha_backend_config"]["dropout_rate"] = json!(dropout_rate);
    config["cudnn_fmha_backend_config"]["seed"] = json!(seed);
    config["cudnn_fmha_backend_config"]["sliding_window_length"] =
        json!(sliding_window_length.unwrap_or(0));
    config["cudnn_fmha_backend_config"]["max_seg_per_batch"] = json!(max_seg_per_batch);
    config["cudnn_fmha_backend_config"]["is_paged_attention"] = json!(is_paged_attention);
    serde_json::to_string(&config).map_err(|error| value_error(error.to_string()))
}

pub fn create_dot_product_attention_fp8_backend_config(
    batch: usize,
    num_heads: usize,
    seq_q: usize,
    seq_kv: usize,
    dtype: &str,
    fmha_scale: f64,
    mask_type: MaskType,
    layout: AttentionLayout,
    is_bwd: bool,
) -> Result<String, CoreIrError> {
    let config = create_dot_product_attention_backend_config_base(
        batch, num_heads, seq_q, seq_kv, dtype, fmha_scale, mask_type, layout, is_bwd,
    )?;
    serde_json::to_string(&config).map_err(|error| value_error(error.to_string()))
}

/// The source custom-call target table.
pub fn get_custom_call_name(
    has_bias: bool,
    has_dropout: bool,
    is_bwd: bool,
    is_fp8: bool,
) -> Result<&'static str, CoreIrError> {
    match (is_bwd, has_dropout, has_bias, is_fp8) {
        (false, false, false, false) => Ok("__cudnn$fmhaSoftmax"),
        (false, false, true, false) => Ok("__cudnn$fmhaScaleBiasSoftmax"),
        (false, true, false, false) => Ok("__cudnn$fmhaSoftmaxDropout"),
        (false, true, true, false) => Ok("__cudnn$fmhaScaleBiasSoftmaxDropout"),
        (false, false, false, true) => Ok("__cudnn$fmhaSoftmaxF8"),
        (true, false, false, false) => Ok("__cudnn$fmhaSoftmaxBackward"),
        (true, false, true, false) => Ok("__cudnn$fmhaScaleBiasSoftmaxBackward"),
        (true, true, false, false) => Ok("__cudnn$fmhaSoftmaxDropoutBackward"),
        (true, true, true, false) => Ok("__cudnn$fmhaScaleBiasSoftmaxDropoutBackward"),
        (true, false, false, true) => Ok("__cudnn$fmhaSoftmaxBackwardF8"),
        _ => Err(value_error("unsupported cuDNN custom-call combination")),
    }
}

pub fn check_fp8_params(params: &BTreeMap<String, f64>) -> Result<(), CoreIrError> {
    let missing: Vec<_> = FP8_PARAMS_KEYS
        .iter()
        .filter(|key| !params.contains_key(**key))
        .copied()
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(value_error(format!(
            "The following keys are missing from fp8_params: {}",
            missing.join(", ")
        )))
    }
}

fn check_eq3(a: usize, b: usize, c: usize, name: &str) -> Result<(), CoreIrError> {
    if a == b && b == c {
        Ok(())
    } else {
        Err(value_error(format!(
            "{name} must be same, got {a}, {b}, {c}"
        )))
    }
}

fn allowed_attention_dtype(dtype: &str) -> bool {
    matches!(
        dtype,
        "float16" | "f16" | "bfloat16" | "bf16" | "float8_e4m3fn" | "float8_e5m2"
    )
}

/// Validate the complete shape/dtype contract used before the native call.
pub fn check_layout(
    query: &TensorSpec,
    key: &TensorSpec,
    value: &TensorSpec,
    bias: Option<&TensorSpec>,
    q_seqlen: Option<&TensorSpec>,
    kv_seqlen: Option<&TensorSpec>,
    q_offsets: Option<&TensorSpec>,
    kv_offsets: Option<&TensorSpec>,
    page_table_k: Option<&TensorSpec>,
    page_table_v: Option<&TensorSpec>,
    layout: AttentionLayout,
) -> Result<(), CoreIrError> {
    if query.rank() != 4 {
        return Err(value_error(format!(
            "Q must have a rank of 4, got {}",
            query.rank()
        )));
    }
    check_eq3(query.rank(), key.rank(), value.rank(), "QKV rank")?;
    if !allowed_attention_dtype(&query.dtype) {
        return Err(not_implemented(format!(
            "Q must be fp16/bf16/fp8_e4m3fn/fp8_e5m2, got {}",
            query.dtype
        )));
    }
    if query.dtype != key.dtype || query.dtype != value.dtype {
        return Err(value_error(format!(
            "QKV dtype must be same, got {}, {}, {}",
            query.dtype, key.dtype, value.dtype
        )));
    }

    let (q_b, q_t, _q_n, q_h, k_b, k_s, k_n, k_h, v_b, v_s, v_n, _v_h) = match layout {
        AttentionLayout::Bnth => (
            query.shape[0],
            query.shape[2],
            query.shape[1],
            query.shape[3],
            key.shape[0],
            key.shape[2],
            key.shape[1],
            key.shape[3],
            value.shape[0],
            value.shape[2],
            value.shape[1],
            value.shape[3],
        ),
        AttentionLayout::Btnh => (
            query.shape[0],
            query.shape[1],
            query.shape[2],
            query.shape[3],
            key.shape[0],
            key.shape[1],
            key.shape[2],
            key.shape[3],
            value.shape[0],
            value.shape[1],
            value.shape[2],
            value.shape[3],
        ),
    };

    let mut k_b = k_b;
    let mut v_b = v_b;
    let mut k_s = k_s;
    let mut v_s = v_s;
    if let (Some(k_table), Some(v_table)) = (page_table_k, page_table_v) {
        if k_table.rank() != 4 || v_table.rank() != 4 {
            return Err(value_error("page tables must have rank 4"));
        }
        let k_blocks = k_b;
        let k_block_size = k_s;
        let v_blocks = v_b;
        let v_block_size = v_s;
        let k_blocks_per_batch = k_table.shape[2];
        let v_blocks_per_batch = v_table.shape[2];
        k_b = k_table.shape[0];
        v_b = v_table.shape[0];
        k_s = k_blocks_per_batch
            .checked_mul(k_block_size)
            .ok_or_else(|| value_error("key page-table sequence length overflow"))?;
        v_s = v_blocks_per_batch
            .checked_mul(v_block_size)
            .ok_or_else(|| value_error("value page-table sequence length overflow"))?;
        if k_b.saturating_mul(k_blocks_per_batch) != k_blocks {
            return Err(value_error(format!(
                "Key and page_table_k must have same number of blocks, got {k_blocks} vs {}",
                k_b * k_blocks_per_batch
            )));
        }
        if v_b.saturating_mul(v_blocks_per_batch) != v_blocks {
            return Err(value_error(format!(
                "Value and page_table_v must have same number of blocks, got {v_blocks} vs {}",
                v_b * v_blocks_per_batch
            )));
        }
    }
    check_eq3(q_b, k_b, v_b, "QKV batch")?;
    if q_h != k_h {
        return Err(value_error(format!(
            "QK must have same head dim, got {q_h} vs {k_h}"
        )));
    }
    if k_n != v_n {
        return Err(value_error(format!(
            "KV must have same number of heads, got {k_n} vs {v_n}"
        )));
    }
    if k_s != v_s {
        return Err(value_error(format!(
            "KV must have same seq length, got {k_s} vs {v_s}"
        )));
    }
    if let Some(bias) = bias {
        if bias.rank() < 4 {
            return Err(value_error("Bias must have rank 4"));
        }
        let b_t = bias.shape[bias.rank() - 2];
        let b_s = bias.shape[bias.rank() - 1];
        if b_t != q_t || b_s != v_s {
            return Err(value_error(format!(
                "Bias must have same seq length as QKV, got {b_t} and {b_s}"
            )));
        }
    }

    let expected_rank = if q_offsets.is_some() { 2 } else { 1 };
    for (tensor, name) in [
        (q_seqlen, "q_seqlen"),
        (kv_seqlen, "kv_seqlen"),
        (q_offsets, "q_offsets"),
        (kv_offsets, "kv_offsets"),
    ] {
        if let Some(tensor) = tensor {
            if tensor.dtype != "int32" && tensor.dtype != "i32" {
                return Err(value_error(format!(
                    "{name} must have int32 datatype, got {}",
                    tensor.dtype
                )));
            }
            if tensor.rank() != expected_rank {
                return Err(value_error(format!(
                    "{name} must have a rank of {expected_rank}, got {}",
                    tensor.rank()
                )));
            }
            if tensor.shape[0] != q_b {
                return Err(value_error(format!(
                    "{name} must have same batch as Q, got {}",
                    tensor.shape[0]
                )));
            }
        }
    }
    Ok(())
}

fn capability_at_least(capability: Option<(u32, u32)>, required: (u32, u32)) -> bool {
    capability.is_some_and(|current| current >= required)
}

pub fn check_compute_capability(capability: Option<(u32, u32)>, required: &str) -> bool {
    let mut parts = required.split('.');
    let major = parts.next().and_then(|part| part.parse::<u32>().ok());
    let minor = parts.next().and_then(|part| part.parse::<u32>().ok());
    match (major, minor) {
        (Some(major), Some(minor)) => capability_at_least(capability, (major, minor)),
        _ => false,
    }
}

pub fn is_cuda_compute_capability_equal(capability: Option<(u32, u32)>, expected: &str) -> bool {
    let mut parts = expected.split('.');
    let major = parts.next().and_then(|part| part.parse::<u32>().ok());
    let minor = parts.next().and_then(|part| part.parse::<u32>().ok());
    match (capability, major, minor) {
        (Some((current_major, current_minor)), Some(major), Some(minor)) => {
            current_major == major && current_minor == minor
        }
        _ => false,
    }
}

pub fn require_cudnn_version(version: Option<u64>) -> Result<u64, CoreIrError> {
    version.ok_or_else(|| source_error(SourceErrorClass::RuntimeError, "cuDNN is not detected."))
}

/// Validate the hardware-dependent flash-attention restrictions before lowering.
pub fn check_is_flash_attention(
    query: &TensorSpec,
    value: &TensorSpec,
    layout: AttentionLayout,
    cudnn_version: u64,
    has_bias: bool,
    is_training: bool,
    is_packed: bool,
    is_paged_attention: bool,
    is_fp8: bool,
    is_score_mod: bool,
    capability: Option<(u32, u32)>,
) -> Result<(), CoreIrError> {
    let q = canonical_bnth_shape(
        query
            .shape
            .as_slice()
            .try_into()
            .map_err(|_| value_error("Q must have a rank of 4"))?,
        layout,
    );
    let v = canonical_bnth_shape(
        value
            .shape
            .as_slice()
            .try_into()
            .map_err(|_| value_error("V must have a rank of 4"))?,
        layout,
    );
    let t = q[2];
    let q_h = q[3];
    let s = v[2];
    let v_h = v[3];
    if is_cuda_compute_capability_equal(capability, "10.3") && cudnn_version < 91100 {
        return Err(not_implemented(
            "Compute capability 10.3 requires cuDNN version >= 9.11.",
        ));
    }
    if is_fp8 {
        if !((is_training && q_h == 128 && t % 128 == 0 && s % 128 == 0)
            || (!is_training && q_h <= 256 && q_h % 16 == 0))
        {
            return Err(not_implemented(format!(
                "Unsupported sequence length Q {t}, KV {s} and head dim {q_h} for FP8."
            )));
        }
        return Ok(());
    }
    let hopper = check_compute_capability(capability, "9.0");
    let h_max = if hopper { 256 } else { 128 };
    let mla = q_h != v_h;
    if q_h > h_max || q_h % 8 != 0 {
        return Err(not_implemented(format!(
            "The head dim must be <= {h_max} and a multiple of 8, but got {q_h}."
        )));
    }
    if is_training && has_bias && (t % 2 != 0 || s % 2 != 0) {
        return Err(not_implemented(format!(
            "Unsupported sequence length Q {t}, KV {s}."
        )));
    }
    if is_packed && !hopper {
        return Err(not_implemented(
            "Packed layout requires a GPU with at least Hopper architecture.",
        ));
    }
    if mla && (cudnn_version < 91000 || !hopper) {
        return Err(not_implemented(
            "mla requires cudnn version >= 9.10 and at least hopper arch.",
        ));
    }
    if is_score_mod && !hopper {
        return Err(not_implemented(
            "score_mod (flex attention) requires a GPU with at least Hopper architecture.",
        ));
    }
    let _ = is_paged_attention;
    Ok(())
}

/// Metadata result for the source bias/mask combination.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CombinedBiasMask {
    pub bias_shape: Option<Vec<usize>>,
    pub mask_shape: Option<Vec<usize>>,
    pub mask_is_boolean: bool,
    pub dtype: String,
}

fn pad_to_rank4(shape: &[usize]) -> Result<Vec<usize>, CoreIrError> {
    if shape.len() > 4 {
        return Err(value_error("attention bias/mask must have rank at most 4"));
    }
    let mut padded = vec![1; 4 - shape.len()];
    padded.extend_from_slice(shape);
    Ok(padded)
}

/// Preserve the source reshape/boolean-mask conversion order without executing
/// the array arithmetic.
pub fn combine_bias_and_mask(
    bias: Option<&TensorSpec>,
    mask: Option<&TensorSpec>,
    dtype: &str,
) -> Result<CombinedBiasMask, CoreIrError> {
    Ok(CombinedBiasMask {
        bias_shape: bias.map(|tensor| pad_to_rank4(&tensor.shape)).transpose()?,
        mask_shape: mask.map(|tensor| pad_to_rank4(&tensor.shape)).transpose()?,
        mask_is_boolean: mask.is_some_and(|tensor| tensor.dtype == "bool"),
        dtype: dtype.to_owned(),
    })
}

/// Call options shared by the public dot-product and paged attention wrappers.
#[derive(Debug, Clone, PartialEq)]
pub struct AttentionCallOptions {
    pub scale: f64,
    pub mask_type: MaskType,
    pub qkv_layout: String,
    pub sliding_window_length: Option<usize>,
    pub use_fp8: bool,
    pub return_residual: bool,
    pub score_mod_present: bool,
    pub score_mod_args: usize,
    pub cudnn_version: Option<u64>,
}

impl Default for AttentionCallOptions {
    fn default() -> Self {
        Self {
            scale: 1.0,
            mask_type: MaskType::NoMask,
            qkv_layout: "BTNH".to_owned(),
            sliding_window_length: None,
            use_fp8: false,
            return_residual: false,
            score_mod_present: false,
            score_mod_args: 0,
            cudnn_version: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttentionCallDescriptor {
    pub layout: AttentionLayout,
    pub cudnn_version: u64,
    pub has_bias: bool,
    pub has_dbias: bool,
    pub max_seg_per_batch: usize,
    pub is_paged_attention: bool,
}

/// Validate public dot_product_attention options and return the native-call
/// descriptor. Actual arrays and score-mod jaxprs stay with their providers.
pub fn validate_dot_product_attention(
    query: &TensorSpec,
    key: &TensorSpec,
    value: &TensorSpec,
    bias: Option<&TensorSpec>,
    mask: Option<&TensorSpec>,
    q_seqlen: Option<&TensorSpec>,
    kv_seqlen: Option<&TensorSpec>,
    q_offsets: Option<&TensorSpec>,
    kv_offsets: Option<&TensorSpec>,
    options: &AttentionCallOptions,
    fp8_params: Option<&BTreeMap<String, f64>>,
    capability: Option<(u32, u32)>,
) -> Result<AttentionCallDescriptor, CoreIrError> {
    let cudnn_version = require_cudnn_version(options.cudnn_version)?;
    let layout = normalize_layout(&options.qkv_layout)?;
    if options.use_fp8 {
        let params = fp8_params.ok_or_else(|| value_error("fp8_params should not be None."))?;
        if !matches!(options.mask_type, MaskType::NoMask | MaskType::Causal) {
            return Err(value_error(
                "Only NO_MASK or CAUSAL masks are supported for fp8.",
            ));
        }
        if bias.is_some() || mask.is_some() || q_seqlen.is_some() || kv_seqlen.is_some() {
            return Err(value_error(
                "Expected 'None' for bias, mask, q_seqlen, and kv_seqlen",
            ));
        }
        check_fp8_params(params)?;
        check_layout(
            query, key, value, None, None, None, q_offsets, kv_offsets, None, None, layout,
        )?;
        check_is_flash_attention(
            query,
            value,
            layout,
            cudnn_version,
            false,
            false,
            get_max_seg_per_batch(q_offsets.map(|tensor| tensor.shape.as_slice())) > 1,
            false,
            true,
            false,
            capability,
        )?;
        return Ok(AttentionCallDescriptor {
            layout,
            cudnn_version,
            has_bias: false,
            has_dbias: false,
            max_seg_per_batch: get_max_seg_per_batch(
                q_offsets.map(|tensor| tensor.shape.as_slice()),
            ),
            is_paged_attention: false,
        });
    }
    if has_padding(options.mask_type) && (q_seqlen.is_none() || kv_seqlen.is_none()) {
        return Err(value_error(
            "Require q_seqlen and kv_seqlen to generate padding mask",
        ));
    }
    if options.sliding_window_length == Some(0) {
        return Err(value_error("Require sliding_window_length > 0, got 0"));
    }
    if q_offsets.is_some() && (q_seqlen.is_none() || kv_seqlen.is_none()) {
        return Err(value_error(
            "Require q_seqlen and kv_seqlen to use packed layout",
        ));
    }
    if !options.score_mod_present && options.score_mod_args != 0 {
        return Err(value_error(
            "score_mod_args must not be provided when score_mod is None.",
        ));
    }
    if options.score_mod_present && cudnn_version < 91300 {
        return Err(not_implemented(
            "Flex attention (score_mod) requires cuDNN version >= 9.13.",
        ));
    }
    check_layout(
        query, key, value, bias, q_seqlen, kv_seqlen, q_offsets, kv_offsets, None, None, layout,
    )?;
    let combined = combine_bias_and_mask(bias, mask, &query.dtype)?;
    let has_bias = combined.bias_shape.is_some() || combined.mask_shape.is_some();
    let has_dbias = bias.is_some() || mask.is_some_and(|tensor| tensor.dtype != "bool");
    check_is_flash_attention(
        query,
        value,
        layout,
        cudnn_version,
        has_bias,
        false,
        get_max_seg_per_batch(q_offsets.map(|tensor| tensor.shape.as_slice())) > 1,
        false,
        false,
        options.score_mod_present,
        capability,
    )?;
    Ok(AttentionCallDescriptor {
        layout,
        cudnn_version,
        has_bias,
        has_dbias,
        max_seg_per_batch: get_max_seg_per_batch(q_offsets.map(|tensor| tensor.shape.as_slice())),
        is_paged_attention: false,
    })
}

pub fn validate_paged_attention(
    query: &TensorSpec,
    key: &TensorSpec,
    value: &TensorSpec,
    q_seqlen: &TensorSpec,
    kv_seqlen: &TensorSpec,
    page_table_k: &TensorSpec,
    page_table_v: &TensorSpec,
    bias: Option<&TensorSpec>,
    mask: Option<&TensorSpec>,
    options: &AttentionCallOptions,
) -> Result<AttentionCallDescriptor, CoreIrError> {
    let cudnn_version = require_cudnn_version(options.cudnn_version)?;
    let layout = normalize_layout(&options.qkv_layout)?;
    if options.use_fp8 {
        return Err(value_error("Paged attention doesn't support fp8 for now."));
    }
    if has_padding(options.mask_type) && (q_seqlen.rank() == 0 || kv_seqlen.rank() == 0) {
        return Err(value_error(
            "Require q_seqlen and kv_seqlen to generate padding mask.",
        ));
    }
    if options.sliding_window_length == Some(0) {
        return Err(value_error("Require sliding_window_length > 0, got 0."));
    }
    check_layout(
        query,
        key,
        value,
        bias,
        Some(q_seqlen),
        Some(kv_seqlen),
        None,
        None,
        Some(page_table_k),
        Some(page_table_v),
        layout,
    )?;
    let combined = combine_bias_and_mask(bias, mask, &query.dtype)?;
    check_is_flash_attention(
        query,
        value,
        layout,
        cudnn_version,
        combined.bias_shape.is_some() || combined.mask_shape.is_some(),
        false,
        false,
        true,
        false,
        false,
        None,
    )?;
    Ok(AttentionCallDescriptor {
        layout,
        cudnn_version,
        has_bias: combined.bias_shape.is_some() || combined.mask_shape.is_some(),
        has_dbias: combined.bias_shape.is_some() || combined.mask_shape.is_some(),
        max_seg_per_batch: 1,
        is_paged_attention: true,
    })
}

/// Output metadata from _dot_product_attention_fwd_abstract.
pub fn forward_output_shapes(
    query_shape: &[usize],
    value_shape: &[usize],
    layout: AttentionLayout,
    q_offsets_shape: Option<&[usize]>,
    is_training: bool,
) -> Result<Vec<Vec<usize>>, CoreIrError> {
    if query_shape.len() != 4 || value_shape.len() != 4 {
        return Err(value_error("Q and V must have rank 4"));
    }
    let q = canonical_bnth_shape(query_shape.try_into().unwrap(), layout);
    let v = canonical_bnth_shape(value_shape.try_into().unwrap(), layout);
    let mut outputs = vec![vec![query_shape[0], query_shape[1], query_shape[2], v[3]]];
    if is_training {
        let segments = get_max_seg_per_batch(q_offsets_shape);
        outputs.push(vec![q[0].saturating_mul(segments), q[1], q[2]]);
    }
    Ok(outputs)
}

pub fn backward_output_count(has_dbias: bool) -> usize {
    3 + usize::from(has_dbias)
}

pub fn check_valid_batch_dims(batch_dims: &[Option<usize>]) -> Result<(), CoreIrError> {
    if let Some(dim) = batch_dims
        .iter()
        .find_map(|dim| dim.filter(|dim| *dim != 0))
    {
        return Err(not_implemented(format!(
            "Currently only support batch_dim in [0, None], but got dim={dim}"
        )));
    }
    Ok(())
}

pub fn batcher_argument_indices(mask_type: MaskType, num_args: usize) -> Vec<usize> {
    let mut indices: Vec<_> = [0, 1, 2].into_iter().chain(10..num_args).collect();
    if has_padding(mask_type) {
        indices.extend([4, 5]);
    }
    indices
}

/// Validate the sharding restrictions enforced before the custom partitioner.
pub fn check_qkv_sharding_specs(
    query: &[Option<String>],
    key: &[Option<String>],
    value: &[Option<String>],
    bias: Option<&[Option<String>]>,
    layout: AttentionLayout,
) -> Result<(), CoreIrError> {
    if query != key || query != value {
        return Err(value_error(
            "Query, key and value should have same sharding.",
        ));
    }
    if query.len() != 4 {
        return Err(value_error("Query sharding must have rank 4."));
    }
    let q_seq = match layout {
        AttentionLayout::Bnth => &query[2],
        AttentionLayout::Btnh => &query[1],
    };
    let head = &query[3];
    if q_seq.is_some() {
        return Err(value_error("Sharding on sequence dim is not allowed."));
    }
    if head.is_some() {
        return Err(value_error("Sharding on head dim is not allowed."));
    }
    if let Some(bias) = bias {
        if bias.len() != 4 {
            return Err(value_error("Bias sharding must have rank 4."));
        }
        let bias_batch = &bias[..2];
        if bias_batch.iter().any(Option::is_some) && bias_batch != &query[..2] {
            return Err(value_error(
                "Query and bias should have same sharding on batch and num_head dim.",
            ));
        }
        if bias[2].is_some() || bias[3].is_some() {
            return Err(value_error("Sharding on bias sequence dim is not allowed."));
        }
    }
    Ok(())
}

/// Contract-only representation of packed sequence offset normalization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedSequenceDescriptor {
    pub query_shape: Vec<usize>,
    pub key_shape: Vec<usize>,
    pub max_segments: usize,
    pub query_token_stride: usize,
    pub key_token_stride: usize,
}

pub fn packed_sequence_descriptor(
    query_shape: &[usize],
    key_shape: &[usize],
    q_offsets_shape: Option<&[usize]>,
    layout: AttentionLayout,
) -> Result<PackedSequenceDescriptor, CoreIrError> {
    if query_shape.len() != 4 || key_shape.len() != 4 {
        return Err(value_error("Q and K must have rank 4"));
    }
    let q = canonical_bnth_shape(query_shape.try_into().unwrap(), layout);
    let k = canonical_bnth_shape(key_shape.try_into().unwrap(), layout);
    Ok(PackedSequenceDescriptor {
        query_shape: query_shape.to_vec(),
        key_shape: key_shape.to_vec(),
        max_segments: get_max_seg_per_batch(q_offsets_shape),
        query_token_stride: q[1].saturating_mul(q[3]),
        key_token_stride: k[1].saturating_mul(k[3]),
    })
}

/// The native provider supplies the actual custom-call lowering.
pub trait CudnnAttentionProvider: Send + Sync {
    fn lower_attention(&self, descriptor: &AttentionCallDescriptor) -> Result<(), SourceError>;
}

/// Keep the source key order stable when callers need the forward/backward
/// subset of FP8 parameters.
pub fn params_from_keys(
    params: &BTreeMap<String, f64>,
    keys: &[&str],
) -> Result<Vec<f64>, CoreIrError> {
    keys.iter()
        .map(|key| {
            params
                .get(*key)
                .copied()
                .ok_or_else(|| value_error(format!("missing fp8 parameter: {key}")))
        })
        .collect()
}

pub fn normalize_layout_name(layout: AttentionLayout) -> &'static str {
    match layout {
        AttentionLayout::Btnh => "BTNH",
        AttentionLayout::Bnth => "BNTH",
    }
}

pub fn output_sharding_from_query(query_spec: &[Option<String>]) -> Vec<Option<String>> {
    query_spec.to_vec()
}

pub fn fp8_key_set() -> BTreeSet<&'static str> {
    FP8_PARAMS_KEYS.iter().copied().collect()
}
