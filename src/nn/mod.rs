//! Public `jax.nn` namespace re-exporting `jax._src.nn.functions` and `initializers`.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
pub use crate::_src::cudnn::scaled_matmul_stablehlo::{BlockScaleConfig, DotDimensionNumbers};
pub use crate::_src::nn::functions::*;
pub mod initializers;
pub use initializers::*;

fn source_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::ValueError, message)
}

/// Public `jax.nn` names from `__init__.py` and its type stub.
pub const NN_PUBLIC_EXPORTS: &[&str] = &[
    "celu",
    "dot_product_attention",
    "elu",
    "gelu",
    "get_scaled_dot_general_config",
    "glu",
    "hard_sigmoid",
    "hard_silu",
    "hard_swish",
    "hard_tanh",
    "identity",
    "leaky_relu",
    "log1mexp",
    "log_sigmoid",
    "log_softmax",
    "logmeanexp",
    "logsumexp",
    "mish",
    "one_hot",
    "relu",
    "relu6",
    "scaled_dot_general",
    "scaled_matmul",
    "selu",
    "sigmoid",
    "silu",
    "soft_sign",
    "softmax",
    "softplus",
    "sparse_plus",
    "sparse_sigmoid",
    "squareplus",
    "standardize",
    "swish",
    "tanh",
    "initializers",
];

/// Compact source signature receipts for the public `.pyi` overload/default contract.
pub const NN_PUBLIC_SIGNATURES: &[&str] = &[
    "celu(x, alpha=)",
    "dot_product_attention(query, key, value, bias=None, mask=None, scale=None, is_causal=False, query_seq_lengths=None, key_value_seq_lengths=None, local_window_size=None, implementation=None, return_residual=False|True)",
    "elu(x, alpha=)",
    "gelu(x, approximate=False)",
    "get_scaled_dot_general_config(mode, global_scale=None)",
    "glu(x, axis=-1)",
    "hard_sigmoid(x)",
    "hard_silu(x)",
    "hard_swish(x)",
    "hard_tanh(x)",
    "identity(x)",
    "leaky_relu(x, negative_slope=)",
    "log_sigmoid(x)",
    "log_softmax(x, axis=None, where=None)",
    "logmeanexp(x, axis=None, where=None, keepdims=False)",
    "logsumexp(a, axis=None, b=None, keepdims=False, return_sign=False, where=None)",
    "mish(x)",
    "one_hot(x, num_classes, dtype=, axis=, out_sharding=None)",
    "relu(x)",
    "relu6(x)",
    "scaled_dot_general(lhs, rhs, dimension_numbers, preferred_element_type=float32, configs=None, implementation=None)",
    "scaled_matmul(lhs, rhs, lhs_scales, rhs_scales, preferred_element_type=float32)",
    "selu(x)",
    "sigmoid(x)",
    "silu(x)",
    "soft_sign(x)",
    "softmax(x, axis=None, where=None)",
    "softplus(x)",
    "sparse_plus(x)",
    "sparse_sigmoid(x)",
    "squareplus(x, b=)",
    "standardize(x, axis=None, mean=None, variance=None, epsilon=, where=None)",
    "swish(x)",
    "tanh(x, /)",
    "log1mexp(x)",
];

pub fn has_nn_export(name: &str) -> bool {
    NN_PUBLIC_EXPORTS.contains(&name)
}

/// Public alias required by `jax.nn.__init__.py`.
pub fn hard_swish(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    crate::_src::nn::functions::hard_silu(x)
}

/// Public `jax.numpy.tanh` alias used by the source `jax.nn` facade.
pub fn tanh(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let host = (&**x as &dyn std::any::Any)
        .downcast_ref::<crate::_src::host_array::HostArray>()
        .ok_or_else(|| source_error("expected a host array"))?;
    let result =
        crate::_src::lax_reference::tanh(host).map_err(|error| source_error(error.to_string()))?;
    Ok(Arc::new(result) as CoreIrValue)
}

/// Build the source scaled-dot quantization descriptor without touching a native kernel.
pub fn get_scaled_dot_general_config(
    mode: &str,
    global_scale: Option<f32>,
) -> Result<BlockScaleConfig, CoreIrError> {
    let config = match mode {
        "nvfp4" => BlockScaleConfig::new(
            mode,
            16,
            "float4_e2m1fn",
            "float8_e4m3fn",
            Some(global_scale.unwrap_or(1.0)),
            false,
        ),
        "mxfp8" => BlockScaleConfig::new(mode, 32, "float8_e4m3fn", "float8_e8m0fnu", None, false),
        "mxfp4" => {
            if global_scale.is_some() {
                return Err(CoreIrError::Source(source_error(
                    "mxfp4 does not use a global_scale; its E8M0 block scales cover the whole range.",
                )));
            }
            BlockScaleConfig::new(mode, 32, "float4_e2m1fn", "float8_e8m0fnu", None, false)
        }
        other => {
            return Err(CoreIrError::Source(source_error(format!(
                "Unsupported mode: {other}"
            ))));
        }
    };
    config.validate()?;
    Ok(config)
}

fn host_shape(value: &CoreIrValue) -> Result<Vec<usize>, CoreIrError> {
    (&**value as &dyn std::any::Any)
        .downcast_ref::<crate::_src::host_array::HostArray>()
        .map(|array| array.shape().to_vec())
        .ok_or_else(|| CoreIrError::Source(source_error("expected a host array")))
}

/// Validate the source contract and leave numerical execution to the native provider.
pub fn scaled_dot_general(
    lhs: &CoreIrValue,
    rhs: &CoreIrValue,
    dimension_numbers: DotDimensionNumbers,
    preferred_element_type: Option<&str>,
    configs: Option<[BlockScaleConfig; 3]>,
    _implementation: Option<&str>,
) -> Result<CoreIrValue, CoreIrError> {
    let lhs_shape = host_shape(lhs)?;
    let rhs_shape = host_shape(rhs)?;
    crate::_src::cudnn::scaled_matmul_stablehlo::scaled_dot_general_descriptor(
        &lhs_shape,
        &rhs_shape,
        dimension_numbers,
        preferred_element_type,
        configs,
    )?;
    Err(CoreIrError::UnsupportedProvider {
        operation: "jax.nn.scaled_dot_general native provider",
    })
}

/// Validate scaled-matmul inputs; the quantized native implementation remains a provider.
pub fn scaled_matmul(
    lhs: &CoreIrValue,
    rhs: &CoreIrValue,
    lhs_scales: &CoreIrValue,
    rhs_scales: &CoreIrValue,
    _preferred_element_type: Option<&str>,
) -> Result<CoreIrValue, CoreIrError> {
    let lhs_shape = host_shape(lhs)?;
    let rhs_shape = host_shape(rhs)?;
    let lhs_scale_shape = host_shape(lhs_scales)?;
    let rhs_scale_shape = host_shape(rhs_scales)?;
    if lhs_shape.len() < 2
        || rhs_shape.len() < 2
        || lhs_scale_shape.is_empty()
        || rhs_scale_shape.is_empty()
    {
        return Err(CoreIrError::Source(source_error(
            "scaled_matmul expects rank-2 operands and non-empty scale arrays",
        )));
    }
    Err(CoreIrError::UnsupportedProvider {
        operation: "jax.nn.scaled_matmul native provider",
    })
}
