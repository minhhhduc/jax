//! Upstream `jax/_src/nn` modules and wrappers.

pub mod functions;
pub mod initializers;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
pub use crate::_src::cudnn::scaled_matmul_stablehlo::{BlockScaleConfig, DotDimensionNumbers};
pub use crate::_src::nn::functions::*;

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
    "gelu(x, approximate=True)",
    "get_scaled_dot_general_config(mode, global_scale=None)",
    "glu(x, axis=-1)",
    "hard_sigmoid(x)",
    "hard_silu(x)",
    "hard_swish(x)",
    "hard_tanh(x)",
    "identity(x)",
    "leaky_relu(x, negative_slope=)",
    "log_sigmoid(x)",
    "log_softmax(x, axis=-1, where=None)",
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
    "softmax(x, axis=-1, where=None)",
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

/// Operand accepted by `jax::nn` functions (`Array` returns `Array`; `&CoreIrValue` keeps `Result`).
#[doc(hidden)]
pub trait NnOperand {
    type Output;
    fn core_value(&self) -> Result<CoreIrValue, SourceError>;
    fn finish(result: Result<CoreIrValue, SourceError>) -> Self::Output;
}

impl NnOperand for CoreIrValue {
    type Output = Result<CoreIrValue, SourceError>;
    fn core_value(&self) -> Result<CoreIrValue, SourceError> {
        Ok(self.clone())
    }
    fn finish(result: Self::Output) -> Self::Output {
        result
    }
}
impl NnOperand for &CoreIrValue {
    type Output = Result<CoreIrValue, SourceError>;
    fn core_value(&self) -> Result<CoreIrValue, SourceError> {
        Ok((*self).clone())
    }
    fn finish(result: Self::Output) -> Self::Output {
        result
    }
}
impl NnOperand for crate::Array {
    type Output = crate::Array;
    fn core_value(&self) -> Result<CoreIrValue, SourceError> {
        self.to_core().map_err(|err| source_error(err.to_string()))
    }
    fn finish(result: Result<CoreIrValue, SourceError>) -> Self::Output {
        crate::array::or_panic(
            result
                .map_err(CoreIrError::Source)
                .and_then(crate::Array::from_core),
        )
    }
}
impl NnOperand for &crate::Array {
    type Output = crate::Array;
    fn core_value(&self) -> Result<CoreIrValue, SourceError> {
        self.to_core().map_err(|err| source_error(err.to_string()))
    }
    fn finish(result: Result<CoreIrValue, SourceError>) -> Self::Output {
        crate::array::or_panic(
            result
                .map_err(CoreIrError::Source)
                .and_then(crate::Array::from_core),
        )
    }
}

macro_rules! nn_unary {
    ($($name:ident),+ $(,)?) => {
        $(
            pub fn $name<X: NnOperand + ?Sized>(x: &X) -> X::Output {
                X::finish(x.core_value().and_then(|v| crate::_src::nn::functions::$name(&v)))
            }
        )+
    };
}

macro_rules! nn_binary {
    ($($name:ident($arg:ident: $ty:ty)),+ $(,)?) => {
        $(
            pub fn $name<X: NnOperand + ?Sized>(x: &X, $arg: $ty) -> X::Output {
                X::finish(x.core_value().and_then(|v| crate::_src::nn::functions::$name(&v, $arg)))
            }
        )+
    };
}

nn_unary!(
    log1mexp,
    relu,
    sigmoid,
    log_sigmoid,
    softplus,
    silu,
    swish,
    log_softmax,
    softmax,
    selu,
    mish,
    logsumexp,
    identity,
    sparse_plus,
    soft_sign,
    sparse_sigmoid,
    hard_tanh,
    relu6,
    hard_sigmoid,
    hard_silu,
    glu,
    logmeanexp,
);

nn_binary!(
    leaky_relu(negative_slope: f64),
    elu(alpha: f64),
    gelu(approximate: bool),
    celu(alpha: f64),
    squareplus(b: f64),
    standardize(epsilon: f64),
    one_hot(num_classes: usize),
);

/// Public alias required by `jax.nn.__init__.py`.
pub fn hard_swish<X: NnOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(
        x.core_value()
            .and_then(|v| crate::_src::nn::functions::hard_silu(&v)),
    )
}

/// `jax.nn.dot_product_attention`: scaled dot-product attention for 2-D `[T, D]` / `[S, D]` arrays.
pub fn dot_product_attention<
    Q: NnOperand + ?Sized,
    K: NnOperand + ?Sized,
    V: NnOperand + ?Sized,
>(
    query: &Q,
    key: &K,
    value: &V,
    is_causal: bool,
    scale: Option<f64>,
) -> Q::Output {
    Q::finish((|| {
        let qv = query.core_value()?;
        let kv = key.core_value()?;
        let vv = value.core_value()?;
        crate::_src::nn::functions::dot_product_attention(&qv, &kv, &vv, is_causal, scale)
    })())
}

/// Public `jax.numpy.tanh` alias used by the source `jax.nn` facade.
pub fn tanh<X: NnOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(
        x.core_value()
            .and_then(|v| crate::_src::numpy::ufuncs::tanh(&v).map_err(|e| match e {
                CoreIrError::Source(s) => s,
                other => source_error(other.to_string()),
            })),
    )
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

fn fmt_shape(shape: &[usize]) -> String {
    let inner = shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    if shape.len() == 1 {
        format!("({inner},)")
    } else {
        format!("({inner})")
    }
}

fn scaled_dot_general_core(
    lhs: &CoreIrValue,
    rhs: &CoreIrValue,
    dimension_numbers: DotDimensionNumbers,
    preferred_element_type: Option<&str>,
    configs: Option<[BlockScaleConfig; 3]>,
    _implementation: Option<&str>,
) -> Result<CoreIrValue, CoreIrError> {
    let lhs_shape = crate::_src::numpy::lax_numpy::shape(lhs)?;
    let rhs_shape = crate::_src::numpy::lax_numpy::shape(rhs)?;
    crate::_src::cudnn::scaled_matmul_stablehlo::scaled_dot_general_descriptor(
        &lhs_shape,
        &rhs_shape,
        dimension_numbers.clone(),
        preferred_element_type,
        configs.clone(),
    )?;
    if configs.is_none() {
        let dims = (
            (dimension_numbers.lhs_contracting, dimension_numbers.rhs_contracting),
            (dimension_numbers.lhs_batch, dimension_numbers.rhs_batch),
        );
        return crate::_src::lax::lax::dot_general(lhs, rhs, &dims);
    }
    Err(CoreIrError::UnsupportedProvider {
        operation: "jax.nn.scaled_dot_general native provider",
    })
}

/// Validate the source contract and leave numerical execution to the native provider.
pub fn scaled_dot_general<
    A: crate::numpy::NumpyOperand + ?Sized,
    B: crate::numpy::NumpyOperand + ?Sized,
>(
    lhs: &A,
    rhs: &B,
    dimension_numbers: DotDimensionNumbers,
    preferred_element_type: Option<&str>,
    configs: Option<[BlockScaleConfig; 3]>,
    implementation: Option<&str>,
) -> A::Output {
    A::finish((|| {
        let lv = lhs.core_value()?;
        let rv = rhs.core_value()?;
        scaled_dot_general_core(
            &lv,
            &rv,
            dimension_numbers,
            preferred_element_type,
            configs,
            implementation,
        )
    })())
}

fn scaled_matmul_core(
    lhs: &CoreIrValue,
    rhs: &CoreIrValue,
    lhs_scales: &CoreIrValue,
    rhs_scales: &CoreIrValue,
    preferred_element_type: Option<&str>,
) -> Result<CoreIrValue, CoreIrError> {
    let a = crate::_src::numpy::lax_numpy::shape(lhs)?;
    let b = crate::_src::numpy::lax_numpy::shape(rhs)?;
    let sa = crate::_src::numpy::lax_numpy::shape(lhs_scales)?;
    let sb = crate::_src::numpy::lax_numpy::shape(rhs_scales)?;
    if a.len() != 3 || b.len() != 3 || sa.len() != 3 || sb.len() != 3 {
        return Err(CoreIrError::Source(source_error(
            "scaled_matmul requires all inputs to be 3-dimensional arrays",
        )));
    }
    if a[0] != b[0] || a[2] != b[2] {
        return Err(CoreIrError::Source(source_error(format!(
            "scaled_matmul requires inputs a and b to have matching batch (B) and contract (K) dimensions, but got shapes {} and {}",
            fmt_shape(&a),
            fmt_shape(&b)
        ))));
    }
    if sa[0] != sb[0] || sa[2] != sb[2] {
        return Err(CoreIrError::Source(source_error(format!(
            "scaled_matmul requires scales to have matching batch (B) and contract (K) dimensions, but got shapes {} and {}",
            fmt_shape(&sa),
            fmt_shape(&sb)
        ))));
    }
    if sa[1] != a[1] || sb[1] != b[1] {
        return Err(CoreIrError::Source(source_error(format!(
            "scaled_matmul requires scales to match non-contract dimensions of inputs, but got shapes a: {}, b: {}, a_scales: {}, b_scales: {}",
            fmt_shape(&a),
            fmt_shape(&b),
            fmt_shape(&sa),
            fmt_shape(&sb)
        ))));
    }
    let k = a[2];
    let k_blk = sa[2];
    if k_blk == 0 || !k.is_multiple_of(k_blk) {
        return Err(CoreIrError::Source(source_error(format!(
            "scaled_matmul contract dimension {k} must be divisible by scale blocks {k_blk}"
        ))));
    }
    let block = k / k_blk;
    let out_dtype = match preferred_element_type {
        Some(name) => crate::_src::dtypes::DType::parse(name).ok_or_else(|| {
            CoreIrError::Source(source_error(format!(
                "Unsupported preferred_element_type: {name}"
            )))
        })?,
        None => crate::_src::dtypes::DType::Float32,
    };
    let lhs_scales_rep = crate::_src::numpy::lax_numpy::repeat(lhs_scales, block, Some(2))?;
    let rhs_scales_rep = crate::_src::numpy::lax_numpy::repeat(rhs_scales, block, Some(2))?;
    let a_scaled = crate::_src::numpy::ufuncs::multiply(lhs, &lhs_scales_rep)?;
    let b_scaled = crate::_src::numpy::ufuncs::multiply(rhs, &rhs_scales_rep)?;
    let dims = (
        (vec![2usize], vec![2usize]),
        (vec![0usize], vec![0usize]),
    );
    let out = crate::_src::lax::lax::dot_general(&a_scaled, &b_scaled, &dims)?;
    if crate::_src::numpy::lax_numpy::value_dtype(&out)? == out_dtype {
        Ok(out)
    } else {
        crate::_src::lax::lax::convert_element_type(&out, out_dtype)
    }
}

/// Validate scaled-matmul inputs and compose block-scaled matmul from primitives.
pub fn scaled_matmul<
    A: crate::numpy::NumpyOperand + ?Sized,
    B: crate::numpy::NumpyOperand + ?Sized,
    SA: crate::numpy::NumpyOperand + ?Sized,
    SB: crate::numpy::NumpyOperand + ?Sized,
>(
    lhs: &A,
    rhs: &B,
    lhs_scales: &SA,
    rhs_scales: &SB,
    preferred_element_type: Option<&str>,
) -> A::Output {
    A::finish((|| {
        let lv = lhs.core_value()?;
        let rv = rhs.core_value()?;
        let sav = lhs_scales.core_value()?;
        let sbv = rhs_scales.core_value()?;
        scaled_matmul_core(&lv, &rv, &sav, &sbv, preferred_element_type)
    })())
}
