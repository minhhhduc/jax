//! Port of `jax/example_libraries/stax.py` (minimal composable neural-network layers).

use ndarray::{Array1, Array2};

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

pub const DEFAULT_PADDING: &str = "VALID";
pub const DEFAULT_BATCH_NORM_AXIS: &[isize] = &[0, 1, 2];
pub const DEFAULT_BATCH_NORM_EPSILON: f64 = 1e-5;
pub const DEFAULT_DROPOUT_MODE: &str = "train";
pub const DEFAULT_DENSE_W_INIT: &str = "glorot_normal";
pub const DEFAULT_DENSE_B_INIT: &str = "normal";

/// Parameters for a [`dense_apply`] linear layer: `(weights, bias)` where
/// `weights` has row-major shape `[in_dim, out_dim]` and `bias` has length `out_dim`.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseParams {
    pub weights: Vec<f64>,
    pub bias: Vec<f64>,
    pub in_dim: usize,
    pub out_dim: usize,
}

impl DenseParams {
    /// Construct validated dense layer parameters.
    pub fn new(
        weights: Vec<f64>,
        bias: Vec<f64>,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Self, CoreIrError> {
        if weights.len() != in_dim * out_dim {
            return Err(value_error(
                "Dense weights length must equal in_dim * out_dim",
            ));
        }
        if bias.len() != out_dim {
            return Err(value_error("Dense bias length must equal out_dim"));
        }
        Ok(Self {
            weights,
            bias,
            in_dim,
            out_dim,
        })
    }
}

/// Apply a dense affine layer `x @ W + b` to a 2-D row-major `[batch, in_dim]` input.
pub fn dense_apply(
    params: &DenseParams,
    inputs: &[f64],
    batch: usize,
) -> Result<Vec<f64>, CoreIrError> {
    if inputs.len() != batch * params.in_dim {
        return Err(value_error("Dense input length must equal batch * in_dim"));
    }
    let input = Array2::from_shape_vec((batch, params.in_dim), inputs.to_vec())
        .map_err(|_| value_error("Dense input shape is invalid"))?;
    let weights = Array2::from_shape_vec((params.in_dim, params.out_dim), params.weights.clone())
        .map_err(|_| value_error("Dense weight shape is invalid"))?;
    let bias = Array1::from_vec(params.bias.clone());
    let mut out = input.dot(&weights);
    for mut row in out.rows_mut() {
        row += &bias;
    }
    Ok(out.into_raw_vec_and_offset().0)
}

/// Elementwise ReLU layer (`stax.Relu`).
pub fn relu(inputs: &[f64]) -> Vec<f64> {
    inputs.iter().map(|&v| v.max(0.0)).collect()
}

/// Elementwise sigmoid layer (`stax.Sigmoid`).
pub fn sigmoid(inputs: &[f64]) -> Vec<f64> {
    inputs
        .iter()
        .map(|&v| {
            if v >= 0.0 {
                1.0 / (1.0 + (-v).exp())
            } else {
                let e = v.exp();
                e / (1.0 + e)
            }
        })
        .collect()
}

/// Elementwise tanh layer (`stax.Tanh`).
pub fn tanh(inputs: &[f64]) -> Vec<f64> {
    inputs.iter().map(|&v| v.tanh()).collect()
}

/// Stable `log_softmax` over a 1-D slice (`stax.LogSoftmax`).
pub fn log_softmax(inputs: &[f64]) -> Vec<f64> {
    if inputs.is_empty() {
        return Vec::new();
    }
    let max_v = inputs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lse = inputs.iter().map(|&v| (v - max_v).exp()).sum::<f64>().ln() + max_v;
    inputs.iter().map(|&v| v - lse).collect()
}

/// Stable `softmax` over a 1-D slice (`stax.Softmax`).
pub fn softmax(inputs: &[f64]) -> Vec<f64> {
    log_softmax(inputs).into_iter().map(f64::exp).collect()
}

/// Layer normalization over a 1-D feature slice (`stax.LayerNorm`).
pub fn layer_norm(inputs: &[f64], eps: f64) -> Vec<f64> {
    if inputs.is_empty() {
        return Vec::new();
    }
    let mean = inputs.iter().sum::<f64>() / inputs.len() as f64;
    let var = inputs.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / inputs.len() as f64;
    let inv_std = 1.0 / (var + eps).sqrt();
    inputs.iter().map(|&x| (x - mean) * inv_std).collect()
}

/// 1-D max pooling with window size `window` and stride `stride`.
pub fn max_pool_1d(inputs: &[f64], window: usize, stride: usize) -> Vec<f64> {
    if window == 0 || stride == 0 || inputs.len() < window {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut start = 0;
    while start + window <= inputs.len() {
        let m = inputs[start..start + window]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        out.push(m);
        start += stride;
    }
    out
}

/// Average pooling in 1-D with window size `window` and stride `stride`.
pub fn avg_pool_1d(inputs: &[f64], window: usize, stride: usize) -> Vec<f64> {
    if window == 0 || stride == 0 || inputs.len() < window {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut start = 0;
    while start + window <= inputs.len() {
        let avg = inputs[start..start + window].iter().sum::<f64>() / window as f64;
        out.push(avg);
        start += stride;
    }
    out
}

/// Single-channel 2-D valid cross-correlation on row-major `[h, w]` input and `[kh, kw]` kernel.
pub fn conv2d_valid(
    input: &[f64],
    in_shape: (usize, usize),
    kernel: &[f64],
    k_shape: (usize, usize),
) -> Result<Vec<f64>, CoreIrError> {
    let (h, w) = in_shape;
    let (kh, kw) = k_shape;
    if input.len() != h * w || kernel.len() != kh * kw {
        return Err(value_error(
            "input or kernel buffer length does not match shape",
        ));
    }
    if kh == 0 || kw == 0 || kh > h || kw > w {
        return Err(value_error("invalid kernel dimensions for valid conv2d"));
    }
    let oh = h - kh + 1;
    let ow = w - kw + 1;
    let mut out = vec![0.0; oh * ow];
    for r in 0..oh {
        for c in 0..ow {
            let mut sum = 0.0;
            for kr in 0..kh {
                for kc in 0..kw {
                    sum += input[(r + kr) * w + (c + kc)] * kernel[kr * kw + kc];
                }
            }
            out[r * ow + c] = sum;
        }
    }
    Ok(out)
}

/// 2-D max pooling on row-major `[h, w]` input.
pub fn max_pool_2d(
    input: &[f64],
    in_shape: (usize, usize),
    window: (usize, usize),
    stride: (usize, usize),
) -> Vec<f64> {
    let (h, w) = in_shape;
    let (wh, ww) = window;
    let (sh, sw) = stride;
    if wh == 0 || ww == 0 || sh == 0 || sw == 0 || h < wh || w < ww || input.len() != h * w {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut r = 0;
    while r + wh <= h {
        let mut c = 0;
        while c + ww <= w {
            let mut m = f64::NEG_INFINITY;
            for kr in 0..wh {
                for kc in 0..ww {
                    m = m.max(input[(r + kr) * w + (c + kc)]);
                }
            }
            out.push(m);
            c += sw;
        }
        r += sh;
    }
    out
}

/// 2-D average pooling on row-major `[h, w]` input.
pub fn avg_pool_2d(
    input: &[f64],
    in_shape: (usize, usize),
    window: (usize, usize),
    stride: (usize, usize),
) -> Vec<f64> {
    let (h, w) = in_shape;
    let (wh, ww) = window;
    let (sh, sw) = stride;
    if wh == 0 || ww == 0 || sh == 0 || sw == 0 || h < wh || w < ww || input.len() != h * w {
        return Vec::new();
    }
    let area = (wh * ww) as f64;
    let mut out = Vec::new();
    let mut r = 0;
    while r + wh <= h {
        let mut c = 0;
        while c + ww <= w {
            let mut s = 0.0;
            for kr in 0..wh {
                for kc in 0..ww {
                    s += input[(r + kr) * w + (c + kc)];
                }
            }
            out.push(s / area);
            c += sw;
        }
        r += sh;
    }
    out
}

/// Numerically stable softmax cross-entropy loss `-sum(target * log_softmax(logits))`.
pub fn softmax_cross_entropy(logits: &[f64], targets: &[f64]) -> Result<f64, CoreIrError> {
    if logits.is_empty() || logits.len() != targets.len() {
        return Err(value_error(
            "logits and targets must be non-empty and equal length",
        ));
    }
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lse = max + logits.iter().map(|&x| (x - max).exp()).sum::<f64>().ln();
    Ok(-logits
        .iter()
        .zip(targets.iter())
        .map(|(&l, &t)| t * (l - lse))
        .sum::<f64>())
}

/// Numerically stable binary cross-entropy with logits.
pub fn binary_cross_entropy_with_logits(
    logits: &[f64],
    targets: &[f64],
) -> Result<f64, CoreIrError> {
    if logits.is_empty() || logits.len() != targets.len() {
        return Err(value_error(
            "logits and targets must be non-empty and equal length",
        ));
    }
    let sum: f64 = logits
        .iter()
        .zip(targets.iter())
        .map(|(&x, &y)| x.max(0.0) - x * y + (-x.abs()).exp().ln_1p())
        .sum();
    Ok(sum / logits.len() as f64)
}

/// Source layer-construction contract. Numerical execution stays in the existing
/// array/native front-end; this value carries the Python layer's call contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerContract {
    pub name: &'static str,
    pub init_requires_rng: bool,
    pub apply_accepts_rng: bool,
    pub shape_dependent: bool,
    pub input_arity: Option<usize>,
}

impl LayerContract {
    const fn new(
        name: &'static str,
        init_requires_rng: bool,
        apply_accepts_rng: bool,
        shape_dependent: bool,
        input_arity: Option<usize>,
    ) -> Self {
        Self {
            name,
            init_requires_rng,
            apply_accepts_rng,
            shape_dependent,
            input_arity,
        }
    }
}

fn layer(name: &'static str) -> LayerContract {
    LayerContract::new(name, true, true, false, Some(1))
}

fn validate_padding(padding: &str) -> Result<(), CoreIrError> {
    if matches!(padding, "VALID" | "SAME") {
        Ok(())
    } else {
        Err(value_error(format!(
            "padding must be 'VALID' or 'SAME', got {padding:?}"
        )))
    }
}

fn validate_dimension_numbers(
    dimension_numbers: (&str, &str, &str),
    filter_rank: usize,
) -> Result<(), CoreIrError> {
    let (lhs, rhs, out) = dimension_numbers;
    if lhs.len() != rhs.len() || lhs.len() != out.len() || !lhs.contains('N') || !lhs.contains('C')
    {
        return Err(value_error(
            "dimension_numbers must contain equally-ranked N/C specifications",
        ));
    }
    if rhs.matches('I').count() != 1 || rhs.matches('O').count() != 1 {
        return Err(value_error(
            "filter dimension_numbers must contain exactly one I and one O",
        ));
    }
    if rhs.len().saturating_sub(2) != filter_rank {
        return Err(value_error(
            "filter_shape rank does not match dimension_numbers",
        ));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConvolutionDescriptor {
    pub dimension_numbers: (String, String, String),
    pub out_chan: usize,
    pub filter_shape: Vec<usize>,
    pub strides: Vec<usize>,
    pub padding: String,
    pub transposed: bool,
}

impl ConvolutionDescriptor {
    pub fn new(
        dimension_numbers: (&str, &str, &str),
        out_chan: usize,
        filter_shape: &[usize],
        strides: Option<&[usize]>,
        padding: &str,
        transposed: bool,
    ) -> Result<Self, CoreIrError> {
        if out_chan == 0 || filter_shape.is_empty() || filter_shape.contains(&0) {
            return Err(value_error(
                "out_chan and filter_shape dimensions must be positive",
            ));
        }
        let default_strides = vec![1; filter_shape.len()];
        let strides = strides.unwrap_or(&default_strides);
        if strides.len() != filter_shape.len() || strides.contains(&0) {
            return Err(value_error(
                "strides must match filter_shape and be positive",
            ));
        }
        validate_padding(padding)?;
        validate_dimension_numbers(dimension_numbers, filter_shape.len())?;
        Ok(Self {
            dimension_numbers: (
                dimension_numbers.0.to_owned(),
                dimension_numbers.1.to_owned(),
                dimension_numbers.2.to_owned(),
            ),
            out_chan,
            filter_shape: filter_shape.to_vec(),
            strides: strides.to_vec(),
            padding: padding.to_owned(),
            transposed,
        })
    }

    pub fn layer_name(&self) -> &'static str {
        if self.transposed {
            "GeneralConvTranspose"
        } else {
            "GeneralConv"
        }
    }
}

pub fn convolution_descriptor(
    dimension_numbers: (&str, &str, &str),
    out_chan: usize,
    filter_shape: &[usize],
    strides: Option<&[usize]>,
    padding: Option<&str>,
) -> Result<ConvolutionDescriptor, CoreIrError> {
    ConvolutionDescriptor::new(
        dimension_numbers,
        out_chan,
        filter_shape,
        strides,
        padding.unwrap_or(DEFAULT_PADDING),
        false,
    )
}

pub fn convolution_transpose_descriptor(
    dimension_numbers: (&str, &str, &str),
    out_chan: usize,
    filter_shape: &[usize],
    strides: Option<&[usize]>,
    padding: Option<&str>,
) -> Result<ConvolutionDescriptor, CoreIrError> {
    ConvolutionDescriptor::new(
        dimension_numbers,
        out_chan,
        filter_shape,
        strides,
        padding.unwrap_or(DEFAULT_PADDING),
        true,
    )
}

pub fn dense(out_dim: usize) -> Result<LayerContract, CoreIrError> {
    if out_dim == 0 {
        return Err(value_error("out_dim must be positive"));
    }
    Ok(layer("Dense"))
}

#[allow(non_snake_case)]
pub fn Dense(out_dim: usize) -> Result<LayerContract, CoreIrError> {
    dense(out_dim)
}

pub fn general_conv(
    dimension_numbers: (&str, &str, &str),
    out_chan: usize,
    filter_shape: &[usize],
    strides: Option<&[usize]>,
    padding: &str,
) -> Result<LayerContract, CoreIrError> {
    let descriptor = convolution_descriptor(
        dimension_numbers,
        out_chan,
        filter_shape,
        strides,
        Some(padding),
    )?;
    Ok(layer(descriptor.layer_name()))
}

#[allow(non_snake_case)]
pub fn GeneralConv(
    dimension_numbers: (&str, &str, &str),
    out_chan: usize,
    filter_shape: &[usize],
    strides: Option<&[usize]>,
    padding: &str,
) -> Result<LayerContract, CoreIrError> {
    general_conv(dimension_numbers, out_chan, filter_shape, strides, padding)
}

#[allow(non_snake_case)]
pub fn Conv(
    out_chan: usize,
    filter_shape: &[usize],
    strides: Option<&[usize]>,
    padding: &str,
) -> Result<LayerContract, CoreIrError> {
    general_conv(
        ("NHWC", "HWIO", "NHWC"),
        out_chan,
        filter_shape,
        strides,
        padding,
    )
}

pub fn general_conv_transpose(
    dimension_numbers: (&str, &str, &str),
    out_chan: usize,
    filter_shape: &[usize],
    strides: Option<&[usize]>,
    padding: &str,
) -> Result<LayerContract, CoreIrError> {
    let descriptor = convolution_transpose_descriptor(
        dimension_numbers,
        out_chan,
        filter_shape,
        strides,
        Some(padding),
    )?;
    Ok(layer(descriptor.layer_name()))
}

#[allow(non_snake_case)]
pub fn GeneralConvTranspose(
    dimension_numbers: (&str, &str, &str),
    out_chan: usize,
    filter_shape: &[usize],
    strides: Option<&[usize]>,
    padding: &str,
) -> Result<LayerContract, CoreIrError> {
    general_conv_transpose(dimension_numbers, out_chan, filter_shape, strides, padding)
}

#[allow(non_snake_case)]
pub fn Conv1DTranspose(
    out_chan: usize,
    filter_shape: &[usize],
    strides: Option<&[usize]>,
    padding: &str,
) -> Result<LayerContract, CoreIrError> {
    general_conv_transpose(
        ("NHC", "HIO", "NHC"),
        out_chan,
        filter_shape,
        strides,
        padding,
    )
}

#[allow(non_snake_case)]
pub fn ConvTranspose(
    out_chan: usize,
    filter_shape: &[usize],
    strides: Option<&[usize]>,
    padding: &str,
) -> Result<LayerContract, CoreIrError> {
    general_conv_transpose(
        ("NHWC", "HWIO", "NHWC"),
        out_chan,
        filter_shape,
        strides,
        padding,
    )
}

#[allow(non_snake_case)]
pub fn BatchNorm(
    axis: &[isize],
    epsilon: f64,
    center: bool,
    scale: bool,
) -> Result<LayerContract, CoreIrError> {
    if axis.is_empty() || epsilon < 0.0 {
        return Err(value_error(
            "axis must be non-empty and epsilon non-negative",
        ));
    }
    Ok(LayerContract::new("BatchNorm", true, true, false, Some(1)))
}

pub fn batch_norm_default(center: bool, scale: bool) -> Result<LayerContract, CoreIrError> {
    BatchNorm(
        DEFAULT_BATCH_NORM_AXIS,
        DEFAULT_BATCH_NORM_EPSILON,
        center,
        scale,
    )
}

pub fn elementwise(name: &'static str) -> LayerContract {
    LayerContract::new(name, true, true, false, Some(1))
}

pub fn pooling_layer(
    name: &'static str,
    window_shape: &[usize],
    strides: Option<&[usize]>,
    padding: &str,
) -> Result<LayerContract, CoreIrError> {
    pooling_layer_with_spec(name, window_shape, strides, padding, None)
}

pub fn pooling_layer_with_spec(
    name: &'static str,
    window_shape: &[usize],
    strides: Option<&[usize]>,
    padding: &str,
    spec: Option<&str>,
) -> Result<LayerContract, CoreIrError> {
    if window_shape.is_empty() || window_shape.contains(&0) {
        return Err(value_error("window_shape must contain positive dimensions"));
    }
    if let Some(strides) = strides
        && (strides.len() != window_shape.len() || strides.contains(&0))
    {
        return Err(value_error(
            "strides must match window_shape and be positive",
        ));
    }
    validate_padding(padding)?;
    if let Some(spec) = spec
        && (!spec.contains('N') || !spec.contains('C'))
    {
        return Err(value_error("spec must contain N and C axes"));
    }
    Ok(layer(name))
}

#[allow(non_snake_case)]
pub fn MaxPool(
    window_shape: &[usize],
    strides: Option<&[usize]>,
    padding: &str,
) -> Result<LayerContract, CoreIrError> {
    pooling_layer("MaxPool", window_shape, strides, padding)
}

#[allow(non_snake_case)]
pub fn SumPool(
    window_shape: &[usize],
    strides: Option<&[usize]>,
    padding: &str,
) -> Result<LayerContract, CoreIrError> {
    pooling_layer("SumPool", window_shape, strides, padding)
}

#[allow(non_snake_case)]
pub fn AvgPool(
    window_shape: &[usize],
    strides: Option<&[usize]>,
    padding: &str,
) -> Result<LayerContract, CoreIrError> {
    pooling_layer("AvgPool", window_shape, strides, padding)
}

pub fn MaxPoolWithSpec(
    window_shape: &[usize],
    strides: Option<&[usize]>,
    padding: &str,
    spec: &str,
) -> Result<LayerContract, CoreIrError> {
    pooling_layer_with_spec("MaxPool", window_shape, strides, padding, Some(spec))
}

pub fn SumPoolWithSpec(
    window_shape: &[usize],
    strides: Option<&[usize]>,
    padding: &str,
    spec: &str,
) -> Result<LayerContract, CoreIrError> {
    pooling_layer_with_spec("SumPool", window_shape, strides, padding, Some(spec))
}

pub fn AvgPoolWithSpec(
    window_shape: &[usize],
    strides: Option<&[usize]>,
    padding: &str,
    spec: &str,
) -> Result<LayerContract, CoreIrError> {
    pooling_layer_with_spec("AvgPool", window_shape, strides, padding, Some(spec))
}

pub(crate) fn normalize_by_window_size(
    dims: &[usize],
    strides: &[usize],
    padding: &str,
) -> Result<LayerContract, CoreIrError> {
    pooling_layer("AvgPoolRescaler", dims, Some(strides), padding)
}

#[allow(non_snake_case)]
pub const Flatten: LayerContract = LayerContract::new("Flatten", true, true, false, Some(1));
#[allow(non_snake_case)]
pub const Identity: LayerContract = LayerContract::new("Identity", true, true, false, Some(1));
#[allow(non_snake_case)]
pub const FanInSum: LayerContract = LayerContract::new("FanInSum", true, true, false, None);
#[allow(non_upper_case_globals)]
pub const glorot: &str = "glorot_normal";
#[allow(non_upper_case_globals)]
pub const randn: &str = "normal";
#[allow(non_upper_case_globals)]
pub const logsoftmax: &str = "log_softmax";

#[allow(non_upper_case_globals)]
pub const Tanh: LayerContract = LayerContract::new("Tanh", true, true, false, Some(1));
#[allow(non_upper_case_globals)]
pub const Relu: LayerContract = LayerContract::new("Relu", true, true, false, Some(1));
#[allow(non_upper_case_globals)]
pub const Exp: LayerContract = LayerContract::new("Exp", true, true, false, Some(1));
#[allow(non_upper_case_globals)]
pub const LogSoftmax: LayerContract = LayerContract::new("LogSoftmax", true, true, false, Some(1));
#[allow(non_upper_case_globals)]
pub const Softmax: LayerContract = LayerContract::new("Softmax", true, true, false, Some(1));
#[allow(non_upper_case_globals)]
pub const Softplus: LayerContract = LayerContract::new("Softplus", true, true, false, Some(1));
#[allow(non_upper_case_globals)]
pub const Sigmoid: LayerContract = LayerContract::new("Sigmoid", true, true, false, Some(1));
#[allow(non_upper_case_globals)]
pub const Elu: LayerContract = LayerContract::new("Elu", true, true, false, Some(1));
#[allow(non_upper_case_globals)]
pub const LeakyRelu: LayerContract = LayerContract::new("LeakyRelu", true, true, false, Some(1));
#[allow(non_upper_case_globals)]
pub const Selu: LayerContract = LayerContract::new("Selu", true, true, false, Some(1));
#[allow(non_upper_case_globals)]
pub const Gelu: LayerContract = LayerContract::new("Gelu", true, true, false, Some(1));

pub fn fan_out(num: usize) -> Result<LayerContract, CoreIrError> {
    if num == 0 {
        return Err(value_error("num must be positive"));
    }
    Ok(LayerContract::new("FanOut", true, true, false, Some(1)))
}

pub fn fan_in_sum() -> LayerContract {
    FanInSum
}

pub fn fan_in_concat(axis: isize) -> LayerContract {
    let _ = axis;
    LayerContract::new("FanInConcat", true, true, false, None)
}

pub fn fan_in_concat_default() -> LayerContract {
    fan_in_concat(-1)
}

pub fn dropout(rate: f64, mode: &str) -> Result<LayerContract, CoreIrError> {
    if !(0.0 < rate && rate <= 1.0) {
        return Err(value_error("dropout rate must be in (0, 1]"));
    }
    let _ = mode;
    Ok(LayerContract::new("Dropout", true, true, false, Some(1)))
}

#[allow(non_snake_case)]
pub fn Dropout(rate: f64, mode: &str) -> Result<LayerContract, CoreIrError> {
    dropout(rate, mode)
}

pub fn dropout_default(rate: f64) -> Result<LayerContract, CoreIrError> {
    Dropout(rate, DEFAULT_DROPOUT_MODE)
}

pub fn serial(layers: &[LayerContract]) -> Result<LayerContract, CoreIrError> {
    if layers.is_empty() {
        return Err(value_error("serial requires at least one layer"));
    }
    Ok(LayerContract::new("serial", true, true, false, Some(1)))
}

pub fn parallel(layers: &[LayerContract]) -> Result<LayerContract, CoreIrError> {
    if layers.is_empty() {
        return Err(value_error("parallel requires at least one layer"));
    }
    Ok(LayerContract::new(
        "parallel",
        true,
        true,
        false,
        Some(layers.len()),
    ))
}

pub fn shape_dependent() -> LayerContract {
    LayerContract::new("shape_dependent", true, true, true, Some(1))
}

pub fn shape_dependent_with<F>(_make_layer: F) -> LayerContract
where
    F: Fn(&[usize]) -> LayerContract,
{
    shape_dependent()
}
