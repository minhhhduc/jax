//! Frontend launch contracts from `jax/docs/401/cute_dsl_jax/cute_dsl_jax_kernels.py`.
//!
//! CuTe/CUDA kernel bodies stay at the native boundary. This module validates
//! tensor shapes and builds the grid/block/stream descriptors passed to them.

use super::dtypes::DType;
use std::fmt;

pub type CuStream = u64;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CuteTensor {
    pub shape: Vec<usize>,
    pub dtype: DType,
}

impl CuteTensor {
    pub fn new(shape: impl Into<Vec<usize>>, dtype: DType) -> Self {
        Self { shape: shape.into(), dtype }
    }

    pub fn elements(&self) -> Option<usize> {
        self.shape.iter().try_fold(1usize, |size, dim| size.checked_mul(*dim))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ErrorKind {
    TypeError,
    ValueError,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CuteDslError {
    pub kind: ErrorKind,
    pub message: String,
}

impl CuteDslError {
    fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self { kind, message: message.into() }
    }
}

impl fmt::Display for CuteDslError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for CuteDslError {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KernelKind {
    VectorAdd,
    Saxpy,
    Relu,
    FusedBiasRelu,
    Gemm,
    ElementwiseAdd,
}

impl fmt::Display for KernelKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::VectorAdd => "vector_add",
            Self::Saxpy => "saxpy",
            Self::Relu => "relu",
            Self::FusedBiasRelu => "fused_bias_relu",
            Self::Gemm => "gemm",
            Self::ElementwiseAdd => "elementwise_add",
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ScalarArgument {
    Int { name: &'static str, value: usize },
    Float { name: &'static str, value: f64 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct KernelDescriptor {
    pub kind: KernelKind,
    pub tensors: Vec<CuteTensor>,
    pub scalars: Vec<ScalarArgument>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LaunchDescriptor {
    pub kernel: KernelDescriptor,
    pub stream: CuStream,
    pub grid: [usize; 3],
    pub block: [usize; 3],
}

fn shape_error(message: impl Into<String>) -> CuteDslError {
    CuteDslError::new(ErrorKind::ValueError, message)
}

fn require_same_shape(tensors: &[&CuteTensor]) -> Result<(), CuteDslError> {
    let Some(first) = tensors.first() else {
        return Err(shape_error("at least one tensor is required"));
    };
    if tensors.iter().any(|tensor| tensor.shape != first.shape) {
        return Err(shape_error("CuTe tensors must have matching shapes"));
    }
    Ok(())
}

fn require_rank(tensor: &CuteTensor, rank: usize) -> Result<(), CuteDslError> {
    if tensor.shape.len() != rank {
        return Err(shape_error(format!("expected rank-{rank} tensor, got rank {}", tensor.shape.len())));
    }
    Ok(())
}

fn elements(tensor: &CuteTensor) -> Result<usize, CuteDslError> {
    tensor
        .elements()
        .ok_or_else(|| CuteDslError::new(ErrorKind::ValueError, "tensor element count overflow"))
}

fn ceil_div(value: usize, divisor: usize) -> Result<usize, CuteDslError> {
    value
        .checked_add(divisor - 1)
        .map(|value| value / divisor)
        .ok_or_else(|| shape_error("launch grid size overflow"))
}

fn launch(
    kernel: KernelDescriptor,
    stream: CuStream,
    grid: [usize; 3],
    block: [usize; 3],
) -> LaunchDescriptor {
    LaunchDescriptor { kernel, stream, grid, block }
}

pub fn vector_add_kernel(
    a: &CuteTensor,
    b: &CuteTensor,
    c: &CuteTensor,
) -> Result<KernelDescriptor, CuteDslError> {
    require_rank(a, 3)?;
    require_same_shape(&[a, b, c])?;
    Ok(KernelDescriptor { kind: KernelKind::VectorAdd, tensors: vec![a.clone(), b.clone(), c.clone()], scalars: Vec::new() })
}

pub fn launch_vector_add(
    stream: CuStream,
    a: &CuteTensor,
    b: &CuteTensor,
    c: &CuteTensor,
) -> Result<LaunchDescriptor, CuteDslError> {
    let kernel = vector_add_kernel(a, b, c)?;
    Ok(launch(kernel, stream, [a.shape[2], 1, 1], [a.shape[1], 1, 1]))
}

pub fn saxpy_kernel(
    x: &CuteTensor,
    y: &CuteTensor,
    out: &CuteTensor,
    alpha: f64,
) -> Result<KernelDescriptor, CuteDslError> {
    require_rank(x, 3)?;
    require_same_shape(&[x, y, out])?;
    Ok(KernelDescriptor {
        kind: KernelKind::Saxpy,
        tensors: vec![x.clone(), y.clone(), out.clone()],
        scalars: vec![ScalarArgument::Float { name: "alpha", value: alpha }],
    })
}

pub fn launch_saxpy(
    stream: CuStream,
    x: &CuteTensor,
    y: &CuteTensor,
    out: &CuteTensor,
    alpha: f64,
) -> Result<LaunchDescriptor, CuteDslError> {
    let kernel = saxpy_kernel(x, y, out, alpha)?;
    Ok(launch(kernel, stream, [x.shape[2], 1, 1], [x.shape[1], 1, 1]))
}

pub fn relu_kernel(
    x: &CuteTensor,
    out: &CuteTensor,
    n: usize,
) -> Result<KernelDescriptor, CuteDslError> {
    if elements(x)? != n || elements(out)? != n {
        return Err(shape_error("ReLU N must match input and output element counts"));
    }
    Ok(KernelDescriptor {
        kind: KernelKind::Relu,
        tensors: vec![x.clone(), out.clone()],
        scalars: vec![ScalarArgument::Int { name: "N", value: n }],
    })
}

pub fn launch_relu(
    stream: CuStream,
    x: &CuteTensor,
    out: &CuteTensor,
    n: usize,
) -> Result<LaunchDescriptor, CuteDslError> {
    const BLOCK_SIZE: usize = 256;
    let kernel = relu_kernel(x, out, n)?;
    Ok(launch(kernel, stream, [ceil_div(n, BLOCK_SIZE)?, 1, 1], [BLOCK_SIZE, 1, 1]))
}

pub fn fused_bias_relu_kernel(
    x: &CuteTensor,
    bias: &CuteTensor,
    out: &CuteTensor,
    n: usize,
    width: usize,
) -> Result<KernelDescriptor, CuteDslError> {
    if width == 0 || elements(x)? != n || elements(out)? != n || elements(bias)? != width {
        return Err(shape_error("fused bias ReLU dimensions do not match N and width"));
    }
    Ok(KernelDescriptor {
        kind: KernelKind::FusedBiasRelu,
        tensors: vec![x.clone(), bias.clone(), out.clone()],
        scalars: vec![
            ScalarArgument::Int { name: "N", value: n },
            ScalarArgument::Int { name: "width", value: width },
        ],
    })
}

pub fn launch_fused_bias_relu(
    stream: CuStream,
    x: &CuteTensor,
    bias: &CuteTensor,
    out: &CuteTensor,
    n: usize,
    width: usize,
) -> Result<LaunchDescriptor, CuteDslError> {
    const BLOCK_SIZE: usize = 256;
    let kernel = fused_bias_relu_kernel(x, bias, out, n, width)?;
    Ok(launch(kernel, stream, [ceil_div(n, BLOCK_SIZE)?, 1, 1], [BLOCK_SIZE, 1, 1]))
}

pub fn gemm_kernel(
    a: &CuteTensor,
    b: &CuteTensor,
    d: &CuteTensor,
    m: usize,
    n: usize,
    k: usize,
    block_m: usize,
    block_n: usize,
) -> Result<KernelDescriptor, CuteDslError> {
    if elements(a)? != m.checked_mul(k).ok_or_else(|| shape_error("GEMM A size overflow"))?
        || elements(b)? != k.checked_mul(n).ok_or_else(|| shape_error("GEMM B size overflow"))?
        || elements(d)? != m.checked_mul(n).ok_or_else(|| shape_error("GEMM D size overflow"))?
        || block_m == 0
        || block_n == 0
    {
        return Err(shape_error("GEMM dimensions do not match tensor sizes"));
    }
    Ok(KernelDescriptor {
        kind: KernelKind::Gemm,
        tensors: vec![a.clone(), b.clone(), d.clone()],
        scalars: vec![
            ScalarArgument::Int { name: "M", value: m },
            ScalarArgument::Int { name: "N", value: n },
            ScalarArgument::Int { name: "K", value: k },
            ScalarArgument::Int { name: "BLOCK_M", value: block_m },
            ScalarArgument::Int { name: "BLOCK_N", value: block_n },
        ],
    })
}

pub fn launch_gemm(
    stream: CuStream,
    a: &CuteTensor,
    b: &CuteTensor,
    d: &CuteTensor,
    m: usize,
    n: usize,
    k: usize,
) -> Result<LaunchDescriptor, CuteDslError> {
    const BLOCK_M: usize = 64;
    const BLOCK_N: usize = 64;
    let kernel = gemm_kernel(a, b, d, m, n, k, BLOCK_M, BLOCK_N)?;
    Ok(launch(
        kernel,
        stream,
        [ceil_div(m, BLOCK_M)?, ceil_div(n, BLOCK_N)?, 1],
        [256, 1, 1],
    ))
}

pub fn elementwise_add_kernel(
    a: &CuteTensor,
    b: &CuteTensor,
    c: &CuteTensor,
) -> Result<KernelDescriptor, CuteDslError> {
    require_rank(a, 2)?;
    require_same_shape(&[a, b, c])?;
    Ok(KernelDescriptor { kind: KernelKind::ElementwiseAdd, tensors: vec![a.clone(), b.clone(), c.clone()], scalars: Vec::new() })
}

pub fn launch_elementwise_add(
    stream: CuStream,
    a: &CuteTensor,
    b: &CuteTensor,
    c: &CuteTensor,
) -> Result<LaunchDescriptor, CuteDslError> {
    const THREADS_PER_BLOCK: usize = 256;
    let kernel = elementwise_add_kernel(a, b, c)?;
    Ok(launch(
        kernel,
        stream,
        [ceil_div(elements(a)?, THREADS_PER_BLOCK)?, 1, 1],
        [THREADS_PER_BLOCK, 1, 1],
    ))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SplitKey {
    pub seed: u64,
    pub index: u64,
}

#[derive(Clone, Debug)]
pub struct KeyStream {
    seed: u64,
    index: u64,
}

impl Iterator for KeyStream {
    type Item = SplitKey;

    fn next(&mut self) -> Option<Self::Item> {
        let key = SplitKey { seed: self.seed, index: self.index };
        self.index = self.index.checked_add(1)?;
        Some(key)
    }
}

/// Preserve the notebook's infinite split-key stream without emulating the
/// native PRNG implementation.
pub fn split_keys(seed: u64) -> KeyStream {
    KeyStream { seed, index: 0 }
}
