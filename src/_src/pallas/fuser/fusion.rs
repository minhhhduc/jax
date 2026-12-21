//! Full port of `jax/_src/pallas/fuser/fusion.py`.

use std::sync::Arc;

use crate::_src::core::SourceError;
use crate::_src::dtypes::DType;

/// Static shape/dtype metadata descriptor for fusion inputs and outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorType {
    pub shape: Vec<usize>,
    pub dtype: DType,
}

impl TensorType {
    pub fn new(shape: Vec<usize>, dtype: DType) -> Self {
        Self { shape, dtype }
    }
}

/// Wraps a fused computation together with its input and output types.
pub struct Fusion<A, K> {
    pub func: Arc<dyn Fn(A) -> Result<K, SourceError> + Send + Sync>,
    pub in_type: Vec<TensorType>,
    pub out_type: Vec<TensorType>,
    pub strict_mode: bool,
}

impl<A, K> Fusion<A, K> {
    pub fn new(
        func: impl Fn(A) -> Result<K, SourceError> + Send + Sync + 'static,
        in_type: Vec<TensorType>,
        out_type: Vec<TensorType>,
        strict_mode: bool,
    ) -> Self {
        Self {
            func: Arc::new(func),
            in_type,
            out_type,
            strict_mode,
        }
    }

    /// Constructor matching the source dataclass default `strict_mode=True`.
    pub fn with_defaults(
        func: impl Fn(A) -> Result<K, SourceError> + Send + Sync + 'static,
        in_type: Vec<TensorType>,
        out_type: Vec<TensorType>,
    ) -> Self {
        Self::new(func, in_type, out_type, true)
    }

    pub fn call(&self, args: A) -> Result<K, SourceError> {
        (self.func)(args)
    }

    pub fn shape(&self) -> Vec<Vec<usize>> {
        self.out_type.iter().map(|t| t.shape.clone()).collect()
    }

    pub fn dtype(&self) -> Vec<DType> {
        self.out_type.iter().map(|t| t.dtype).collect()
    }

    pub fn out_type(&self) -> &[TensorType] {
        &self.out_type
    }

    pub const fn strict_mode(&self) -> bool {
        self.strict_mode
    }

    pub fn in_shape(&self) -> Vec<Vec<usize>> {
        self.in_type.iter().map(|t| t.shape.clone()).collect()
    }

    pub fn in_dtype(&self) -> Vec<DType> {
        self.in_type.iter().map(|t| t.dtype).collect()
    }
}
