//! Public `jax.extend.random` namespace and PRNG implementation descriptors.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue};

pub use crate::random::{core, philox, threefry2x32};

pub type SeedFn = Arc<dyn Fn(&CoreIrValue) -> Result<CoreIrValue, CoreIrError> + Send + Sync>;
pub type SplitFn =
    Arc<dyn Fn(&CoreIrValue, &[usize]) -> Result<CoreIrValue, CoreIrError> + Send + Sync>;
pub type RandomBitsFn =
    Arc<dyn Fn(&CoreIrValue, u32, &[usize]) -> Result<CoreIrValue, CoreIrError> + Send + Sync>;
pub type FoldInFn =
    Arc<dyn Fn(&CoreIrValue, u32) -> Result<CoreIrValue, CoreIrError> + Send + Sync>;

/// The callback bundle created by `jax._src.random.prng.PRNGImpl`.
#[derive(Clone)]
pub struct PrngImpl {
    pub key_shape: Vec<usize>,
    pub seed: SeedFn,
    pub split: SplitFn,
    pub random_bits: RandomBitsFn,
    pub fold_in: FoldInFn,
    pub name: String,
    pub tag: String,
}

/// Hashable handle corresponding to `jax._src.random.PRNGSpec`.
#[derive(Clone)]
pub struct PrngSpec(Arc<PrngImpl>);

impl PrngSpec {
    pub fn implementation(&self) -> &PrngImpl {
        &self.0
    }

    pub fn key_shape(&self) -> &[usize] {
        &self.0.key_shape
    }

    pub fn name(&self) -> &str {
        &self.0.name
    }

    pub fn tag(&self) -> &str {
        &self.0.tag
    }

    pub fn seed(&self, value: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        (self.0.seed)(value)
    }

    pub fn split(&self, value: &CoreIrValue, shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
        (self.0.split)(value, shape)
    }

    pub fn random_bits(
        &self,
        value: &CoreIrValue,
        bit_width: u32,
        shape: &[usize],
    ) -> Result<CoreIrValue, CoreIrError> {
        (self.0.random_bits)(value, bit_width, shape)
    }

    pub fn fold_in(&self, value: &CoreIrValue, data: u32) -> Result<CoreIrValue, CoreIrError> {
        (self.0.fold_in)(value, data)
    }
}

impl fmt::Debug for PrngSpec {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PrngSpec")
            .field("key_shape", &self.0.key_shape)
            .field("name", &self.0.name)
            .field("tag", &self.0.tag)
            .finish()
    }
}

impl PartialEq for PrngSpec {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for PrngSpec {}

impl Hash for PrngSpec {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.0).hash(state);
    }
}

/// Build the source-compatible PRNG descriptor without executing native PRNG code.
pub fn define_prng_impl<S, Sp, R, F>(
    key_shape: impl Into<Vec<usize>>,
    seed: S,
    split: Sp,
    random_bits: R,
    fold_in: F,
    name: impl Into<String>,
    tag: impl Into<String>,
) -> PrngSpec
where
    S: Fn(&CoreIrValue) -> Result<CoreIrValue, CoreIrError> + Send + Sync + 'static,
    Sp: Fn(&CoreIrValue, &[usize]) -> Result<CoreIrValue, CoreIrError> + Send + Sync + 'static,
    R: Fn(&CoreIrValue, u32, &[usize]) -> Result<CoreIrValue, CoreIrError> + Send + Sync + 'static,
    F: Fn(&CoreIrValue, u32) -> Result<CoreIrValue, CoreIrError> + Send + Sync + 'static,
{
    PrngSpec(Arc::new(PrngImpl {
        key_shape: key_shape.into(),
        seed: Arc::new(seed),
        split: Arc::new(split),
        random_bits: Arc::new(random_bits),
        fold_in: Arc::new(fold_in),
        name: name.into(),
        tag: tag.into(),
    }))
}
