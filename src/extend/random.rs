//! Public `jax.extend.random` namespace.

pub use crate::_src::extend::random::{
    FoldInFn, PrngImpl, PrngSpec, RandomBitsFn, SeedFn, SplitFn, define_prng_impl,
};
pub use crate::random::{core, philox, threefry2x32};
