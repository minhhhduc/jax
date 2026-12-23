//! Public `jax.extend.random` namespace.

use crate::_src::core::{CoreIrError, CoreIrValue};

pub use crate::_src::extend::random::{
    FoldInFn, PrngImpl, PrngSpec, RandomBitsFn, SeedFn, SplitFn, define_prng_impl,
};
pub use crate::_src::random::threefry2x32::threefry_2x32;
pub use crate::random::{core, philox, threefry2x32};

/// Descriptor for the source primitive; native binding and lowering remain opaque.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct PrngPrimitive {
    pub name: &'static str,
    pub multiple_results: bool,
}

#[allow(non_upper_case_globals)]
pub const threefry2x32_p: PrngPrimitive = PrngPrimitive {
    name: "threefry2x32",
    multiple_results: true,
};

pub fn random_seed(
    seeds: &CoreIrValue,
    implementation: &PrngSpec,
) -> Result<CoreIrValue, CoreIrError> {
    implementation.seed(seeds)
}

pub fn seed_with_impl(
    implementation: &PrngSpec,
    seed: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    random_seed(seed, implementation)
}

pub fn threefry_prng_impl() -> PrngSpec {
    crate::_src::random::default_prng_impl()
}

fn unavailable_prng(name: &'static str, tag: &'static str, key_shape: Vec<usize>) -> PrngSpec {
    define_prng_impl(
        key_shape,
        move |_| Err(CoreIrError::UnsupportedProvider { operation: name }),
        move |_, _| Err(CoreIrError::UnsupportedProvider { operation: name }),
        move |_, _, _| Err(CoreIrError::UnsupportedProvider { operation: name }),
        move |_, _| Err(CoreIrError::UnsupportedProvider { operation: name }),
        name,
        tag,
    )
}

pub fn rbg_prng_impl() -> PrngSpec {
    unavailable_prng("jax.extend.random.rbg_prng_impl", "rbg", vec![4])
}

pub fn unsafe_rbg_prng_impl() -> PrngSpec {
    unavailable_prng("jax.extend.random.unsafe_rbg_prng_impl", "urbg", vec![4])
}

pub const RANDOM_PUBLIC_EXPORTS: &[&str] = &[
    "define_prng_impl",
    "random_seed",
    "seed_with_impl",
    "rbg_prng_impl",
    "unsafe_rbg_prng_impl",
    "threefry2x32_p",
    "threefry_2x32",
    "threefry_prng_impl",
];
