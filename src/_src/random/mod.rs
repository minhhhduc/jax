//! Port of `jax/_src/random/` (PRNG implementations).

pub mod core;
pub mod philox2x32;
pub mod philox4x32;
pub mod prng;
pub mod rbg;
pub mod stateful_rng;
pub mod threefry2x32;
pub mod threefry4x32;

use std::sync::{Arc, OnceLock};

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::extend::random::{define_prng_impl, PrngSpec};
use crate::_src::ndarray_host::NdArrayValue;

pub use core::*;
pub use prng::PrngKey;

/// Source `core.py` key and array aliases at the Rust host-array boundary.
pub type Key = CoreIrValue;
pub type RealArray = CoreIrValue;
pub type IntegerArray = CoreIrValue;
pub type Shape = Vec<usize>;
pub type DTypeLikeInt = crate::_src::dtypes::DType;
pub type DTypeLikeUInt = crate::_src::dtypes::DType;
pub type DTypeLikeFloat = crate::_src::dtypes::DType;
pub type KeyDTypeLike = PrngSpec;
pub type PRNGSpec = PrngSpec;
pub type PRNGSpecDesc = PrngSpec;

/// Return the source default threefry implementation descriptor.
pub fn default_prng_impl() -> PRNGSpec {
    static DEFAULT: OnceLock<PRNGSpec> = OnceLock::new();
    DEFAULT
        .get_or_init(|| {
            define_prng_impl(
                vec![2],
                |seed| crate::random::random_seed(seed),
                |key, shape| crate::random::split(key, shape),
                |key, bit_width, shape| crate::random::random_bits(key, bit_width, shape),
                |key, data| crate::random::fold_in(key, data),
                "threefry2x32",
                "fry",
            )
        })
        .clone()
}

/// Resolve the supported source PRNG name at the frontend boundary.
pub fn resolve_prng_impl(name: Option<&str>) -> Result<PRNGSpec, CoreIrError> {
    match name {
        None | Some("threefry2x32") | Some("fry") => Ok(default_prng_impl()),
        Some(name) => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "unrecognized PRNG implementation \"{name}\". Did you mean one of: \"threefry2x32\"?"
            ),
        ))),
    }
}

pub fn key_dtype(name: Option<&str>) -> Result<PRNGSpec, CoreIrError> {
    resolve_prng_impl(name)
}

/// Construct a scalar physical threefry key from a scalar integer seed.
pub fn key(
    seed: u64,
    impl_name: Option<&str>,
    dtype_name: Option<&str>,
) -> Result<Key, CoreIrError> {
    if impl_name.is_some() && dtype_name.is_some() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "Cannot specify both `impl` and `dtype` arguments to jax.random.key",
        )));
    }
    resolve_prng_impl(dtype_name.or(impl_name))?;
    Ok(Arc::new(NdArrayValue::from_vec_u32(
        crate::random::threefry2x32::threefry_seed(seed).to_vec(),
    )) as Key)
}

#[allow(non_snake_case)]
pub fn PRNGKey(seed: u64, impl_name: Option<&str>) -> Result<Key, CoreIrError> {
    key(seed, impl_name, None)
}

pub fn key_impl(keys: &Key) -> Result<PRNGSpec, CoreIrError> {
    crate::random::threefry2x32::check_key(keys)?;
    Ok(default_prng_impl())
}

pub fn clone(key: &Key) -> Key {
    Arc::clone(key)
}

pub fn random_clone_p(key: &Key) -> Key {
    clone(key)
}
