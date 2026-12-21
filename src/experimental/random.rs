//! Port of `jax/experimental/random.py`.
pub use crate::_src::prng::*;
pub use crate::_src::random::stateful_rng::StatefulRng;

pub type StatefulPRNG = StatefulRng;

pub fn stateful_rng(seed: u64) -> StatefulPRNG {
    StatefulRng::new(seed)
}

pub fn stateful_rng_with_impl(
    seed: u64,
    impl_name: Option<&str>,
) -> Result<StatefulPRNG, crate::_src::core::CoreIrError> {
    if let Some(impl_name) = impl_name.filter(|name| *name != "threefry2x32") {
        return Err(crate::_src::core::CoreIrError::Source(
            crate::_src::core::SourceError::new(
                crate::_src::core::SourceErrorClass::ValueError,
                format!("unsupported PRNG implementation: {impl_name}"),
            ),
        ));
    }
    Ok(StatefulRng::new(seed))
}
