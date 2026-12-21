//! Port of `jax/experimental/random.py`.
pub use crate::_src::prng::*;
pub use crate::_src::random::stateful_rng::StatefulRng;

pub type StatefulPRNG = StatefulRng;

pub fn stateful_rng(seed: u64) -> StatefulPRNG {
    StatefulRng::new(seed)
}
