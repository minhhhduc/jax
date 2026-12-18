//! PRNG key and implementation facade following upstream `jax/_src/prng.py`.
//!
//! Re-exports the translated PRNG backends from [`crate::random`].

pub use crate::random::{core, philox, threefry2x32};
