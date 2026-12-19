//! Port of `jax/_src/lax/fft.py` facade over `crate::numpy::fft`.

pub use crate::numpy::fft::{fft, ifft, irfft, rfft};
