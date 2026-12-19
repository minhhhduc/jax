//! Port of `jax/_src/numpy/fft.py` facade over `crate::numpy::fft`.

pub use crate::numpy::fft::{fft, fftfreq, fftshift, ifft, ifftshift, irfft, rfft, rfftfreq};
