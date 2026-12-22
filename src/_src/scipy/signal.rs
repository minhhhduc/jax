//! Port of `jax/_src/scipy/signal.py` (re-exporting library-backed `jax::scipy`).
pub use crate::scipy::signal::*;

/// Public definitions in the pinned upstream signal module.
pub const SRC_SIGNAL_PUBLIC_EXPORTS: &[&str] = &[
    "fftconvolve",
    "convolve",
    "convolve2d",
    "correlate",
    "correlate2d",
    "detrend",
    "odd_ext",
    "stft",
    "csd",
    "welch",
    "istft",
];

pub fn has_signal_export(name: &str) -> bool {
    SRC_SIGNAL_PUBLIC_EXPORTS.contains(&name)
}

pub fn is_valid_signal_mode(mode: &str) -> bool {
    matches!(mode, "full" | "same" | "valid")
}

pub fn is_valid_signal_method(method: &str) -> bool {
    matches!(method, "auto" | "direct" | "fft")
}
