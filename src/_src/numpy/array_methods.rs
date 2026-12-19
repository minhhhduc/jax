//! Port of `jax/_src/numpy/array_methods.py` (array method metadata helpers).

/// Canonical method names exposed on JAX NumPy arrays.
pub const ARRAY_METHOD_NAMES: &[&str] = &[
    "astype", "reshape", "transpose", "ravel", "flatten", "squeeze", "sum", "mean", "min", "max",
    "argmin", "argmax", "clip", "round", "copy", "tolist",
];
