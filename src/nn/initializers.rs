//! Public `jax.nn.initializers` facade.

use crate::_src::random::prng::PrngKey;

pub use crate::_src::nn::initializers::*;

/// Source `Initializer` callback shape for Rust-owned array initializers.
pub type Initializer = fn(PrngKey, usize, usize) -> Vec<f64>;

pub fn kaiming_uniform(key: PrngKey, fan_in: usize, fan_out: usize) -> Vec<f64> {
    he_uniform(key, fan_in, fan_out)
}

pub fn kaiming_normal(key: PrngKey, fan_in: usize, fan_out: usize) -> Vec<f64> {
    he_normal(key, fan_in, fan_out)
}

pub fn xavier_uniform(key: PrngKey, fan_in: usize, fan_out: usize) -> Vec<f64> {
    glorot_uniform(key, fan_in, fan_out)
}

pub fn xavier_normal(key: PrngKey, fan_in: usize, fan_out: usize) -> Vec<f64> {
    glorot_normal(key, fan_in, fan_out)
}

pub const NN_INITIALIZER_EXPORTS: &[&str] = &[
    "constant",
    "Initializer",
    "delta_orthogonal",
    "glorot_normal",
    "glorot_uniform",
    "he_normal",
    "he_uniform",
    "kaiming_normal",
    "kaiming_uniform",
    "lecun_normal",
    "lecun_uniform",
    "normal",
    "ones",
    "orthogonal",
    "truncated_normal",
    "uniform",
    "variance_scaling",
    "xavier_normal",
    "xavier_uniform",
    "zeros",
];

pub fn has_initializer_export(name: &str) -> bool {
    NN_INITIALIZER_EXPORTS.contains(&name)
}
