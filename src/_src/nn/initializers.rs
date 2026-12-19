//! Port of `jax/_src/nn/initializers.py` (parameter initializers backed by Threefry PRNG).

use std::f64::consts::PI;

use crate::_src::random::core::uniform_f64;
use crate::_src::random::prng::PrngKey;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FanMode {
    FanIn,
    FanOut,
    FanAvg,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Distribution {
    Uniform,
    Normal,
}

pub fn zeros(n: usize) -> Vec<f64> {
    vec![0.0; n]
}

pub fn ones(n: usize) -> Vec<f64> {
    vec![1.0; n]
}

pub fn constant(value: f64, n: usize) -> Vec<f64> {
    vec![value; n]
}

/// Uniform samples in `[0, scale)`.
pub fn uniform(key: PrngKey, n: usize, scale: f64) -> Vec<f64> {
    uniform_f64(key, n, 0.0, scale)
}

/// Standard normal samples scaled by `stddev` using the Box-Muller transform.
pub fn normal(key: PrngKey, n: usize, stddev: f64) -> Vec<f64> {
    let pairs = n.div_ceil(2);
    let u = uniform_f64(key, pairs * 2, 1e-12, 1.0);
    let mut out = Vec::with_capacity(n);
    for i in 0..pairs {
        let r = (-2.0 * u[2 * i].ln()).sqrt();
        let theta = 2.0 * PI * u[2 * i + 1];
        out.push(stddev * r * theta.cos());
        if out.len() < n {
            out.push(stddev * r * theta.sin());
        }
    }
    out
}

pub fn variance_scaling(
    key: PrngKey,
    fan_in: usize,
    fan_out: usize,
    scale: f64,
    mode: FanMode,
    distribution: Distribution,
) -> Vec<f64> {
    let n = fan_in.saturating_mul(fan_out);
    let denom = match mode {
        FanMode::FanIn => fan_in.max(1) as f64,
        FanMode::FanOut => fan_out.max(1) as f64,
        FanMode::FanAvg => ((fan_in + fan_out) as f64 / 2.0).max(1.0),
    };
    let variance = scale / denom;
    match distribution {
        Distribution::Normal => normal(key, n, variance.sqrt()),
        Distribution::Uniform => {
            let limit = (3.0 * variance).sqrt();
            uniform_f64(key, n, -limit, limit)
        }
    }
}

pub fn glorot_uniform(key: PrngKey, fan_in: usize, fan_out: usize) -> Vec<f64> {
    variance_scaling(key, fan_in, fan_out, 1.0, FanMode::FanAvg, Distribution::Uniform)
}

pub fn glorot_normal(key: PrngKey, fan_in: usize, fan_out: usize) -> Vec<f64> {
    variance_scaling(key, fan_in, fan_out, 1.0, FanMode::FanAvg, Distribution::Normal)
}

pub fn he_uniform(key: PrngKey, fan_in: usize, fan_out: usize) -> Vec<f64> {
    variance_scaling(key, fan_in, fan_out, 2.0, FanMode::FanIn, Distribution::Uniform)
}

pub fn he_normal(key: PrngKey, fan_in: usize, fan_out: usize) -> Vec<f64> {
    variance_scaling(key, fan_in, fan_out, 2.0, FanMode::FanIn, Distribution::Normal)
}

pub fn lecun_uniform(key: PrngKey, fan_in: usize, fan_out: usize) -> Vec<f64> {
    variance_scaling(key, fan_in, fan_out, 1.0, FanMode::FanIn, Distribution::Uniform)
}

pub fn lecun_normal(key: PrngKey, fan_in: usize, fan_out: usize) -> Vec<f64> {
    variance_scaling(key, fan_in, fan_out, 1.0, FanMode::FanIn, Distribution::Normal)
}
