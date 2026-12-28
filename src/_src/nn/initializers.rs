//! Port of `jax/_src/nn/initializers.py` (parameter initializers backed by Threefry PRNG).

use std::f64::consts::PI;

use crate::_src::core::{SourceError, SourceErrorClass};
use crate::_src::random::core::uniform_f64;
use crate::_src::random::prng::PrngKey;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FanMode {
    FanIn,
    FanOut,
    FanAvg,
    FanGeoAvg,
}

impl FanMode {
    pub fn parse(value: &str) -> Result<Self, SourceError> {
        match value {
            "fan_in" => Ok(Self::FanIn),
            "fan_out" => Ok(Self::FanOut),
            "fan_avg" => Ok(Self::FanAvg),
            "fan_geo_avg" => Ok(Self::FanGeoAvg),
            _ => Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!("invalid mode for variance scaling initializer: {value}"),
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Distribution {
    Uniform,
    Normal,
    TruncatedNormal,
}

impl Distribution {
    pub fn parse(value: &str) -> Result<Self, SourceError> {
        match value {
            "uniform" => Ok(Self::Uniform),
            "normal" => Ok(Self::Normal),
            "truncated_normal" => Ok(Self::TruncatedNormal),
            _ => Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!("invalid distribution for variance scaling initializer: {value}"),
            )),
        }
    }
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
        FanMode::FanGeoAvg => ((fan_in as f64 * fan_out as f64).sqrt()).max(1.0),
    };
    let variance = scale / denom;
    match distribution {
        Distribution::Normal => normal(key, n, variance.sqrt()),
        Distribution::TruncatedNormal => truncated_normal(key, n, variance.sqrt(), -2.0, 2.0),
        Distribution::Uniform => {
            let limit = (3.0 * variance).sqrt();
            uniform_f64(key, n, -limit, limit)
        }
    }
}

/// Source `_compute_fans` with arbitrary input/output/batch axis sequences.
///
/// The older [`compute_fans`] helper remains as the compact two-axis API used
/// by existing Rust callers; this checked form preserves the source axis
/// contract, including default-axis rank errors and zero-sized tensors.
pub fn compute_fans_with_axes(
    shape: &[usize],
    in_axes: &[isize],
    out_axes: &[isize],
    batch_axes: &[isize],
) -> Result<(f64, f64), SourceError> {
    if in_axes.len() == 1 && in_axes[0] == -2 && shape.len() <= 1 {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "Can't compute input and output sizes of a {}-dimensional weights tensor with default in_axis. Must be at least 2D or specify in_axis explicitly.",
                shape.len()
            ),
        ));
    }
    let normalize = |axes: &[isize], name: &str| -> Result<Vec<usize>, SourceError> {
        axes.iter()
            .map(|&axis| {
                let normalized = if axis < 0 {
                    shape.len() as isize + axis
                } else {
                    axis
                };
                if normalized < 0 || normalized >= shape.len() as isize {
                    return Err(SourceError::new(
                        SourceErrorClass::IndexError,
                        format!("{name} axis {axis} is out of bounds for shape {:?}", shape),
                    ));
                }
                Ok(normalized as usize)
            })
            .collect()
    };
    let in_axes = normalize(in_axes, "in_axis")?;
    let out_axes = normalize(out_axes, "out_axis")?;
    let batch_axes = normalize(batch_axes, "batch_axis")?;
    let product = |axes: &[usize]| -> f64 {
        axes.iter().map(|&axis| shape[axis] as f64).product()
    };
    let in_size = product(&in_axes);
    let out_size = product(&out_axes);
    let batch_size = product(&batch_axes);
    let denominator = in_size * out_size * batch_size;
    let receptive_field_size = if denominator == 0.0 {
        0.0
    } else {
        shape.iter().map(|&dimension| dimension as f64).product::<f64>() / denominator
    };
    Ok((in_size * receptive_field_size, out_size * receptive_field_size))
}

/// Source variance-scaling denominator, including `fan_geo_avg`.
pub fn variance_scaling_denominator(
    fan_in: f64,
    fan_out: f64,
    mode: FanMode,
) -> f64 {
    match mode {
        FanMode::FanIn => fan_in,
        FanMode::FanOut => fan_out,
        FanMode::FanAvg => (fan_in + fan_out) / 2.0,
        FanMode::FanGeoAvg => (fan_in * fan_out).sqrt(),
    }
}

/// Source variance calculation before distribution-specific sampling.
pub fn variance_scaling_variance(scale: f64, fan_in: f64, fan_out: f64, mode: FanMode) -> f64 {
    let denominator = variance_scaling_denominator(fan_in, fan_out, mode);
    if denominator == 0.0 {
        0.0
    } else {
        scale / denominator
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

/// Upstream `_compute_fans`: compute `(fan_in, fan_out)` for a weight tensor shape.
pub fn compute_fans(shape: &[usize], in_axis: isize, out_axis: isize) -> (usize, usize) {
    let rank = shape.len();
    if rank == 0 {
        return (1, 1);
    }
    let norm = |ax: isize| {
        if ax < 0 {
            (rank as isize + ax).max(0) as usize
        } else {
            (ax as usize).min(rank - 1)
        }
    };
    let in_a = norm(in_axis);
    let out_a = norm(out_axis);
    let fan_in = shape[in_a];
    let fan_out = shape[out_a];
    let receptive: usize = shape
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != in_a && *i != out_a)
        .map(|(_, &d)| d)
        .product();
    (fan_in * receptive, fan_out * receptive)
}

/// `jax.nn.initializers.truncated_normal`: normal samples strictly inside `(lower * stddev, upper * stddev)`.
pub fn truncated_normal(
    key: PrngKey,
    n: usize,
    stddev: f64,
    lower: f64,
    upper: f64,
) -> Vec<f64> {
    use crate::_src::core::CoreIrValue;
    use crate::_src::dtypes::DType;
    use crate::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
    use std::sync::Arc;
    let key_val = Arc::new(NdArrayValue::from_vec_u32(key.0.to_vec())) as CoreIrValue;
    if let Ok(samples) = crate::random::core::truncated_normal(
        &key_val,
        lower,
        upper,
        &[n],
        DType::Float64,
        "low",
    ) && let Some(h) = samples.downcast_ref::<NdArrayValue>()
        && let NdArrayStorage::F64(vs) = h.storage()
    {
        return vs.iter().map(|&v| v * stddev).collect();
    }
    let lo = (lower * stddev).next_up();
    let hi = (upper * stddev).next_down();
    normal(key, n, stddev)
        .into_iter()
        .map(|v| v.clamp(lo, hi))
        .collect()
}

/// `jax.nn.initializers.orthogonal`: random orthogonal `(m, n)` matrix scaled by `scale` using `scipy::linalg::qr`.
pub fn orthogonal(key: PrngKey, m: usize, n: usize, scale: f64) -> Vec<f64> {
    use crate::_src::core::CoreIrValue;
    use crate::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
    if m == 0 || n == 0 {
        return Vec::new();
    }
    let raw: Vec<f32> = normal(key, m * n, 1.0)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let arr = std::sync::Arc::new(
        NdArrayValue::from_storage(vec![m, n], NdArrayStorage::F32(raw)).expect("m x n matrix"),
    ) as CoreIrValue;
    let (q_opt, _r) = crate::scipy::linalg::qr(&arr, "economic", false).expect("qr");
    let q = q_opt.expect("economic qr returns Q");
    let q_host = (&*q as &dyn std::any::Any)
        .downcast_ref::<NdArrayValue>()
        .expect("host array");
    crate::_src::ndarray_host::storage_to_nums(q_host.storage())
        .into_iter()
        .map(|v| crate::_src::ndarray_host::num_to_f64(v) * scale)
        .collect()
}

/// `jax.nn.initializers.delta_orthogonal`: orthogonal matrix scaled by `gain` placed in the center of a kernel.
pub fn delta_orthogonal(key: PrngKey, n: usize, gain: f64) -> Vec<f64> {
    orthogonal(key, n, n, gain)
}
