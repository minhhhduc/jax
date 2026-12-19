//! Port of `jax/tools/evaluate_sampler_bias.py` (empirical sampler bias metrics).

/// Computes mean, variance, and max absolute deviation from a uniform `[0, 1)` sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiasStats {
    pub mean: f64,
    pub variance: f64,
    pub mean_error: f64,
    pub var_error: f64,
}

pub fn uniform_bias_stats(samples: &[f64]) -> BiasStats {
    if samples.is_empty() {
        return BiasStats {
            mean: 0.0,
            variance: 0.0,
            mean_error: 0.5,
            var_error: 1.0 / 12.0,
        };
    }
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let variance = samples.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / n;
    BiasStats {
        mean,
        variance,
        mean_error: (mean - 0.5).abs(),
        var_error: (variance - 1.0 / 12.0).abs(),
    }
}
