//! Python-free Rust port of `examples/advi.py` (1-D Gaussian ELBO step).

use jax::_src::nn::initializers::normal;
use jax::_src::random::prng::PrngKey;
use jax::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use jax::example_libraries::optimizers::AdamState;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Draw one diagonal-Gaussian sample, matching `diag_gaussian_sample`.
pub fn diag_gaussian_sample(
    rng: PrngKey,
    mean: &[f64],
    log_std: &[f64],
) -> Result<Vec<f64>, CoreIrError> {
    if mean.len() != log_std.len() {
        return Err(value_error("mean and log_std must have the same shape"));
    }
    let noise = normal(rng, mean.len(), 1.0);
    Ok(mean
        .iter()
        .zip(log_std)
        .zip(noise)
        .map(|((&m, &s), e)| m + s.exp() * e)
        .collect())
}

/// Sum the diagonal-Gaussian log density over one vector.
pub fn diag_gaussian_logpdf(
    x: &[f64],
    mean: &[f64],
    log_std: &[f64],
) -> Result<f64, CoreIrError> {
    if x.len() != mean.len() || x.len() != log_std.len() {
        return Err(value_error("x, mean, and log_std must have the same shape"));
    }
    let log_two_pi = std::f64::consts::TAU.ln();
    Ok(x.iter()
        .zip(mean)
        .zip(log_std)
        .map(|((&value, &m), &s)| {
            let z = (value - m) / s.exp();
            -0.5 * (log_two_pi + 2.0 * s + z * z)
        })
        .sum())
}

pub fn elbo<F>(
    logprob: F,
    rng: PrngKey,
    mean: &[f64],
    log_std: &[f64],
) -> Result<f64, CoreIrError>
where
    F: Fn(&[f64]) -> f64,
{
    let sample = diag_gaussian_sample(rng, mean, log_std)?;
    Ok(logprob(&sample) - diag_gaussian_logpdf(&sample, mean, log_std)?)
}

pub fn batch_elbo<F>(
    logprob: F,
    rng: PrngKey,
    mean: &[f64],
    log_std: &[f64],
    num_samples: usize,
) -> Result<f64, CoreIrError>
where
    F: Fn(&[f64]) -> f64,
{
    if num_samples == 0 {
        return Ok(f64::NAN);
    }
    let total = rng
        .split(num_samples)
        .into_iter()
        .map(|key| elbo(&logprob, key, mean, log_std))
        .try_fold(0.0, |sum, value| value.map(|value| sum + value))?;
    Ok(total / num_samples as f64)
}

fn linspace(start: f64, stop: f64, count: usize) -> Vec<f64> {
    match count {
        0 => Vec::new(),
        1 => vec![start],
        _ => (0..count)
            .map(|i| start + (stop - start) * i as f64 / (count - 1) as f64)
            .collect(),
    }
}

/// Evaluate a two-dimensional function on the flattened `meshgrid` result.
pub fn mesh_eval<F>(
    func: F,
    x_limits: (f64, f64),
    y_limits: (f64, f64),
    params: &[f64],
    num_ticks: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>)
where
    F: Fn(&[f64], &[f64]) -> f64,
{
    let x = linspace(x_limits.0, x_limits.1, num_ticks);
    let y = linspace(y_limits.0, y_limits.1, num_ticks);
    let mut xs = Vec::with_capacity(x.len() * y.len());
    let mut ys = Vec::with_capacity(xs.capacity());
    let mut zs = Vec::with_capacity(xs.capacity());
    for &yv in &y {
        for &xv in &x {
            let point = [xv, yv];
            xs.push(xv);
            ys.push(yv);
            zs.push(func(&point, params));
        }
    }
    (xs, ys, zs)
}

pub fn funnel_log_density(params: &[f64]) -> Result<f64, CoreIrError> {
    if params.len() < 2 {
        return Err(value_error("funnel_log_density expects at least two parameters"));
    }
    let first_scale = params[1].exp();
    let logpdf = |x: f64, mean: f64, scale: f64| {
        let z = (x - mean) / scale;
        -0.5 * (std::f64::consts::TAU.ln() + 2.0 * scale.ln() + z * z)
    };
    Ok(logpdf(params[0], 0.0, first_scale) + logpdf(params[1], 0.0, 1.35))
}

fn main() {
    let key = PrngKey::from_seed(7);
    let eps = normal(key, 64, 1.0);
    let mu = 0.0_f64;
    let log_sigma = 0.0_f64;
    let sigma = log_sigma.exp();
    // Standard normal target log p(z) = -0.5 z^2
    let grad_mu: f64 = eps.iter().map(|&e| mu + sigma * e).sum::<f64>() / eps.len() as f64;
    let mut opt = AdamState::init(vec![mu, log_sigma]);
    opt.update(&[grad_mu, 0.0], 0.05, 0.9, 0.999, 1e-8);
    println!("advi: params={:?}", opt.params);
}
