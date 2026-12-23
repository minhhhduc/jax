//! Python-free Rust port of `examples/mnist_vae.py` (reparameterization + KL).

use jax::_src::nn::initializers::normal;
use jax::_src::random::prng::PrngKey;
use jax::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// KL divergence from a diagonal Gaussian to the standard Gaussian.
pub fn gaussian_kl(mu: &[f64], sigmasq: &[f64]) -> Result<f64, CoreIrError> {
    if mu.len() != sigmasq.len() || sigmasq.iter().any(|&value| value <= 0.0) {
        return Err(value_error("mu and sigmasq must have equal length and positive variance"));
    }
    Ok(-0.5 * mu
        .iter()
        .zip(sigmasq)
        .map(|(&m, &variance)| 1.0 + variance.ln() - m * m - variance)
        .sum::<f64>()
    )
}

pub fn gaussian_sample(
    rng: PrngKey,
    mu: &[f64],
    sigmasq: &[f64],
) -> Result<Vec<f64>, CoreIrError> {
    if mu.len() != sigmasq.len() || sigmasq.iter().any(|&value| value < 0.0) {
        return Err(value_error("mu and sigmasq must have equal length and non-negative variance"));
    }
    let noise = normal(rng, mu.len(), 1.0);
    Ok(mu
        .iter()
        .zip(sigmasq)
        .zip(noise)
        .map(|((&mean, &variance), epsilon)| mean + variance.sqrt() * epsilon)
        .collect())
}

fn logaddexp(left: f64, right: f64) -> f64 {
    let max = left.max(right);
    max + ((left - max).exp() + (right - max).exp()).ln()
}

pub fn bernoulli_logpdf(logits: &[f64], values: &[bool]) -> Result<f64, CoreIrError> {
    if logits.len() != values.len() {
        return Err(value_error("logits and values must have the same shape"));
    }
    Ok(-logits
        .iter()
        .zip(values)
        .map(|(&logit, &value)| logaddexp(0.0, if value { -logit } else { logit }))
        .sum::<f64>())
}

pub fn elbo<E, D>(
    rng: PrngKey,
    encode: E,
    decode: D,
    images: &[bool],
) -> Result<f64, CoreIrError>
where
    E: Fn(&[bool]) -> Result<(Vec<f64>, Vec<f64>), CoreIrError>,
    D: Fn(&[f64]) -> Result<Vec<f64>, CoreIrError>,
{
    let (mu, sigmasq) = encode(images)?;
    let logits = decode(&gaussian_sample(rng, &mu, &sigmasq)?)?;
    Ok(bernoulli_logpdf(&logits, images)? - gaussian_kl(&mu, &sigmasq)?)
}

/// Arrange flattened images in the same transposed grid as `image_grid`.
pub fn image_grid(
    nrow: usize,
    ncol: usize,
    imagevecs: &[f64],
    imshape: (usize, usize),
) -> Result<Vec<f64>, CoreIrError> {
    let (height, width) = imshape;
    let image_size = height
        .checked_mul(width)
        .ok_or_else(|| value_error("image shape is too large"))?;
    let image_count = nrow
        .checked_mul(ncol)
        .ok_or_else(|| value_error("image grid is too large"))?;
    if imagevecs.len() != image_count * image_size {
        return Err(value_error("image vectors do not match grid shape"));
    }
    let mut output = Vec::with_capacity(imagevecs.len());
    for grid_col in 0..ncol {
        for image_row in 0..height {
            for grid_row in 0..nrow {
                for image_col in 0..width {
                    let source_image = grid_row * ncol + (ncol - 1 - grid_col);
                    output.push(imagevecs[source_image * image_size + image_col * width + image_row]);
                }
            }
        }
    }
    Ok(output)
}

pub fn image_sample<D>(
    rng: PrngKey,
    decode: D,
    nrow: usize,
    ncol: usize,
) -> Result<Vec<f64>, CoreIrError>
where
    D: Fn(&[f64]) -> Result<Vec<f64>, CoreIrError>,
{
    let code = normal(rng, nrow.saturating_mul(ncol).saturating_mul(10), 1.0);
    let logits = decode(&code)?;
    let samples = logits
        .into_iter()
        .map(|logit| (logit >= 0.0) as u8 as f64)
        .collect::<Vec<_>>();
    image_grid(nrow, ncol, &samples, (28, 28))
}

fn main() {
    let key = PrngKey::from_seed(3);
    let mu = vec![0.1_f64, -0.2, 0.0];
    let sigmasq = vec![1.0_f64, 0.9, 1.2];
    let z = gaussian_sample(key, &mu, &sigmasq).expect("valid Gaussian parameters");
    println!(
        "mnist_vae: kl={:.6}, z={z:?}",
        gaussian_kl(&mu, &sigmasq).expect("valid Gaussian parameters")
    );
}
