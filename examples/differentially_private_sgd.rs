//! Python-free Rust port of `examples/differentially_private_sgd.py`.

use jax::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use jax::_src::nn::initializers::normal;
use jax::_src::random::prng::PrngKey;
use jax::example_libraries::optimizers::{clip_grads, sgd_update, SgdState};

pub const DEFAULT_LEARNING_RATE: f64 = 0.15;
pub const DEFAULT_NOISE_MULTIPLIER: f64 = 1.1;
pub const DEFAULT_L2_NORM_CLIP: f64 = 1.0;
pub const DEFAULT_BATCH_SIZE: usize = 256;
pub const DEFAULT_EPOCHS: usize = 60;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

#[derive(Clone, Debug, PartialEq)]
pub struct DpSgdConfig {
    pub dpsgd: bool,
    pub learning_rate: f64,
    pub noise_multiplier: f64,
    pub l2_norm_clip: f64,
    pub batch_size: usize,
    pub epochs: usize,
    pub seed: u64,
    pub microbatches: Option<usize>,
}

impl Default for DpSgdConfig {
    fn default() -> Self {
        Self {
            dpsgd: true,
            learning_rate: DEFAULT_LEARNING_RATE,
            noise_multiplier: DEFAULT_NOISE_MULTIPLIER,
            l2_norm_clip: DEFAULT_L2_NORM_CLIP,
            batch_size: DEFAULT_BATCH_SIZE,
            epochs: DEFAULT_EPOCHS,
            seed: 0,
            microbatches: None,
        }
    }
}

impl DpSgdConfig {
    pub fn validate(&self) -> Result<(), CoreIrError> {
        if self.learning_rate <= 0.0
            || self.noise_multiplier < 0.0
            || self.l2_norm_clip <= 0.0
            || self.batch_size == 0
            || self.epochs == 0
        {
            return Err(value_error("DPSGD numeric options must be positive"));
        }
        if let Some(microbatches) = self.microbatches {
            if microbatches == 0 || self.batch_size % microbatches != 0 {
                return Err(value_error(
                    "Microbatches < batch size not currently supported",
                ));
            }
        }
        Ok(())
    }
}

pub fn clipped_grad(grads: &[f64], l2_norm_clip: f64) -> Result<Vec<f64>, CoreIrError> {
    if l2_norm_clip <= 0.0 {
        return Err(value_error("l2_norm_clip must be positive"));
    }
    Ok(clip_grads(grads, l2_norm_clip))
}

pub fn private_grad(
    per_example_grads: &[Vec<f64>],
    rng: PrngKey,
    l2_norm_clip: f64,
    noise_multiplier: f64,
    batch_size: usize,
) -> Result<Vec<f64>, CoreIrError> {
    if per_example_grads.is_empty() || batch_size == 0 || noise_multiplier < 0.0 {
        return Err(value_error("private_grad received invalid batch parameters"));
    }
    let width = per_example_grads[0].len();
    if per_example_grads.iter().any(|grad| grad.len() != width) {
        return Err(value_error("per-example gradients must have equal shapes"));
    }
    let mut aggregate = vec![0.0; width];
    for grad in per_example_grads {
        for (sum, value) in aggregate.iter_mut().zip(clipped_grad(grad, l2_norm_clip)?) {
            *sum += value;
        }
    }
    let noise = normal(rng, width, l2_norm_clip * noise_multiplier);
    Ok(aggregate
        .into_iter()
        .zip(noise)
        .map(|(sum, noise)| (sum + noise) / batch_size as f64)
        .collect())
}

pub fn shape_as_image(
    images: &[f64],
    labels: &[f64],
    dummy_dim: bool,
) -> Result<(Vec<f64>, Vec<f64>, Vec<usize>), CoreIrError> {
    const IMAGE_SIZE: usize = 28 * 28;
    if images.len() % IMAGE_SIZE != 0 {
        return Err(value_error("images cannot be reshaped to MNIST image batches"));
    }
    let batch = images.len() / IMAGE_SIZE;
    let shape = if dummy_dim {
        vec![batch, 1, 28, 28, 1]
    } else {
        vec![batch, 28, 28, 1]
    };
    Ok((images.to_vec(), labels.to_vec(), shape))
}

/// Contract-level Gaussian DP estimate; exact RDP accounting remains an external provider.
pub fn compute_epsilon(
    steps: usize,
    num_examples: usize,
    target_delta: f64,
    batch_size: usize,
    noise_multiplier: f64,
) -> Result<f64, CoreIrError> {
    if steps == 0 || num_examples == 0 || batch_size == 0 || !(0.0 < target_delta && target_delta < 1.0)
        || noise_multiplier <= 0.0
    {
        return Err(value_error("invalid privacy accountant parameters"));
    }
    let q = batch_size as f64 / num_examples as f64;
    Ok(q * (2.0 * steps as f64 * (1.0 / target_delta).ln()).sqrt() / noise_multiplier
        + steps as f64 * q * q / (2.0 * noise_multiplier * noise_multiplier))
}

fn main() {
    let key = PrngKey::from_seed(42);
    let max_norm = 1.0;
    let noise_multiplier = 0.5;
    let raw_grad = vec![3.0, 4.0, 0.0, -2.0];
    let mut clipped = clip_grads(&raw_grad, max_norm);
    let noise = normal(key, clipped.len(), max_norm * noise_multiplier);
    for (g, n) in clipped.iter_mut().zip(noise.iter()) {
        *g += n;
    }

    let mut state = SgdState {
        params: vec![0.0; raw_grad.len()],
    };
    sgd_update(&mut state, &clipped, 0.1);
    println!("dp_sgd: updated_params={:?}", state.params);
}
