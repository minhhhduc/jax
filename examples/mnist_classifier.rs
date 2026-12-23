//! Python-free Rust port of `examples/mnist_classifier.py` using `stax` and `optimizers`.

use jax::_src::nn::initializers::glorot_uniform;
use jax::_src::random::prng::PrngKey;
use jax::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use jax::example_libraries::optimizers::AdamState;
use jax::example_libraries::stax::{dense_apply, softmax_cross_entropy, DenseParams};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Initialize the Dense/Relu/Dense/.../LogSoftmax classifier used by the source.
pub fn init_random_params(
    key: PrngKey,
    layer_sizes: &[usize],
) -> Result<Vec<DenseParams>, CoreIrError> {
    if layer_sizes.len() < 2 || layer_sizes.iter().any(|&size| size == 0) {
        return Err(value_error("layer_sizes must contain at least two positive dimensions"));
    }
    key.split(layer_sizes.len() - 1)
        .into_iter()
        .zip(layer_sizes.windows(2))
        .map(|(key, dims)| {
            let weights = glorot_uniform(key, dims[0], dims[1]);
            DenseParams::new(weights, vec![0.0; dims[1]], dims[0], dims[1])
        })
        .collect()
}

pub fn predict(
    params: &[DenseParams],
    inputs: &[f64],
    batch: usize,
) -> Result<Vec<f64>, CoreIrError> {
    if params.is_empty() || batch == 0 {
        return Err(value_error("classifier requires at least one layer and one example"));
    }
    let mut activations = inputs.to_vec();
    for (index, layer) in params.iter().enumerate() {
        activations = dense_apply(layer, &activations, batch)?;
        if index + 1 != params.len() {
            activations = activations.into_iter().map(|value| value.max(0.0)).collect();
        }
    }
    let out_dim = params.last().unwrap().out_dim;
    let mut result = Vec::with_capacity(activations.len());
    for row in activations.chunks_exact(out_dim) {
        let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let log_sum_exp = row.iter().map(|&value| (value - max).exp()).sum::<f64>().ln() + max;
        result.extend(row.iter().map(|&value| value - log_sum_exp));
    }
    Ok(result)
}

pub fn loss(
    params: &[DenseParams],
    inputs: &[f64],
    targets: &[f64],
    batch: usize,
) -> Result<f64, CoreIrError> {
    let predictions = predict(params, inputs, batch)?;
    if predictions.len() != targets.len() {
        return Err(value_error("targets must match classifier output shape"));
    }
    Ok(-predictions
        .iter()
        .zip(targets)
        .map(|(&prediction, &target)| prediction * target)
        .sum::<f64>()
        / batch as f64)
}

pub fn accuracy(
    params: &[DenseParams],
    inputs: &[f64],
    targets: &[f64],
    batch: usize,
) -> Result<f64, CoreIrError> {
    let predictions = predict(params, inputs, batch)?;
    let classes = params.last().unwrap().out_dim;
    if targets.len() != batch * classes {
        return Err(value_error("targets must match classifier output shape"));
    }
    let correct = predictions
        .chunks_exact(classes)
        .zip(targets.chunks_exact(classes))
        .filter(|(predicted, target)| argmax(predicted) == argmax(target))
        .count();
    Ok(correct as f64 / batch as f64)
}

fn argmax(values: &[f64]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map_or(0, |(index, _)| index)
}

fn main() {
    let key = PrngKey::from_seed(0);
    let in_dim = 4;
    let out_dim = 2;
    let w = glorot_uniform(key, in_dim, out_dim);
    let b = vec![0.0; out_dim];
    let params = DenseParams::new(w.clone(), b, in_dim, out_dim).expect("valid dense params");

    let x = vec![1.0, 0.5, -0.5, 0.2];
    let target = vec![1.0, 0.0];
    let logits = dense_apply(&params, &x, 1).expect("forward pass");
    let loss = softmax_cross_entropy(&logits, &target).expect("cross-entropy loss");

    let mut opt = AdamState::init(w);
    opt.update(&vec![0.01; in_dim * out_dim], 1e-2, 0.9, 0.999, 1e-8);
    println!("mnist_classifier: initial_loss={loss:.6}, step={}", opt.step);
}
