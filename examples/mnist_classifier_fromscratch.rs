//! Python-free Rust port of `examples/mnist_classifier_fromscratch.py`.

use jax::_src::nn::initializers::normal;
use jax::_src::random::prng::PrngKey;
use jax::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use jax::example_libraries::optimizers::{sgd_update, SgdState};
use jax::example_libraries::stax::{dense_apply, relu, DenseParams};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Rust form of the source's explicit MLP parameter initializer.
pub fn init_random_params(
    scale: f64,
    layer_sizes: &[usize],
    key: PrngKey,
) -> Result<Vec<DenseParams>, CoreIrError> {
    if layer_sizes.len() < 2 || layer_sizes.iter().any(|&size| size == 0) {
        return Err(value_error("layer_sizes must contain at least two positive dimensions"));
    }
    key.split(layer_sizes.len() - 1)
        .into_iter()
        .zip(layer_sizes.windows(2))
        .map(|(key, dims)| {
            DenseParams::new(
                normal(key, dims[0] * dims[1], scale),
                normal(key.fold_in(1), dims[1], scale),
                dims[0],
                dims[1],
            )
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
            activations = activations.into_iter().map(f64::tanh).collect();
        }
    }
    let classes = params.last().unwrap().out_dim;
    let mut result = Vec::with_capacity(activations.len());
    for row in activations.chunks_exact(classes) {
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
    let key = PrngKey::from_seed(1);
    let w = normal(key, 8, 0.1);
    let p = DenseParams::new(w.clone(), vec![0.0; 2], 4, 2).expect("valid params");
    let h = relu(&dense_apply(&p, &[1.0, -1.0, 0.5, 0.2], 1).expect("forward"));
    let mut opt = SgdState { params: w };
    sgd_update(&mut opt, &vec![0.01; 8], 0.1);
    println!("mnist_fromscratch: hidden={h:?}");
}
