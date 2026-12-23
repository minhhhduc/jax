//! Python-free Rust port of `examples/spmd_mnist_classifier_fromscratch.py`.

#[path = "mnist_classifier_fromscratch.rs"]
mod classifier;

use jax::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use jax::example_libraries::stax::DenseParams;
use jax::experimental::topologies::TopologyDescription;

pub use classifier::{accuracy, init_random_params, loss, predict};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpmdContract {
    pub topology: TopologyDescription,
    pub mesh_axis: &'static str,
    pub batch_size: usize,
}

pub fn adjusted_batch_size(batch_size: usize, num_devices: usize) -> Result<usize, CoreIrError> {
    if batch_size == 0 || num_devices == 0 {
        return Err(value_error("batch_size and num_devices must be positive"));
    }
    let adjusted = if batch_size % num_devices == 0 {
        batch_size
    } else {
        (batch_size / num_devices) * num_devices
    };
    if adjusted == 0 {
        return Err(value_error("batch_size must be at least the device count"));
    }
    Ok(adjusted)
}

pub fn configure_spmd(
    platform: &str,
    num_devices: usize,
    batch_size: usize,
) -> Result<SpmdContract, CoreIrError> {
    let batch_size = adjusted_batch_size(batch_size, num_devices)?;
    let topology = TopologyDescription::new(platform, num_devices);
    topology.validate_mesh_contract(&[num_devices], &["batch".to_owned()], false)?;
    Ok(SpmdContract {
        topology,
        mesh_axis: "batch",
        batch_size,
    })
}

pub fn batch_ranges(num_train: usize, batch_size: usize) -> Result<Vec<(usize, usize)>, CoreIrError> {
    if batch_size == 0 {
        return Err(value_error("batch_size must be positive"));
    }
    Ok((0..num_train)
        .step_by(batch_size)
        .map(|start| (start, (start + batch_size).min(num_train)))
        .collect())
}

/// Apply a precomputed gradient tree to replicated parameters.
pub fn train_step(
    params: &mut [DenseParams],
    grads: &[DenseParams],
    step_size: f64,
) -> Result<(), CoreIrError> {
    if params.len() != grads.len() {
        return Err(value_error("parameter and gradient trees have different lengths"));
    }
    for (params, grads) in params.iter_mut().zip(grads) {
        if params.weights.len() != grads.weights.len() || params.bias.len() != grads.bias.len() {
            return Err(value_error("parameter and gradient shapes do not match"));
        }
        for (parameter, gradient) in params.weights.iter_mut().zip(&grads.weights) {
            *parameter -= step_size * gradient;
        }
        for (parameter, gradient) in params.bias.iter_mut().zip(&grads.bias) {
            *parameter -= step_size * gradient;
        }
    }
    Ok(())
}

fn main() {
    let spmd = configure_spmd("cpu", 4, 128).expect("valid SPMD contract");
    println!(
        "spmd_mnist: platform={}, devices={}, supports_4_way={}",
        spmd.topology.platform,
        spmd.topology.device_count,
        spmd.topology.supports_sharding(4)
    );
}
