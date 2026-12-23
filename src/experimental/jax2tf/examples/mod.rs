//! Frontend contracts for the `jax2tf.examples` directory.
//!
//! Dataset, TensorFlow, Keras, and model-server execution stay provider-owned.

pub mod keras_reuse_main;
pub mod mnist_lib;
pub mod saved_model_lib;
pub mod saved_model_main;
pub mod serving;

pub const EXAMPLE_MODULES: &[&str] = &[
    "keras_reuse_main",
    "mnist_lib",
    "saved_model_lib",
    "saved_model_main",
    "serving.model_server_request",
];

pub fn has_example_module(name: &str) -> bool {
    EXAMPLE_MODULES.contains(&name)
}
