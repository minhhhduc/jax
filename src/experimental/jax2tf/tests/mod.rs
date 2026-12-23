//! Frontend contracts for `jax2tf.tests` model fixtures.

pub mod flax_models;

pub const TEST_MODULES: &[&str] = &["flax_models"];

pub fn has_test_module(name: &str) -> bool {
    TEST_MODULES.contains(&name)
}
