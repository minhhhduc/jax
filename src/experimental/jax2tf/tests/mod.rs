//! Frontend contracts for `jax2tf.tests` model fixtures.

pub mod flax_models;
pub mod call_tf_test;
pub mod back_compat_tf_test;
pub mod back_compat_testdata;
pub mod converters;
pub mod cross_compilation_check;
pub mod jax2tf_limitations;
pub mod jax_primitives_coverage_test;
pub mod multiprocess;

pub const TEST_MODULES: &[&str] = &["flax_models"];

pub fn has_test_module(name: &str) -> bool {
    TEST_MODULES.contains(&name)
}
