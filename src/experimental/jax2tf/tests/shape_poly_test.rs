//! Shape-polymorphism frontend contracts; symbolic evaluation stays provider-owned.

use std::collections::BTreeMap;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

use super::{flax_models::unsupported, model_harness::TensorSpec};

pub const ASSOCIATIVE_SCAN_ERROR: (&str, &str) = (
    "NotImplementedError", "associative scan over axis of non-constant size",
);

pub const TEST_NAMES: &[&str] = &[
    "test_simple_unary", "test_simple_binary", "test_static_shape_result", "test_forgot_polymorphic_shapes_error",
    "test_with_constraints", "test_kwargs", "test_arg_avals_errors", "test_shape_constraints_errors",
    "test_pytree", "test_pytree_errors", "test_with_nested_jit", "test_non_trivial_polynomials_spec",
    "test_unused_args", "test_with_custom_vjp", "test_gradients_pytree", "test_grad_not_var_output",
    "test_cond", "test_while", "test_grad_int", "test_prng", "test_saved_model", "test_saved_model_int_function",
    "test_saved_model_constant_gradient", "test_readme_examples", "test_dynamic_shapes", "test_mean0",
    "test_shape_as_array", "test_dim_as_value_weak_type", "test_vmap_while", "test_vmap_error",
    "test_reshape_compiled", "test_eval_poly_shapes", "test_eval_poly_shapes_tuple_output",
];

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExpectedError {
    pub class: SourceErrorClass,
    pub message: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PolyHarness {
    pub group_name: String,
    pub name: String,
    pub polymorphic_shapes: Vec<Option<String>>,
    pub polymorphic_constraints: Vec<String>,
    pub input_signature: Option<Vec<TensorSpec>>,
    pub expected_output_signature: Option<Vec<TensorSpec>>,
    pub expect_error: Option<ExpectedError>,
    pub skip_jax_run: bool,
    pub check_result: bool,
    pub tolerance: Option<f64>,
    pub override_jax_config_flags: BTreeMap<String, String>,
}

impl PolyHarness {
    pub fn new(
        group_name: impl Into<String>,
        name: impl Into<String>,
        polymorphic_shapes: impl IntoIterator<Item = Option<String>>,
    ) -> Self {
        Self {
            group_name: group_name.into(), name: name.into(), polymorphic_shapes: polymorphic_shapes.into_iter().collect(),
            polymorphic_constraints: Vec::new(), input_signature: None, expected_output_signature: None,
            expect_error: None, skip_jax_run: false, check_result: true, tolerance: None,
            override_jax_config_flags: BTreeMap::new(),
        }
    }

    pub fn validate(&self, argument_count: Option<usize>) -> Result<(), CoreIrError> {
        if self.polymorphic_shapes.is_empty() {
            return Err(value_error("polymorphic_shapes must be specified"));
        }
        if self.skip_jax_run && self.input_signature.is_none() {
            return Err(value_error("input_signature must be provided when skip_jax_run is true"));
        }
        if let (Some(count), None) = (argument_count, &self.input_signature) {
            if count != self.polymorphic_shapes.len() {
                return Err(value_error(format!(
                    "polymorphic_shapes of length {} must match number of arguments {count}",
                    self.polymorphic_shapes.len(),
                )));
            }
        }
        Ok(())
    }

    pub fn convert_options(&self) -> crate::experimental::jax2tf::ConvertOptions {
        let mut options = crate::experimental::jax2tf::ConvertOptions::default();
        options.polymorphic_shapes = self.polymorphic_shapes.iter().map(|shape| shape.clone().unwrap_or_default()).collect();
        options.polymorphic_constraints = self.polymorphic_constraints.clone();
        options
    }
}

pub fn check_shape_poly(
    polymorphic_shapes: impl IntoIterator<Item = Option<String>>,
    argument_count: Option<usize>,
) -> Result<PolyHarness, CoreIrError> {
    let harness = PolyHarness::new("", "", polymorphic_shapes);
    harness.validate(argument_count)?;
    Ok(harness)
}

pub fn parse_shape_spec(spec: &str) -> Result<Vec<String>, CoreIrError> {
    let spec = spec.trim().trim_start_matches('(').trim_end_matches(')');
    if spec.is_empty() { return Ok(Vec::new()); }
    let dims: Vec<_> = spec.split(',').map(str::trim).map(str::to_owned).collect();
    if dims.iter().any(String::is_empty) {
        return Err(value_error("polymorphic shape spec should be None or a string."));
    }
    Ok(dims)
}

pub fn shape_constraint_error(message: impl Into<String>) -> CoreIrError {
    value_error(format!("Input shapes do not match the polymorphic shapes specification. {}", message.into()))
}

pub fn eval_polymorphic_shape_contract(output_shapes: &[Vec<Option<usize>>]) -> Result<Vec<TensorSpec>, CoreIrError> {
    if output_shapes.is_empty() { return Err(value_error("eval_polymorphic_shape must return at least one output")); }
    Ok(output_shapes.iter().map(|shape| TensorSpec::new(shape.clone(), "float32")).collect())
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

pub fn run_runtime() -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.shape_poly_test TensorFlow symbolic-shape runtime"))
}
