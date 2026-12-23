//! Contract descriptors for the main jax2tf test suite.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::export::DisabledSafetyCheck;

use super::flax_models::unsupported;
use super::super::{ConvertOptions, JAX2TF_PUBLIC_EXPORTS};

const EXPECTED_CALLABLE_ERROR: &str = "Expected a callable value";
const EXPECTED_TENSOR_ERROR: &str = "Argument is not a valid JAX type";
const NESTED_CONVERT_ERROR: &str = "convert must be used outside all JAX transformations";
const HOST_CALLBACK_ERROR: &str = "serialization of host_callbacks is not yet implemented";

pub const TEST_CLASSES: &[&str] = &["Jax2TfTest", "Jax2tfWithCustomPRNGTest", "Jax2TfVersioningTest"];
pub const MIN_TENSORFLOW_VERSION: &str = "2.19.1";
pub const TF_VERSION_ERROR: &str = "Need version of TensorFlow at least 2.19.1";

pub const TEST_NAMES: &[&str] = &[
    "test_empty", "test_sin", "test_basics", "test_input_output_naming", "test_pytrees",
    "test_variable_input", "test_jit", "test_nested_jit", "test_nested_jit_pytree",
    "test_nested_jit_is_compiled", "test_converts_jax_arrays", "test_bfloat16_passed_by_tf",
    "test_bfloat16_returned_by_jax", "test_bfloat16_tf_grad", "test_converts_64bit",
    "test_64bit_behavior_enable_x64_readme", "test_64bit_behavior_not_enable_x64_readme",
    "test_function", "test_gradients_disabled", "test_gradients", "test_higher_order_gradients",
    "test_gradients_pytree", "test_custom_pytree_readme", "test_gradients_with_ordered_dict_input",
    "test_gradients_with_custom_jvp", "test_gradients_with_custom_vjp", "test_gradient_with_float0_intermediate",
    "test_gradient_with_float0_result", "test_gradients_unused_argument_readme", "test_gradients_int_argument",
    "test_readme_gradient_int", "test_convert_argument_non_callable_error", "test_convert_argument_non_tensor_error",
    "test_argument_eager_tensor", "test_checkpoint_wrapper_types", "test_issue_10586", "test_custom_jvp",
    "test_custom_vjp", "test_remat", "test_remat_free_var", "test_checkpoint_name",
    "test_convert_of_nested_independent_jit", "test_convert_of_nested_dependent_jit", "test_jit_unused",
    "test_jit_unused_grad", "test_nested_convert_error", "test_nested_convert_error_non_tracer",
    "test_convert_under_transform_error", "test_convert_under_transform_error_non_tracer", "test_name_scope",
    "test_bfloat16_constant", "test_weak_types", "test_kwargs", "test_grad_kwargs", "test_device_array_arg",
    "test_randint", "test_name_scope_polymorphic", "test_name_scope_cond", "test_name_scope_while_loop",
    "test_cross_platform", "test_cross_platform_error", "test_native_parameters_for_non_native",
    "test_native_serialization_grad", "test_effects_error", "test_tuple_args", "test_nested_convert",
    "test_multi_platform", "test_dot_algorithm", "test_jvp_through_loop", "test_key_argument",
    "test_key_from_seed", "test_key_closure", "test_simple",
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MainTestConfig {
    pub tensorflow_version: String,
    pub devices: Vec<String>,
    pub use_max_serialization_version: bool,
}

impl Default for MainTestConfig {
    fn default() -> Self {
        Self { tensorflow_version: MIN_TENSORFLOW_VERSION.to_owned(), devices: Vec::new(), use_max_serialization_version: true }
    }
}

pub fn validate_tensorflow_version(version: &str) -> Result<(), CoreIrError> {
    let parse = |part: &str| part.parse::<u32>().unwrap_or(0);
    let actual: Vec<_> = version.split('.').take(3).map(parse).collect();
    let required: Vec<_> = MIN_TENSORFLOW_VERSION.split('.').map(parse).collect();
    if actual < required { return Err(value_error(TF_VERSION_ERROR)); }
    Ok(())
}

fn source_error(class: SourceErrorClass, message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(class, message))
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    source_error(SourceErrorClass::ValueError, message)
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    source_error(SourceErrorClass::TypeError, message)
}

pub fn validate_convert_boundary(callable: bool, tensor_arguments: bool) -> Result<(), CoreIrError> {
    if !callable { return Err(type_error(EXPECTED_CALLABLE_ERROR)); }
    if !tensor_arguments { return Err(type_error(EXPECTED_TENSOR_ERROR)); }
    Ok(())
}

pub fn nested_convert_error() -> CoreIrError { value_error(NESTED_CONVERT_ERROR) }

pub fn host_callback_error() -> CoreIrError {
    source_error(SourceErrorClass::NotImplementedError, HOST_CALLBACK_ERROR)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Transform { None, Jit, Jvp, Grad, Vmap, JvpVmap, GradVmap }

impl Transform {
    pub fn parse(value: Option<&str>) -> Result<Self, CoreIrError> {
        match value {
            None => Ok(Self::None), Some("jit") => Ok(Self::Jit), Some("jvp") => Ok(Self::Jvp),
            Some("grad") => Ok(Self::Grad), Some("vmap") => Ok(Self::Vmap),
            Some("jvp_vmap") => Ok(Self::JvpVmap), Some("grad_vmap") => Ok(Self::GradVmap),
            Some(value) => Err(value_error(format!("unknown transform: {value}"))),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperationNamingContract {
    pub input_prefix: String,
    pub output_prefix: String,
    pub input_count: usize,
    pub output_count: usize,
}

impl Default for OperationNamingContract {
    fn default() -> Self { Self { input_prefix: "jax2tf_arg_".into(), output_prefix: "jax2tf_out".into(), input_count: 4, output_count: 3 } }
}

impl OperationNamingContract {
    pub fn input_name(&self, index: usize) -> Option<String> { (index < self.input_count).then(|| format!("{}{index}", self.input_prefix)) }
    pub fn output_name(&self, index: usize) -> Option<String> {
        (index < self.output_count).then(|| if index == 0 { self.output_prefix.clone() } else { format!("{}_{}", self.output_prefix, index) })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeSerializationContract {
    pub options: ConvertOptions,
    pub expected_xla_call_modules_for_gradient: usize,
}

impl NativeSerializationContract {
    pub fn new(platforms: impl IntoIterator<Item = impl Into<String>>) -> Result<Self, CoreIrError> {
        let options = ConvertOptions::default().with_platforms(platforms);
        options.validate()?;
        Ok(Self { options, expected_xla_call_modules_for_gradient: 2 })
    }

    pub fn without_platform_check() -> Result<Self, CoreIrError> {
        Self::new(Vec::<String>::new())
    }

    pub fn with_disabled_platform_check(mut self) -> Self {
        self.options.native_serialization_disabled_checks = vec![DisabledSafetyCheck::platform()];
        self
    }
}

pub fn custom_prng_contract() -> (&'static str, &'static str, &'static str) {
    ("Jax2tfWithCustomPRNGTest", "jax_enable_custom_prng", "Raw arrays as random keys")
}

pub fn versioning_contract() -> (&'static str, bool) { ("Jax2TfVersioningTest", false) }

pub fn run_runtime() -> Result<(), CoreIrError> {
    let _ = JAX2TF_PUBLIC_EXPORTS;
    Err(unsupported("jax2tf.tests.jax2tf_test TensorFlow runtime"))
}
