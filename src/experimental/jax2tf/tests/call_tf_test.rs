//! Contract helpers for the upstream `call_tf_test.py` subsystem.
//!
//! TensorFlow execution, StableHLO walking, and round-trip runtime checks stay
//! at the native/provider boundary.

use std::collections::BTreeMap;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::experimental::jax2tf::{
    call_tf, check_tf_result, CallTfDescriptor, CallTfLoweringDescriptor, CallTfOptions,
    TfResultContract, TfShapeDtypeStruct,
};

pub const MODULE_NAME: &str = "call_tf_test";
pub const TEST_CLASSES: &[&str] = &["CallTfTest", "RoundTripToJaxTest", "RoundTripToTfTest"];
pub const NON_COMPILABLE_ERROR: &str = "Error compiling TensorFlow function";
pub const DYNAMIC_SHAPE_ERROR: &str = "call_tf cannot call functions whose output has dynamic shape";
pub const GRAPH_EXPORT_ERROR: &str = "call_tf_graph=True only support exporting by jax2tf.convert currently";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExecutionMode {
    Eager,
    JaxJit,
    TfJit,
}

pub fn maybe_jit(with_jit: bool) -> ExecutionMode {
    if with_jit { ExecutionMode::JaxJit } else { ExecutionMode::Eager }
}

pub fn maybe_tf_jit(with_jit: bool) -> ExecutionMode {
    if with_jit { ExecutionMode::TfJit } else { ExecutionMode::Eager }
}

pub fn named_test(parameters: &[(&str, &str)]) -> String {
    let sorted = parameters.iter().copied().collect::<BTreeMap<_, _>>();
    sorted.iter().map(|(key, value)| format!("{key}={value}")).collect::<Vec<_>>().join("_")
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CallTfTestContract {
    pub tensorflow_required: bool,
    pub thread_unsafe: bool,
    pub logical_device_types_supported: bool,
}

impl Default for CallTfTestContract {
    fn default() -> Self {
        Self { tensorflow_required: true, thread_unsafe: true, logical_device_types_supported: true }
    }
}

pub fn call_tf_case(options: CallTfOptions) -> Result<CallTfDescriptor, CoreIrError> {
    call_tf(options)
}

pub fn lower_call_tf_case(
    platform: &str,
    options: &CallTfOptions,
    dynamic_output_shape: bool,
) -> Result<CallTfLoweringDescriptor, CoreIrError> {
    CallTfLoweringDescriptor::new(platform, options, dynamic_output_shape)
}

pub fn validate_graph_export(call_tf_graph: bool, converted: bool) -> Result<(), CoreIrError> {
    if call_tf_graph && !converted {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            GRAPH_EXPORT_ERROR,
        )));
    }
    Ok(())
}

pub fn validate_output_shape_dtype(
    index: usize,
    actual: &TfResultContract,
    declared: Option<&TfShapeDtypeStruct>,
) -> Result<(), CoreIrError> {
    check_tf_result(index, actual, declared)
}

pub fn stablehlo_walk_requires_native_runtime() -> Result<(), CoreIrError> {
    Err(CoreIrError::UnsupportedProvider { operation: "jax2tf.call_tf StableHLO operation walk" })
}
