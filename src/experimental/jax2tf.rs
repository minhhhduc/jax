//! Frontend contracts for `jax.experimental.jax2tf`.
//!
//! TensorFlow execution remains a native/provider concern. This module keeps
//! the source-visible options, descriptors, validation, and effect metadata.

use std::cell::Cell;
use std::fmt;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::export::{DisabledSafetyCheck, Exported};

pub mod examples;
pub mod tests;

const SUPPORTED_PLATFORMS: [&str; 4] = ["cpu", "cuda", "rocm", "tpu"];

fn source_error(class: SourceErrorClass, message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(class, message))
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    source_error(SourceErrorClass::ValueError, message)
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    source_error(SourceErrorClass::TypeError, message)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeSerializationOption {
    Default,
    Explicit(bool),
}

pub const DEFAULT_NATIVE_SERIALIZATION: NativeSerializationOption = NativeSerializationOption::Default;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PolyDim {
    Static(i64),
    Symbol(String),
    Placeholder,
    Ellipsis,
}

impl fmt::Display for PolyDim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Static(value) => value.fmt(f),
            Self::Symbol(value) => f.write_str(value),
            Self::Placeholder => f.write_str("_"),
            Self::Ellipsis => f.write_str("..."),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolyShape {
    dims: Vec<PolyDim>,
}

impl PolyShape {
    pub fn new(dims: Vec<PolyDim>) -> Result<Self, CoreIrError> {
        if dims.iter().any(|dim| matches!(dim, PolyDim::Symbol(name) if name.trim().is_empty())) {
            return Err(value_error(
                "Invalid polymorphic shape element: ''; must be a string representing a dimension variable, or an integer, or ...",
            ));
        }
        Ok(Self { dims })
    }

    pub fn parse(spec: &str) -> Result<Self, CoreIrError> {
        let trimmed = spec.trim().trim_start_matches('(').trim_end_matches(')');
        let dims = if trimmed.trim().is_empty() {
            Vec::new()
        } else {
            trimmed
                .split(',')
                .map(str::trim)
                .map(|dim| match dim {
                    "..." => Ok(PolyDim::Ellipsis),
                    "_" => Ok(PolyDim::Placeholder),
                    value => value
                        .parse::<i64>()
                        .map(PolyDim::Static)
                        .or_else(|_| {
                            if value.is_empty() {
                                Err(value_error(
                                    "polymorphic shape spec should be None or a string. Found ''.",
                                ))
                            } else {
                                Ok(PolyDim::Symbol(value.to_owned()))
                            }
                        }),
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        Self::new(dims)
    }

    pub fn dims(&self) -> &[PolyDim] {
        &self.dims
    }
}

impl fmt::Display for PolyShape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "(")?;
        for (index, dim) in self.dims.iter().enumerate() {
            if index != 0 {
                write!(f, ", ")?;
            }
            dim.fmt(f)?;
        }
        write!(f, ")")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvertOptions {
    pub polymorphic_shapes: Vec<String>,
    pub polymorphic_constraints: Vec<String>,
    pub with_gradient: bool,
    pub enable_xla: bool,
    pub native_serialization: bool,
    pub native_serialization_platforms: Option<Vec<String>>,
    pub native_serialization_disabled_checks: Vec<DisabledSafetyCheck>,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        Self {
            polymorphic_shapes: Vec::new(),
            polymorphic_constraints: Vec::new(),
            with_gradient: true,
            enable_xla: false,
            native_serialization: false,
            native_serialization_platforms: None,
            native_serialization_disabled_checks: Vec::new(),
        }
    }
}

impl ConvertOptions {
    pub fn with_native_serialization(mut self, enabled: bool) -> Self {
        self.native_serialization = enabled;
        self
    }

    pub fn with_enable_xla(mut self, enabled: bool) -> Self {
        self.enable_xla = enabled;
        self
    }

    pub fn with_gradient(mut self, enabled: bool) -> Self {
        self.with_gradient = enabled;
        self
    }

    pub fn with_platforms(mut self, platforms: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.native_serialization_platforms = Some(platforms.into_iter().map(Into::into).collect());
        self
    }

    pub fn with_disabled_checks(mut self, checks: impl IntoIterator<Item = DisabledSafetyCheck>) -> Self {
        self.native_serialization_disabled_checks = checks.into_iter().collect();
        self
    }

    pub fn validate(&self) -> Result<(), CoreIrError> {
        let Some(platforms) = &self.native_serialization_platforms else {
            return Ok(());
        };
        if platforms.iter().all(|platform| SUPPORTED_PLATFORMS.contains(&platform.as_str())) {
            Ok(())
        } else {
            let shown = platforms
                .iter()
                .map(|p| format!("'{p}'"))
                .collect::<Vec<_>>()
                .join(", ");
            Err(value_error(format!(
                "native_serialization_platforms must be a sequence containing a subset of {{'cpu', 'cuda', 'rocm', 'tpu'}}. Got: [{shown}]"
            )))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvertedFunctionContract {
    pub options: ConvertOptions,
    pub tensorflow_runtime_required: bool,
}

pub fn convert(options: ConvertOptions) -> Result<ConvertedFunctionContract, CoreIrError> {
    options.validate()?;
    Ok(ConvertedFunctionContract {
        options,
        tensorflow_runtime_required: true,
    })
}

impl ConvertedFunctionContract {
    pub fn invoke_without_tensorflow(&self) -> Result<(), CoreIrError> {
        Err(CoreIrError::UnsupportedProvider {
            operation: "jax.experimental.jax2tf.convert TensorFlow runtime",
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TfShapeDtypeStruct {
    pub shape: Vec<Option<usize>>,
    pub dtype: String,
}

impl TfShapeDtypeStruct {
    pub fn new(shape: impl IntoIterator<Item = Option<usize>>, dtype: impl Into<String>) -> Result<Self, CoreIrError> {
        let dtype = dtype.into();
        if dtype.is_empty() {
            return Err(type_error("dtype must be specified"));
        }
        Ok(Self { shape: shape.into_iter().collect(), dtype })
    }

    pub fn has_static_shape(&self) -> bool {
        self.shape.iter().all(Option::is_some)
    }
}

pub fn dtype_of_val(value: &TfShapeDtypeStruct) -> &str {
    &value.dtype
}

pub fn to_tf_dtype(jax_dtype: &str) -> String {
    if jax_dtype == "float0" {
        "bool".to_owned()
    } else {
        jax_dtype.to_owned()
    }
}

pub fn to_jax_dtype(tf_dtype: &str) -> Result<String, CoreIrError> {
    const NUMERIC_DTYPES: [&str; 15] = [
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "bfloat16",
        "float16",
        "float32",
        "float64",
        "complex64",
        "complex128",
    ];
    if !NUMERIC_DTYPES.contains(&tf_dtype) {
        return Err(type_error(format!(
            "dtype {tf_dtype} is not a valid JAX array type. Only arrays of numeric types are supported by JAX."
        )));
    }
    let canonical = match tf_dtype {
        "float64" => "float32",
        "int64" => "int32",
        "uint64" => "uint32",
        "complex128" => "complex64",
        other => other,
    };
    Ok(canonical.to_owned())
}

pub fn aval_to_tf_shape(shape: &[Option<usize>]) -> Vec<Option<usize>> {
    shape.to_vec()
}

thread_local! {
    static INSIDE_CALL_TF: Cell<bool> = const { Cell::new(false) };
}

#[derive(Debug)]
pub struct CallTfGuard {
    previous: bool,
}

pub fn inside_call_tf() -> CallTfGuard {
    let previous = INSIDE_CALL_TF.with(|state| {
        let previous = state.get();
        state.set(true);
        previous
    });
    CallTfGuard { previous }
}

pub fn is_inside_call_tf() -> bool {
    INSIDE_CALL_TF.with(Cell::get)
}

impl Drop for CallTfGuard {
    fn drop(&mut self) {
        INSIDE_CALL_TF.with(|state| state.set(self.previous));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallTfEffect {
    Unordered,
    Ordered,
}

impl fmt::Display for CallTfEffect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Unordered => "CallTfEffect",
            Self::Ordered => "CallTfOrderedEffect",
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallTfOptions {
    pub has_side_effects: bool,
    pub ordered: bool,
    pub output_shape_dtype: Option<TfShapeDtypeStruct>,
    pub call_tf_graph: bool,
}

impl Default for CallTfOptions {
    fn default() -> Self {
        Self {
            has_side_effects: true,
            ordered: false,
            output_shape_dtype: None,
            call_tf_graph: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallTfDescriptor {
    pub options: CallTfOptions,
    pub effect: Option<CallTfEffect>,
    pub dlpack_platforms: &'static [&'static str],
}

pub fn call_tf(options: CallTfOptions) -> Result<CallTfDescriptor, CoreIrError> {
    Ok(CallTfDescriptor {
        effect: if options.ordered {
            Some(CallTfEffect::Ordered)
        } else if options.has_side_effects {
            Some(CallTfEffect::Unordered)
        } else {
            None
        },
        options,
        dlpack_platforms: &["gpu"],
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TfResultContract {
    pub dtype: String,
    pub shape: Vec<Option<usize>>,
}

pub fn check_tf_result(
    index: usize,
    result: &TfResultContract,
    expected: Option<&TfShapeDtypeStruct>,
) -> Result<(), CoreIrError> {
    if result.dtype.is_empty() {
        return Err(value_error(format!(
            "The called TF function returns a result that is not convertible to JAX: {result:?}."
        )));
    }
    let Some(expected) = expected else {
        return Ok(());
    };
    let expected_dtype = to_tf_dtype(&expected.dtype);
    if result.dtype != expected_dtype || result.shape.len() != expected.shape.len()
        || result.shape.iter().zip(&expected.shape).any(|(actual, expected)| {
            actual.zip(*expected).is_some_and(|(actual, expected)| actual != expected)
        })
    {
        return Err(value_error(format!(
            "The shapes or dtypes returned by the TensorFlow function do not match the declared output_shape_dtype: Result[{index}] is {}[{:?}] vs. expected {}[{:?}]",
            result.dtype, result.shape, expected_dtype, expected.shape
        )));
    }
    Ok(())
}

pub fn call_tf_abstract_eval(
    options: &CallTfOptions,
    inferred_outputs: Option<&[TfShapeDtypeStruct]>,
) -> Result<(Vec<TfShapeDtypeStruct>, Option<CallTfEffect>), CoreIrError> {
    let effect = call_tf(options.clone())?.effect;
    if let Some(output) = &options.output_shape_dtype {
        return Ok((vec![output.clone()], effect));
    }
    let Some(outputs) = inferred_outputs else {
        return Ok((Vec::new(), effect));
    };
    if outputs.iter().all(TfShapeDtypeStruct::has_static_shape) {
        return Ok((outputs.to_vec(), effect));
    }
    Err(value_error(
        "call_tf cannot call functions whose output has dynamic shape. Consider using the `output_shape_dtype` argument to call_tf.\nSee https://github.com/jax-ml/jax/blob/main/jax/experimental/jax2tf/README.md#limitations-of-call_tf for a discussion.",
    ))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallTfLoweringDescriptor {
    pub platform: String,
    pub tf_platform: String,
    pub call_tf_graph: bool,
    pub ordered: bool,
    pub has_side_effects: bool,
    pub dynamic_output_shape: bool,
}

impl CallTfLoweringDescriptor {
    pub fn new(
        platform: impl Into<String>,
        options: &CallTfOptions,
        dynamic_output_shape: bool,
    ) -> Result<Self, CoreIrError> {
        let platform = platform.into();
        let tf_platform = match platform.as_str() {
            "cpu" | "tpu" => platform.to_ascii_uppercase(),
            "cuda" => "GPU".to_owned(),
            _ => return Err(value_error("platform {platform} not supported")),
        };
        if options.ordered && !options.call_tf_graph {
            return Err(source_error(
                SourceErrorClass::NotImplementedError,
                "ordered=True is not supported in the jitted context without `call_tf_graph=True`",
            ));
        }
        if dynamic_output_shape {
            return Err(value_error(
                "Compiled TensorFlow function has dynamic output shape. call_tf can used in a staged context (under jax.jit, lax.scan, etc.) only with compilable functions with static output shapes. See https://github.com/jax-ml/jax/blob/main/jax/experimental/jax2tf/README.md#limitations-of-call_tf for a discussion.",
            ));
        }
        Ok(Self {
            platform,
            tf_platform,
            call_tf_graph: options.call_tf_graph,
            ordered: options.ordered,
            has_side_effects: options.has_side_effects,
            dynamic_output_shape,
        })
    }
}

pub fn add_to_call_tf_concrete_function_list(name: &str, names: &mut Vec<String>) -> usize {
    if let Some(index) = names.iter().position(|item| item == name) {
        index
    } else {
        names.push(name.to_owned());
        names.len() - 1
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddedGraphCustomCallDescriptor {
    pub call_target_name: &'static str,
    pub has_side_effect: bool,
    pub ordered: bool,
    pub called_index: usize,
}

pub fn emit_tf_embedded_graph_custom_call(
    concrete_function_name: &str,
    names: Option<&mut Vec<String>>,
    has_side_effects: bool,
    ordered: bool,
) -> Result<EmbeddedGraphCustomCallDescriptor, CoreIrError> {
    let Some(names) = names else {
        return Err(value_error(
            "call_tf_graph=True only support exporting by jax2tf.convert currently.",
        ));
    };
    Ok(EmbeddedGraphCustomCallDescriptor {
        call_target_name: "tf.call_tf_function",
        has_side_effect: has_side_effects,
        ordered,
        called_index: add_to_call_tf_concrete_function_list(concrete_function_name, names),
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XlaCallModuleDescriptor {
    pub version: u32,
    pub output_count: usize,
    pub input_count: usize,
    pub platforms: Vec<String>,
    pub function_list: Vec<String>,
    pub has_token_input_output: bool,
    pub disabled_checks: Vec<String>,
    pub use_shardy_partitioner: bool,
    pub module: Vec<u8>,
    pub kept_input_indices: Vec<usize>,
}

pub fn build_xla_call_module_descriptor(
    exported: &Exported,
    max_supported_version: u32,
    function_list: impl IntoIterator<Item = impl Into<String>>,
) -> Result<XlaCallModuleDescriptor, CoreIrError> {
    exported.validate()?;
    let version = exported.calling_convention_version;
    if version > max_supported_version {
        return Err(source_error(
            SourceErrorClass::NotImplementedError,
            format!(
                "XlaCallModule from your TensorFlow installation supports up to serialization version {max_supported_version} but the serialized module needs version {version}. You should upgrade TensorFlow, e.g., to tf_nightly."
            ),
        ));
    }
    let mut platforms: Vec<String> = exported
        .platforms
        .iter()
        .map(|platform| platform.to_ascii_uppercase())
        .collect();
    if (3..6).contains(&version)
        && exported.disabled_safety_checks.iter().any(|check| check == &DisabledSafetyCheck::platform())
    {
        platforms.clear();
    }
    Ok(XlaCallModuleDescriptor {
        version,
        output_count: exported.out_avals.len(),
        input_count: exported.in_avals.len(),
        platforms,
        function_list: function_list.into_iter().map(Into::into).collect(),
        has_token_input_output: false,
        disabled_checks: if version >= 6 {
            exported.disabled_safety_checks.iter().map(ToString::to_string).collect()
        } else {
            Vec::new()
        },
        use_shardy_partitioner: version >= 10,
        module: exported.mlir_module_serialized.clone(),
        kept_input_indices: exported.module_kept_var_idx.clone(),
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileAssignment {
    pub dimensions: Vec<usize>,
    pub devices: Vec<usize>,
    pub replicated: bool,
}

pub fn split_to_logical_devices(partition_dimensions: Option<&[usize]>) -> Result<TileAssignment, CoreIrError> {
    let Some(dimensions) = partition_dimensions else {
        return Ok(TileAssignment { dimensions: Vec::new(), devices: Vec::new(), replicated: true });
    };
    let count = dimensions.iter().try_fold(1usize, |count, dimension| {
        count.checked_mul(*dimension).ok_or_else(|| value_error("partition_dimensions product overflow"))
    })?;
    Ok(TileAssignment {
        dimensions: dimensions.to_vec(),
        devices: (0..count).collect(),
        replicated: false,
    })
}

pub fn shard_value_contract(
    replicated: bool,
    executing_eagerly: bool,
) -> Result<bool, CoreIrError> {
    if executing_eagerly && !replicated {
        return Err(value_error(
            "A jit function with sharded arguments or results must be used under a `tf.function` context. See https://github.com/jax-ml/jax/blob/main/jax/experimental/jax2tf/README.md#support-for-partitioning for a discussion",
        ));
    }
    Ok(!replicated)
}

pub const JAX2TF_PUBLIC_EXPORTS: &[&str] = &[
    "convert",
    "eval_polymorphic_shape",
    "dtype_of_val",
    "split_to_logical_devices",
    "DisabledSafetyCheck",
    "PolyShape",
    "call_tf",
];

pub fn has_jax2tf_export(name: &str) -> bool {
    JAX2TF_PUBLIC_EXPORTS.contains(&name)
}
