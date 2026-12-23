//! Python-free orchestration of the pinned JAX PJRT GPU option factory.
//!
//! This module translates only the environment/options layer from
//! jaxlib.xla_client.generate_pjrt_gpu_plugin_options. Native PJRT value
//! encoding and client construction remain separate operations.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

use indexmap::IndexMap;
use num_bigint::BigInt;
use unicode_general_category::{GeneralCategory, get_general_category};

pub use crate::_jax::{
    Array, ArrayCopySemantics, ArrayImpl, AutotuneCacheMode, Client, CompileOptions,
    CpuCollectives, Device, DeviceAssignment, DeviceList, DeviceTopology, DistributedRuntimeClient,
    Executable, GSPMDSharding, HostBufferSemantics, LoadedExecutable, Memory, NamedSharding,
    PjRtLayout, PjitFunction, ScalarOption, Sharding, SingleDeviceSharding,
    TransferServerInterfaceFactory, Traceback, TracebackScope,
};
use crate::_jax::ContractResult;
use crate::mlir::NativeBoundaryError;
use crate::python_compat::{IntegerParseError, parse_decimal_integer, python_repr};

/// The xla_client compatibility version from the pinned JAX source.
pub const XLA_CLIENT_VERSION: u32 = 525;

#[allow(non_upper_case_globals)]
pub const _version: u32 = XLA_CLIENT_VERSION;

/// Function-like forwarding macro for the source-shaped bang form.
#[macro_export]
macro_rules! generate_pjrt_gpu_plugin_options {
    () => {{ $crate::xla_client::generate_pjrt_gpu_plugin_options() }};
}

pub use crate::generate_pjrt_gpu_plugin_options;

/// Names used by the Python facade before handing a request to native XLA.
pub const XLA_PLATFORM_NAMES: &[(&str, &str)] = &[("cpu", "Host"), ("gpu", "CUDA")];

fn xla_platform_name(platform: &str) -> String {
    XLA_PLATFORM_NAMES
        .iter()
        .find_map(|(source, native)| (*source == platform).then_some((*native).to_owned()))
        .unwrap_or_else(|| platform.to_owned())
}

fn invalid(operation: &'static str, message: impl Into<String>) -> NativeBoundaryError {
    NativeBoundaryError::invalid(operation, message)
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PjrtPluginHandle {
    pub plugin_name: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PjrtPluginState {
    handle: PjrtPluginHandle,
    initialized: bool,
}

fn plugin_states() -> &'static Mutex<BTreeMap<String, PjrtPluginState>> {
    static STATES: OnceLock<Mutex<BTreeMap<String, PjrtPluginState>>> = OnceLock::new();
    STATES.get_or_init(|| Mutex::new(BTreeMap::new()))
}

pub fn pjrt_plugin_loaded(plugin_name: &str) -> bool {
    plugin_states().lock().unwrap().contains_key(plugin_name)
}

pub fn load_pjrt_plugin_dynamically(
    plugin_name: &str,
    library_path: &str,
) -> ContractResult<PjrtPluginHandle> {
    if plugin_name.is_empty() {
        return Err(invalid(
            "jaxlib.xla_client.load_pjrt_plugin_dynamically",
            "plugin name must not be empty",
        ));
    }
    if library_path.is_empty() {
        return Err(invalid(
            "jaxlib.xla_client.load_pjrt_plugin_dynamically",
            "library path must not be empty",
        ));
    }
    let handle = PjrtPluginHandle {
        plugin_name: plugin_name.to_owned(),
    };
    plugin_states().lock().unwrap().insert(
        plugin_name.to_owned(),
        PjrtPluginState {
            handle: handle.clone(),
            initialized: false,
        },
    );
    Ok(handle)
}

pub fn load_pjrt_plugin_with_c_api(plugin_name: &str, c_api: usize) -> ContractResult<()> {
    if c_api == 0 {
        return Err(invalid(
            "jaxlib.xla_client.load_pjrt_plugin_with_c_api",
            "c_api must be non-null",
        ));
    }
    let handle = PjrtPluginHandle {
        plugin_name: plugin_name.to_owned(),
    };
    plugin_states().lock().unwrap().insert(
        plugin_name.to_owned(),
        PjrtPluginState {
            handle,
            initialized: false,
        },
    );
    Ok(())
}

pub fn pjrt_plugin_initialized(plugin_name: &str) -> bool {
    plugin_states()
        .lock()
        .unwrap()
        .get(plugin_name)
        .is_some_and(|state| state.initialized)
}

pub fn initialize_pjrt_plugin(plugin_name: &str) -> ContractResult<()> {
    let mut states = plugin_states().lock().unwrap();
    let Some(state) = states.get_mut(plugin_name) else {
        return Err(invalid(
            "jaxlib.xla_client.initialize_pjrt_plugin",
            "PJRT plugin must be loaded before initialization",
        ));
    };
    state.initialized = true;
    Ok(())
}

pub fn make_cpu_client(
    asynchronous: bool,
    distributed_client: Option<&DistributedRuntimeClient>,
    node_id: i64,
    num_nodes: i64,
    collectives: Option<&CpuCollectives>,
    num_devices: Option<usize>,
    _get_local_topology_timeout_minutes: Option<i64>,
    _get_global_topology_timeout_minutes: Option<i64>,
    transfer_server_factory: Option<&TransferServerInterfaceFactory>,
) -> ContractResult<Client> {
    if num_nodes <= 0 || node_id < 0 || node_id >= num_nodes {
        return Err(invalid(
            "jaxlib.xla_client.make_cpu_client",
            "node_id must be in [0, num_nodes)",
        ));
    }
    crate::_jax::get_tfrt_cpu_client(
        asynchronous,
        distributed_client,
        node_id,
        num_nodes,
        collectives,
        num_devices,
        transfer_server_factory,
    )
}

pub fn make_tfrt_tpu_c_api_device_topology(
    topology_name: &str,
    options: &BTreeMap<String, ScalarOption>,
) -> ContractResult<DeviceTopology> {
    crate::_jax::get_default_c_api_topology("tpu", topology_name, options)
}

pub fn make_c_api_device_topology(
    c_api: usize,
    topology_name: &str,
    options: &BTreeMap<String, ScalarOption>,
) -> ContractResult<DeviceTopology> {
    if c_api == 0 {
        return Err(invalid(
            "jaxlib.xla_client.make_c_api_device_topology",
            "c_api must be non-null",
        ));
    }
    crate::_jax::get_c_api_topology(c_api, topology_name, options)
}

pub fn make_c_api_client(
    plugin_name: &str,
    options: Option<&BTreeMap<String, ScalarOption>>,
    distributed_client: Option<&DistributedRuntimeClient>,
    transfer_server_factory: Option<&TransferServerInterfaceFactory>,
    force_dcn_cross_host_transfers: bool,
    sort_devices_by_process_index: bool,
) -> ContractResult<Client> {
    if !pjrt_plugin_loaded(plugin_name) {
        return Err(invalid(
            "jaxlib.xla_client.make_c_api_client",
            "PJRT plugin must be loaded before creating a client",
        ));
    }
    let empty = BTreeMap::new();
    crate::_jax::get_c_api_client(
        plugin_name,
        options.unwrap_or(&empty),
        distributed_client,
        transfer_server_factory,
        force_dcn_cross_host_transfers,
        sort_devices_by_process_index,
    )
}

#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum CustomCallTargetTraits {
    DEFAULT = 0,
    COMMAND_BUFFER_COMPATIBLE = 1,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CustomCallTarget {
    pub name: String,
    pub fn_ptr: usize,
    pub platform: String,
    pub api_version: i64,
    pub traits: CustomCallTargetTraits,
}

type CustomCallHandler = Arc<dyn Fn(CustomCallTarget) + Send + Sync + 'static>;
type CustomTypeHandler = Arc<dyn Fn(String, usize) + Send + Sync + 'static>;

#[derive(Default)]
struct CallbackRegistry {
    call_handlers: BTreeMap<String, CustomCallHandler>,
    calls: BTreeMap<String, Vec<CustomCallTarget>>,
    type_handlers: BTreeMap<String, CustomTypeHandler>,
    types: BTreeMap<String, Vec<(String, usize)>>,
}

fn callbacks() -> &'static Mutex<CallbackRegistry> {
    static CALLBACKS: OnceLock<Mutex<CallbackRegistry>> = OnceLock::new();
    CALLBACKS.get_or_init(|| Mutex::new(CallbackRegistry::default()))
}

pub fn register_custom_call_target(
    name: &str,
    fn_ptr: usize,
    platform: &str,
    api_version: i64,
    traits: CustomCallTargetTraits,
) {
    let target = CustomCallTarget {
        name: name.to_owned(),
        fn_ptr,
        platform: xla_platform_name(platform),
        api_version,
        traits,
    };
    let handler = {
        let mut callbacks = callbacks().lock().unwrap();
        if let Some(handler) = callbacks.call_handlers.get(&target.platform) {
            Some(Arc::clone(handler))
        } else {
            callbacks
                .calls
                .entry(target.platform.clone())
                .or_default()
                .push(target.clone());
            None
        }
    };
    if let Some(handler) = handler {
        handler(target);
    }
}

pub fn register_custom_call_handler<F>(platform: &str, handler: F)
where
    F: Fn(CustomCallTarget) + Send + Sync + 'static,
{
    let platform = xla_platform_name(platform);
    let handler: CustomCallHandler = Arc::new(handler);
    let pending = {
        let mut callbacks = callbacks().lock().unwrap();
        if callbacks.call_handlers.contains_key(&platform) {
            return;
        }
        callbacks.call_handlers.insert(platform.clone(), Arc::clone(&handler));
        callbacks.calls.remove(&platform).unwrap_or_default()
    };
    for target in pending {
        handler(target);
    }
}

pub fn custom_call_targets(platform: &str) -> BTreeMap<String, usize> {
    callbacks()
        .lock()
        .unwrap()
        .calls
        .get(&xla_platform_name(platform))
        .into_iter()
        .flat_map(|targets| targets.iter().map(|target| (target.name.clone(), target.fn_ptr)))
        .collect()
}

pub fn register_custom_type(type_name: &str, type_id: usize, platform: &str) {
    let platform = xla_platform_name(platform);
    let handler = {
        let mut callbacks = callbacks().lock().unwrap();
        if let Some(handler) = callbacks.type_handlers.get(&platform) {
            Some(Arc::clone(handler))
        } else {
            callbacks
                .types
                .entry(platform)
                .or_default()
                .push((type_name.to_owned(), type_id));
            None
        }
    };
    if let Some(handler) = handler {
        handler(type_name.to_owned(), type_id);
    }
}

pub fn register_custom_type_handler<F>(platform: &str, handler: F)
where
    F: Fn(String, usize) + Send + Sync + 'static,
{
    let platform = xla_platform_name(platform);
    let handler: CustomTypeHandler = Arc::new(handler);
    let pending = {
        let mut callbacks = callbacks().lock().unwrap();
        if callbacks.type_handlers.contains_key(&platform) {
            return;
        }
        callbacks.type_handlers.insert(platform.clone(), Arc::clone(&handler));
        callbacks.types.remove(&platform).unwrap_or_default()
    };
    for (name, type_id) in pending {
        handler(name, type_id);
    }
}

pub struct ExecutionStreamGuard {
    saved: i64,
}

impl Drop for ExecutionStreamGuard {
    fn drop(&mut self) {
        crate::_jax::set_execution_stream_id(self.saved);
    }
}

pub fn execution_stream_id(new_id: i64) -> ExecutionStreamGuard {
    let saved = crate::_jax::get_execution_stream_id();
    crate::_jax::set_execution_stream_id(new_id);
    ExecutionStreamGuard { saved }
}

/// A deferred GPU plugin option. Integers remain arbitrary precision until a
/// later native-boundary adapter explicitly chooses an ABI representation.
#[derive(Clone, Debug, PartialEq)]
pub enum PjrtGpuPluginOptionValue {
    String(String),
    Integer(BigInt),
    Float(f64),
    Bool(bool),
}

/// Ordered options produced by generate_pjrt_gpu_plugin_options.
pub type PjrtGpuPluginOptions = IndexMap<String, PjrtGpuPluginOptionValue>;

/// Failure while reading or parsing one GPU plugin environment option.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PjrtGpuPluginOptionsError {
    EnvironmentNotUnicode {
        name: String,
        value: std::ffi::OsString,
    },
    ConflictingMemoryFraction,
    InvalidAllocator {
        value: String,
    },
    InvalidFloat {
        value: String,
    },
    InvalidInteger {
        value: String,
    },
    IntegerDigitLimit {
        digits: usize,
    },
}

impl std::fmt::Display for PjrtGpuPluginOptionsError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EnvironmentNotUnicode { name, value } => {
                write!(
                    formatter,
                    "environment variable {name} is not valid Unicode: {value:?}"
                )
            }
            Self::ConflictingMemoryFraction => formatter.write_str(
                "XLA_CLIENT_MEM_FRACTION is specified together with \
                 XLA_PYTHON_CLIENT_MEM_FRACTION. Remove the latter one, it is deprecated.",
            ),
            Self::InvalidAllocator { value } => write!(
                formatter,
                "XLA_PYTHON_CLIENT_ALLOCATOR env var must be one of \
                 \"default\", \"platform\", \"bfc\", \"cuda_async\", \"vmm\", \"address\", \
                 got \"{value}\""
            ),
            Self::InvalidFloat { value } => write!(
                formatter,
                "could not convert string to float: {}",
                python_repr(value)
            ),
            Self::InvalidInteger { value } => write!(
                formatter,
                "invalid literal for int() with base 10: {}",
                python_repr(value)
            ),
            Self::IntegerDigitLimit { digits } => write!(
                formatter,
                "Exceeds the limit (4300 digits) for integer string conversion: value has {digits} digits; use sys.set_int_max_str_digits() to increase the limit"
            ),
        }
    }
}

impl std::error::Error for PjrtGpuPluginOptionsError {}

/// Read the process environment and generate the ordered GPU plugin options.
pub fn generate_pjrt_gpu_plugin_options() -> Result<PjrtGpuPluginOptions, PjrtGpuPluginOptionsError>
{
    generate_pjrt_gpu_plugin_options_with(|name| match std::env::var_os(name) {
        None => Ok(None),
        Some(value) => value.clone().into_string().map(Some).map_err(|_| {
            PjrtGpuPluginOptionsError::EnvironmentNotUnicode {
                name: name.to_owned(),
                value,
            }
        }),
    })
}

fn generate_pjrt_gpu_plugin_options_with<L>(
    lookup: L,
) -> Result<PjrtGpuPluginOptions, PjrtGpuPluginOptionsError>
where
    L: Fn(&str) -> Result<Option<String>, PjrtGpuPluginOptionsError>,
{
    let mut options = IndexMap::new();
    options.insert(
        "platform_name".to_owned(),
        PjrtGpuPluginOptionValue::String("cuda".to_owned()),
    );

    let allocator = lookup("XLA_PYTHON_CLIENT_ALLOCATOR")?
        .unwrap_or_else(|| "default".to_owned())
        .to_lowercase();
    let mut memory_fraction = lookup("XLA_CLIENT_MEM_FRACTION")?.unwrap_or_default();
    let deprecated_memory_fraction = lookup("XLA_PYTHON_CLIENT_MEM_FRACTION")?.unwrap_or_default();
    if !deprecated_memory_fraction.is_empty() {
        if !memory_fraction.is_empty() {
            return Err(PjrtGpuPluginOptionsError::ConflictingMemoryFraction);
        }
        memory_fraction = deprecated_memory_fraction;
    }
    let preallocate = lookup("XLA_PYTHON_CLIENT_PREALLOCATE")?.unwrap_or_default();
    let collective_memory_size =
        lookup("XLA_PYTHON_CLIENT_COLLECTIVE_MEM_SIZE_MB")?.unwrap_or_default();

    const ALLOWED_ALLOCATORS: [&str; 6] =
        ["default", "platform", "bfc", "cuda_async", "vmm", "address"];
    if !ALLOWED_ALLOCATORS.contains(&allocator.as_str()) {
        return Err(PjrtGpuPluginOptionsError::InvalidAllocator { value: allocator });
    }
    options.insert(
        "allocator".to_owned(),
        PjrtGpuPluginOptionValue::String(allocator),
    );

    if !memory_fraction.is_empty() {
        options.insert(
            "memory_fraction".to_owned(),
            PjrtGpuPluginOptionValue::Float(parse_python_float(&memory_fraction)?),
        );
    } else {
        options.insert(
            "memory_fraction_policy".to_owned(),
            PjrtGpuPluginOptionValue::String("0.75+".to_owned()),
        );
    }

    if !preallocate.is_empty() {
        options.insert(
            "preallocate".to_owned(),
            PjrtGpuPluginOptionValue::Bool(!matches!(
                preallocate.as_str(),
                "false" | "False" | "0"
            )),
        );
    }

    if !collective_memory_size.is_empty() {
        let value = parse_python_int(&collective_memory_size)?;
        options.insert(
            "collective_memory_size".to_owned(),
            PjrtGpuPluginOptionValue::Integer(value * (BigInt::from(1_u32) << 20)),
        );
    }

    let abort =
        lookup("XLA_PYTHON_CLIENT_ABORT_COLLECTIVES_ON_FAILURE")?.unwrap_or_else(|| "0".to_owned());
    options.insert(
        "abort_collectives_on_failure".to_owned(),
        PjrtGpuPluginOptionValue::Bool(parse_python_int(&abort)? != BigInt::from(0_u8)),
    );

    let use_tfrt_gpu_client =
        lookup("XLA_PYTHON_CLIENT_USE_TFRT_GPU_CLIENT")?.unwrap_or_else(|| "0".to_owned());
    options.insert(
        "use_tfrt_gpu_client".to_owned(),
        PjrtGpuPluginOptionValue::Bool(
            parse_python_int(&use_tfrt_gpu_client)? != BigInt::from(0_u8),
        ),
    );

    Ok(options)
}

fn parse_python_int(value: &str) -> Result<BigInt, PjrtGpuPluginOptionsError> {
    parse_decimal_integer(value).map_err(|error| match error {
        IntegerParseError::Invalid { value } => PjrtGpuPluginOptionsError::InvalidInteger { value },
        IntegerParseError::DigitLimit { digits } => {
            PjrtGpuPluginOptionsError::IntegerDigitLimit { digits }
        }
    })
}
fn parse_python_float(value: &str) -> Result<f64, PjrtGpuPluginOptionsError> {
    let original = value.to_owned();
    let mut normalized = String::with_capacity(value.len());
    for character in value.trim_matches(is_python_whitespace).chars() {
        if character == '_' {
            normalized.push(character);
        } else if let Some(digit) = unicode_decimal_digit(character) {
            normalized.push(char::from_digit(digit, 10).expect("decimal digit is below ten"));
        } else {
            normalized.push(character);
        }
    }
    let (sign, body) = if normalized.starts_with('+') || normalized.starts_with('-') {
        (&normalized[..1], &normalized[1..])
    } else {
        ("", normalized.as_str())
    };
    if body.eq_ignore_ascii_case("inf") || body.eq_ignore_ascii_case("infinity") {
        return Ok(if sign == "-" {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }
    if body.eq_ignore_ascii_case("nan") {
        return Ok(if sign == "-" { -f64::NAN } else { f64::NAN });
    }
    if !valid_float_literal(body) {
        return Err(PjrtGpuPluginOptionsError::InvalidFloat { value: original });
    }
    normalized
        .replace('_', "")
        .parse()
        .map_err(|_| PjrtGpuPluginOptionsError::InvalidFloat { value: original })
}

fn valid_float_literal(value: &str) -> bool {
    let bytes = value.as_bytes();
    let mut index = 0;
    let mut before_dot = false;
    let mut after_dot = false;
    while index < bytes.len() && bytes[index].is_ascii_digit() {
        before_dot = true;
        index += 1;
        if index < bytes.len() && bytes[index] == b'_' {
            if index + 1 >= bytes.len() || !bytes[index + 1].is_ascii_digit() {
                return false;
            }
            index += 1;
        }
    }
    if index < bytes.len() && bytes[index] == b'.' {
        index += 1;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            after_dot = true;
            index += 1;
            if index < bytes.len() && bytes[index] == b'_' {
                if index + 1 >= bytes.len() || !bytes[index + 1].is_ascii_digit() {
                    return false;
                }
                index += 1;
            }
        }
    }
    if !before_dot && !after_dot {
        return false;
    }
    if index < bytes.len() && matches!(bytes[index], b'e' | b'E') {
        index += 1;
        if index < bytes.len() && matches!(bytes[index], b'+' | b'-') {
            index += 1;
        }
        let mut exponent_digits = false;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            exponent_digits = true;
            index += 1;
            if index < bytes.len() && bytes[index] == b'_' {
                if index + 1 >= bytes.len() || !bytes[index + 1].is_ascii_digit() {
                    return false;
                }
                index += 1;
            }
        }
        if !exponent_digits {
            return false;
        }
    }
    index == bytes.len()
}

fn unicode_decimal_digit(character: char) -> Option<u32> {
    if get_general_category(character) != GeneralCategory::DecimalNumber {
        return None;
    }
    let value = character as u32;
    let mut block_start = value;
    while block_start > 0 {
        let previous = char::from_u32(block_start - 1)?;
        if get_general_category(previous) != GeneralCategory::DecimalNumber {
            break;
        }
        block_start -= 1;
    }
    Some((value - block_start) % 10)
}

fn is_python_whitespace(character: char) -> bool {
    matches!(
        character,
        '\u{0009}'..='\u{000d}'
            | '\u{0020}'
            | '\u{0085}'
            | '\u{00a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lookup<'a>(
        values: &'a [(&'a str, &'a str)],
    ) -> impl Fn(&str) -> Result<Option<String>, PjrtGpuPluginOptionsError> + 'a {
        move |name| {
            Ok(values
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned()))
        }
    }

    #[test]
    fn source_options_preserve_order_precedence_and_numeric_values() {
        let values = [
            ("XLA_PYTHON_CLIENT_ALLOCATOR", "CUDA_ASYNC"),
            ("XLA_PYTHON_CLIENT_MEM_FRACTION", "2"),
            ("XLA_PYTHON_CLIENT_PREALLOCATE", "FALSE"),
            ("XLA_PYTHON_CLIENT_COLLECTIVE_MEM_SIZE_MB", "١٠"),
            ("XLA_PYTHON_CLIENT_ABORT_COLLECTIVES_ON_FAILURE", "-0"),
            ("XLA_PYTHON_CLIENT_USE_TFRT_GPU_CLIENT", "+2"),
        ];
        let options = generate_pjrt_gpu_plugin_options_with(lookup(&values)).unwrap();
        assert_eq!(
            options.keys().map(String::as_str).collect::<Vec<_>>(),
            [
                "platform_name",
                "allocator",
                "memory_fraction",
                "preallocate",
                "collective_memory_size",
                "abort_collectives_on_failure",
                "use_tfrt_gpu_client"
            ]
        );
        assert_eq!(
            options.get("allocator"),
            Some(&PjrtGpuPluginOptionValue::String("cuda_async".to_owned()))
        );
        assert_eq!(
            options.get("collective_memory_size"),
            Some(&PjrtGpuPluginOptionValue::Integer(BigInt::from(
                10_485_760_u32
            )))
        );
        assert_eq!(
            options.get("preallocate"),
            Some(&PjrtGpuPluginOptionValue::Bool(true))
        );
        assert_eq!(
            options.get("abort_collectives_on_failure"),
            Some(&PjrtGpuPluginOptionValue::Bool(false))
        );
        assert_eq!(
            options.get("use_tfrt_gpu_client"),
            Some(&PjrtGpuPluginOptionValue::Bool(true))
        );
    }

    #[test]
    fn source_options_default_policy_and_error_order() {
        let options = generate_pjrt_gpu_plugin_options_with(lookup(&[])).unwrap();
        assert_eq!(
            options.keys().map(String::as_str).collect::<Vec<_>>(),
            [
                "platform_name",
                "allocator",
                "memory_fraction_policy",
                "abort_collectives_on_failure",
                "use_tfrt_gpu_client"
            ]
        );
        assert_eq!(
            options.get("memory_fraction_policy"),
            Some(&PjrtGpuPluginOptionValue::String("0.75+".to_owned()))
        );

        let values = [
            ("XLA_CLIENT_MEM_FRACTION", "1"),
            ("XLA_PYTHON_CLIENT_MEM_FRACTION", "2"),
        ];
        assert_eq!(
            generate_pjrt_gpu_plugin_options_with(lookup(&values)).unwrap_err(),
            PjrtGpuPluginOptionsError::ConflictingMemoryFraction
        );
        let values = [("XLA_PYTHON_CLIENT_ALLOCATOR", "invalid")];
        assert_eq!(
            generate_pjrt_gpu_plugin_options_with(lookup(&values))
                .unwrap_err()
                .to_string(),
            "XLA_PYTHON_CLIENT_ALLOCATOR env var must be one of \"default\", \"platform\", \"bfc\", \"cuda_async\", \"vmm\", \"address\", got \"invalid\""
        );
    }

    #[test]
    fn source_options_report_python_numeric_errors() {
        let values = [("XLA_CLIENT_MEM_FRACTION", "not-a-float")];
        assert_eq!(
            generate_pjrt_gpu_plugin_options_with(lookup(&values))
                .unwrap_err()
                .to_string(),
            "could not convert string to float: 'not-a-float'"
        );
        let values = [(
            "XLA_PYTHON_CLIENT_ABORT_COLLECTIVES_ON_FAILURE",
            "not-an-int",
        )];
        assert_eq!(
            generate_pjrt_gpu_plugin_options_with(lookup(&values))
                .unwrap_err()
                .to_string(),
            "invalid literal for int() with base 10: 'not-an-int'"
        );
    }
    #[test]
    fn source_version_alias_and_bang_forwarding_compile() {
        assert_eq!(_version, 525);
        let _call: fn() -> Result<PjrtGpuPluginOptions, PjrtGpuPluginOptionsError> =
            || crate::xla_client::generate_pjrt_gpu_plugin_options!();
    }

    #[test]
    fn source_numeric_repr_and_digit_limit_match_helpers() {
        let quoted = [("XLA_CLIENT_MEM_FRACTION", "a'b")];
        assert_eq!(
            generate_pjrt_gpu_plugin_options_with(lookup(&quoted))
                .unwrap_err()
                .to_string(),
            "could not convert string to float: \"a'b\""
        );
        let control = [("XLA_CLIENT_MEM_FRACTION", "\x01")];
        assert_eq!(
            generate_pjrt_gpu_plugin_options_with(lookup(&control))
                .unwrap_err()
                .to_string(),
            "could not convert string to float: '\\x01'"
        );

        let accepted = "1".repeat(4300);
        let result = generate_pjrt_gpu_plugin_options_with(|name| {
            Ok(
                if name == "XLA_PYTHON_CLIENT_ABORT_COLLECTIVES_ON_FAILURE" {
                    Some(accepted.clone())
                } else {
                    None
                },
            )
        });
        assert!(result.is_ok());

        let rejected = "0".repeat(4301);
        let error = generate_pjrt_gpu_plugin_options_with(|name| {
            Ok(
                if name == "XLA_PYTHON_CLIENT_ABORT_COLLECTIVES_ON_FAILURE" {
                    Some(rejected.clone())
                } else {
                    None
                },
            )
        })
        .unwrap_err();
        match error {
            PjrtGpuPluginOptionsError::IntegerDigitLimit { digits } => {
                assert_eq!(digits, 4301);
                assert_eq!(
                    error.to_string(),
                    "Exceeds the limit (4300 digits) for integer string conversion: value has 4301 digits; use sys.set_int_max_str_digits() to increase the limit"
                );
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }
}
