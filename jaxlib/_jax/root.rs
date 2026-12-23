//! Python-free contract facade for `jaxlib._jax.__init__`.
//!
//! This file carries validation, descriptors, and stateful frontend objects.
//! PJRT, XLA, DLPack, distributed-runtime, and traceback execution stays at an
//! explicit native boundary instead of being reimplemented here.

use std::collections::BTreeMap;
use std::fmt;
use std::hash::Hash;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::mlir::NativeBoundaryError;

pub use super::runtime_error::JaxRuntimeError;

pub type ContractResult<T> = Result<T, NativeBoundaryError>;
pub type Array = Vec<u8>;
pub type ArrayImpl = Vec<u8>;

fn unsupported<T>(operation: &'static str) -> ContractResult<T> {
    Err(NativeBoundaryError::unsupported(operation))
}

fn invalid<T>(operation: &'static str, message: impl Into<String>) -> ContractResult<T> {
    Err(NativeBoundaryError::invalid(operation, message))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(i32)]
pub enum AutotuneCacheMode {
    UNSPECIFIED = 0,
    UPDATE = 1,
    READ = 2,
}

#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(i32)]
pub enum HostBufferSemantics {
    IMMUTABLE_ONLY_DURING_CALL = 0,
    IMMUTABLE_UNTIL_TRANSFER_COMPLETES = 1,
    ZERO_COPY = 2,
}

#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(i32)]
pub enum ArrayCopySemantics {
    ALWAYS_COPY = 0,
    REUSE_INPUT = 1,
    DONATE_INPUT = 2,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(i32)]
pub enum RuntimeTracebackMode {
    OFF = 0,
    ON = 1,
    FULL = 2,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ScalarOption {
    String(String),
    Bool(bool),
    Int(i64),
    Float(String),
}

#[derive(Clone, Eq, PartialEq)]
pub struct DeviceAssignment {
    shape: [usize; 2],
    ids: Vec<i32>,
}

impl DeviceAssignment {
    pub fn create(shape: [usize; 2], ids: Vec<i32>) -> ContractResult<Self> {
        let expected = shape[0].checked_mul(shape[1]).ok_or_else(|| {
            NativeBoundaryError::invalid(
                "jaxlib._jax.DeviceAssignment.create",
                "device assignment size overflow",
            )
        })?;
        if ids.len() != expected {
            return invalid(
                "jaxlib._jax.DeviceAssignment.create",
                format!(
                    "device assignment contains {} device ids, expected {expected}",
                    ids.len()
                ),
            );
        }
        Ok(Self { shape, ids })
    }

    pub const fn replica_count(&self) -> usize {
        self.shape[0]
    }

    pub const fn computation_count(&self) -> usize {
        self.shape[1]
    }

    pub fn serialize(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(8 + self.ids.len() * 4);
        bytes.extend_from_slice(&(self.shape[0] as u64).to_le_bytes());
        bytes.extend_from_slice(&(self.shape[1] as u64).to_le_bytes());
        for id in &self.ids {
            bytes.extend_from_slice(&id.to_le_bytes());
        }
        bytes
    }

    pub fn repr(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for DeviceAssignment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DeviceAssignment(shape={:?}, ids={:?})",
            self.shape, self.ids
        )
    }
}

impl fmt::Debug for DeviceAssignment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompileOptions {
    argument_layouts: Option<Vec<Vec<u8>>>,
    parameter_is_tupled_arguments: bool,
    individually_defined_output_indices: Vec<i64>,
    compile_portable_executable: bool,
    executable_build_options: ExecutableBuildOptions,
    env_option_overrides: Vec<(String, ScalarOption)>,
    num_replicas: i64,
    num_partitions: i64,
    profile_version: i64,
    device_assignment: Option<DeviceAssignment>,
    serialized: Vec<u8>,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl CompileOptions {
    pub fn new() -> Self {
        Self {
            argument_layouts: None,
            parameter_is_tupled_arguments: false,
            individually_defined_output_indices: Vec::new(),
            compile_portable_executable: false,
            executable_build_options: ExecutableBuildOptions::new(),
            env_option_overrides: Vec::new(),
            num_replicas: 1,
            num_partitions: 1,
            profile_version: 0,
            device_assignment: None,
            serialized: Vec::new(),
        }
    }

    pub fn argument_layouts(&self) -> Option<Vec<Vec<u8>>> {
        self.argument_layouts.clone()
    }

    pub fn set_argument_layouts(&mut self, value: Option<Vec<Vec<u8>>>) {
        self.argument_layouts = value;
    }

    pub const fn parameter_is_tupled_arguments(&self) -> bool {
        self.parameter_is_tupled_arguments
    }

    pub fn set_parameter_is_tupled_arguments(&mut self, value: bool) {
        self.parameter_is_tupled_arguments = value;
    }

    pub fn individually_defined_output_indices(&self) -> Vec<i64> {
        self.individually_defined_output_indices.clone()
    }

    pub fn set_individually_defined_output_indices(&mut self, value: Vec<i64>) {
        self.individually_defined_output_indices = value;
    }

    pub const fn compile_portable_executable(&self) -> bool {
        self.compile_portable_executable
    }

    pub fn set_compile_portable_executable(&mut self, value: bool) {
        self.compile_portable_executable = value;
    }

    pub fn executable_build_options(&self) -> &ExecutableBuildOptions {
        &self.executable_build_options
    }

    pub fn executable_build_options_mut(&mut self) -> &mut ExecutableBuildOptions {
        &mut self.executable_build_options
    }

    pub fn env_option_overrides(&self) -> Vec<(String, ScalarOption)> {
        self.env_option_overrides.clone()
    }

    pub fn set_env_option_overrides(&mut self, value: Vec<(String, ScalarOption)>) {
        self.env_option_overrides = value;
    }

    pub const fn num_replicas(&self) -> i64 {
        self.num_replicas
    }

    pub fn set_num_replicas(&mut self, value: i64) {
        self.num_replicas = value;
    }

    pub const fn num_partitions(&self) -> i64 {
        self.num_partitions
    }

    pub fn set_num_partitions(&mut self, value: i64) {
        self.num_partitions = value;
    }

    pub const fn profile_version(&self) -> i64 {
        self.profile_version
    }

    pub fn set_profile_version(&mut self, value: i64) {
        self.profile_version = value;
    }

    pub fn device_assignment(&self) -> Option<&DeviceAssignment> {
        self.device_assignment.as_ref()
    }

    pub fn set_device_assignment(&mut self, value: Option<DeviceAssignment>) {
        self.device_assignment = value;
    }

    pub fn getstate(&self) -> Vec<u8> {
        self.serialized.clone()
    }

    pub fn setstate(&mut self, serialized: Vec<u8>) {
        self.serialized = serialized;
    }

    pub fn serialize_as_string(&self) -> Vec<u8> {
        self.serialized.clone()
    }

    pub fn parse_from_string(serialized: Vec<u8>) -> Self {
        let mut options = Self::new();
        options.serialized = serialized;
        options
    }

    #[allow(non_snake_case)]
    pub fn SerializeAsString(&self) -> Vec<u8> {
        self.serialize_as_string()
    }

    #[allow(non_snake_case)]
    pub fn ParseFromString(serialized: Vec<u8>) -> Self {
        Self::parse_from_string(serialized)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DebugOptions {
    bools: BTreeMap<String, bool>,
    strings: BTreeMap<String, String>,
    ints: BTreeMap<String, i64>,
    autotune_cache_mode: AutotuneCacheMode,
}

impl Default for DebugOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl DebugOptions {
    pub fn new() -> Self {
        Self {
            bools: BTreeMap::new(),
            strings: BTreeMap::new(),
            ints: BTreeMap::new(),
            autotune_cache_mode: AutotuneCacheMode::UNSPECIFIED,
        }
    }

    fn bool_get(&self, name: &str) -> bool {
        self.bools.get(name).copied().unwrap_or(false)
    }

    fn bool_set(&mut self, name: &str, value: bool) {
        self.bools.insert(name.to_owned(), value);
    }

    fn string_get(&self, name: &str) -> String {
        self.strings.get(name).cloned().unwrap_or_default()
    }

    fn string_set(&mut self, name: &str, value: String) {
        self.strings.insert(name.to_owned(), value);
    }

    fn int_get(&self, name: &str) -> i64 {
        self.ints.get(name).copied().unwrap_or_default()
    }

    fn int_set(&mut self, name: &str, value: i64) {
        self.ints.insert(name.to_owned(), value);
    }
}

macro_rules! bool_property {
    ($get:ident, $set:ident, $name:literal) => {
        pub fn $get(&self) -> bool {
            self.bool_get($name)
        }
        pub fn $set(&mut self, value: bool) {
            self.bool_set($name, value);
        }
    };
}

macro_rules! string_property {
    ($get:ident, $set:ident, $name:literal) => {
        pub fn $get(&self) -> String {
            self.string_get($name)
        }
        pub fn $set(&mut self, value: impl Into<String>) {
            self.string_set($name, value.into());
        }
    };
}

macro_rules! int_property {
    ($get:ident, $set:ident, $name:literal) => {
        pub fn $get(&self) -> i64 {
            self.int_get($name)
        }
        pub fn $set(&mut self, value: i64) {
            self.int_set($name, value);
        }
    };
}

impl DebugOptions {
    int_property!(
        xla_backend_optimization_level,
        set_xla_backend_optimization_level,
        "xla_backend_optimization_level"
    );
    bool_property!(
        xla_cpu_enable_fast_math,
        set_xla_cpu_enable_fast_math,
        "xla_cpu_enable_fast_math"
    );
    bool_property!(
        xla_cpu_enable_xprof_traceme,
        set_xla_cpu_enable_xprof_traceme,
        "xla_cpu_enable_xprof_traceme"
    );
    bool_property!(
        xla_cpu_fast_math_honor_infs,
        set_xla_cpu_fast_math_honor_infs,
        "xla_cpu_fast_math_honor_infs"
    );
    bool_property!(
        xla_cpu_fast_math_honor_nans,
        set_xla_cpu_fast_math_honor_nans,
        "xla_cpu_fast_math_honor_nans"
    );
    bool_property!(
        xla_cpu_fast_math_honor_division,
        set_xla_cpu_fast_math_honor_division,
        "xla_cpu_fast_math_honor_division"
    );
    bool_property!(
        xla_cpu_fast_math_honor_functions,
        set_xla_cpu_fast_math_honor_functions,
        "xla_cpu_fast_math_honor_functions"
    );
    bool_property!(
        xla_detailed_logging,
        set_xla_detailed_logging,
        "xla_detailed_logging"
    );
    bool_property!(
        xla_enable_dumping,
        set_xla_enable_dumping,
        "xla_enable_dumping"
    );
    bool_property!(
        xla_gpu_enable_fast_min_max,
        set_xla_gpu_enable_fast_min_max,
        "xla_gpu_enable_fast_min_max"
    );
    string_property!(
        xla_gpu_dump_autotune_results_to,
        set_xla_gpu_dump_autotune_results_to,
        "xla_gpu_dump_autotune_results_to"
    );
    string_property!(
        xla_gpu_load_autotune_results_from,
        set_xla_gpu_load_autotune_results_from,
        "xla_gpu_load_autotune_results_from"
    );
    string_property!(
        xla_gpu_cuda_data_dir,
        set_xla_gpu_cuda_data_dir,
        "xla_gpu_cuda_data_dir"
    );
    bool_property!(
        xla_llvm_disable_expensive_passes,
        set_xla_llvm_disable_expensive_passes,
        "xla_llvm_disable_expensive_passes"
    );
    string_property!(
        xla_disable_hlo_passes,
        set_xla_disable_hlo_passes,
        "xla_disable_hlo_passes"
    );
    string_property!(
        xla_enable_hlo_passes_only,
        set_xla_enable_hlo_passes_only,
        "xla_enable_hlo_passes_only"
    );
    bool_property!(
        xla_test_all_input_layouts,
        set_xla_test_all_input_layouts,
        "xla_test_all_input_layouts"
    );
    int_property!(
        xla_force_host_platform_device_count,
        set_xla_force_host_platform_device_count,
        "xla_force_host_platform_device_count"
    );
    string_property!(xla_dump_to, set_xla_dump_to, "xla_dump_to");
    string_property!(
        xla_dump_hlo_module_re,
        set_xla_dump_hlo_module_re,
        "xla_dump_hlo_module_re"
    );
    string_property!(
        xla_dump_hlo_pass_re,
        set_xla_dump_hlo_pass_re,
        "xla_dump_hlo_pass_re"
    );
    bool_property!(
        xla_dump_hlo_as_text,
        set_xla_dump_hlo_as_text,
        "xla_dump_hlo_as_text"
    );
    bool_property!(
        xla_dump_hlo_as_proto,
        set_xla_dump_hlo_as_proto,
        "xla_dump_hlo_as_proto"
    );
    bool_property!(
        xla_dump_hlo_as_dot,
        set_xla_dump_hlo_as_dot,
        "xla_dump_hlo_as_dot"
    );
    bool_property!(
        xla_dump_hlo_as_url,
        set_xla_dump_hlo_as_url,
        "xla_dump_hlo_as_url"
    );
    bool_property!(
        xla_dump_hlo_as_html,
        set_xla_dump_hlo_as_html,
        "xla_dump_hlo_as_html"
    );
    bool_property!(
        xla_dump_fusion_visualization,
        set_xla_dump_fusion_visualization,
        "xla_dump_fusion_visualization"
    );
    bool_property!(
        xla_dump_hlo_snapshots,
        set_xla_dump_hlo_snapshots,
        "xla_dump_hlo_snapshots"
    );
    int_property!(
        xla_dump_max_hlo_modules,
        set_xla_dump_max_hlo_modules,
        "xla_dump_max_hlo_modules"
    );
    bool_property!(
        xla_dump_module_metadata,
        set_xla_dump_module_metadata,
        "xla_dump_module_metadata"
    );
    bool_property!(
        xla_dump_compress_protos,
        set_xla_dump_compress_protos,
        "xla_dump_compress_protos"
    );
    bool_property!(
        xla_dump_hlo_as_long_text,
        set_xla_dump_hlo_as_long_text,
        "xla_dump_hlo_as_long_text"
    );
    bool_property!(
        xla_dump_disable_metadata,
        set_xla_dump_disable_metadata,
        "xla_dump_disable_metadata"
    );
    string_property!(
        xla_dump_hlo_pipeline_re,
        set_xla_dump_hlo_pipeline_re,
        "xla_dump_hlo_pipeline_re"
    );
    string_property!(
        xla_gpu_kernel_cache_file,
        set_xla_gpu_kernel_cache_file,
        "xla_gpu_kernel_cache_file"
    );
    string_property!(
        xla_gpu_per_fusion_autotune_cache_dir,
        set_xla_gpu_per_fusion_autotune_cache_dir,
        "xla_gpu_per_fusion_autotune_cache_dir"
    );

    pub fn xla_gpu_experimental_autotune_cache_mode(&self) -> AutotuneCacheMode {
        self.autotune_cache_mode
    }

    pub fn set_xla_gpu_experimental_autotune_cache_mode(&mut self, value: AutotuneCacheMode) {
        self.autotune_cache_mode = value;
    }

    pub fn repr(&self) -> String {
        format!(
            "DebugOptions({:?}, {:?}, {:?})",
            self.bools, self.strings, self.ints
        )
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExecutableBuildOptions {
    fdo_profile: Vec<u8>,
    result_layout: Option<Vec<u8>>,
    num_replicas: i64,
    num_partitions: i64,
    debug_options: DebugOptions,
    device_assignment: Option<DeviceAssignment>,
    compilation_environments: Vec<u8>,
    optimization_level: i64,
    memory_fitting_level: i64,
    use_spmd_partitioning: bool,
    use_auto_spmd_partitioning: bool,
    auto_spmd_partitioning_mesh_shape: Vec<i64>,
    auto_spmd_partitioning_mesh_ids: Vec<i64>,
    allow_spmd_sharding_propagation_to_parameters: Vec<bool>,
    allow_spmd_sharding_propagation_to_output: Vec<bool>,
    use_shardy_partitioner: bool,
}

impl Default for ExecutableBuildOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl ExecutableBuildOptions {
    pub fn new() -> Self {
        Self {
            fdo_profile: Vec::new(),
            result_layout: None,
            num_replicas: 1,
            num_partitions: 1,
            debug_options: DebugOptions::new(),
            device_assignment: None,
            compilation_environments: Vec::new(),
            optimization_level: 0,
            memory_fitting_level: 0,
            use_spmd_partitioning: false,
            use_auto_spmd_partitioning: false,
            auto_spmd_partitioning_mesh_shape: Vec::new(),
            auto_spmd_partitioning_mesh_ids: Vec::new(),
            allow_spmd_sharding_propagation_to_parameters: Vec::new(),
            allow_spmd_sharding_propagation_to_output: Vec::new(),
            use_shardy_partitioner: false,
        }
    }

    pub fn fdo_profile(&self) -> Vec<u8> {
        self.fdo_profile.clone()
    }
    pub fn set_fdo_profile(&mut self, value: Vec<u8>) {
        self.fdo_profile = value;
    }
    pub fn result_layout(&self) -> Option<Vec<u8>> {
        self.result_layout.clone()
    }
    pub fn set_result_layout(&mut self, value: Option<Vec<u8>>) {
        self.result_layout = value;
    }
    pub const fn num_replicas(&self) -> i64 {
        self.num_replicas
    }
    pub fn set_num_replicas(&mut self, value: i64) -> &mut Self {
        self.num_replicas = value;
        self
    }
    pub const fn num_partitions(&self) -> i64 {
        self.num_partitions
    }
    pub fn set_num_partitions(&mut self, value: i64) -> &mut Self {
        self.num_partitions = value;
        self
    }
    pub fn debug_options(&self) -> &DebugOptions {
        &self.debug_options
    }
    pub fn debug_options_mut(&mut self) -> &mut DebugOptions {
        &mut self.debug_options
    }
    pub fn device_assignment(&self) -> Option<&DeviceAssignment> {
        self.device_assignment.as_ref()
    }
    pub fn set_device_assignment(&mut self, value: Option<DeviceAssignment>) -> &mut Self {
        self.device_assignment = value;
        self
    }
    pub fn compilation_environments_from_serialized_proto(&mut self, value: Vec<u8>) {
        self.compilation_environments = value;
    }
    pub const fn optimization_level(&self) -> i64 {
        self.optimization_level
    }
    pub fn set_optimization_level(&mut self, value: i64) {
        self.optimization_level = value;
    }
    pub const fn memory_fitting_level(&self) -> i64 {
        self.memory_fitting_level
    }
    pub fn set_memory_fitting_level(&mut self, value: i64) {
        self.memory_fitting_level = value;
    }
    pub const fn use_spmd_partitioning(&self) -> bool {
        self.use_spmd_partitioning
    }
    pub fn set_use_spmd_partitioning(&mut self, value: bool) {
        self.use_spmd_partitioning = value;
    }
    pub const fn use_auto_spmd_partitioning(&self) -> bool {
        self.use_auto_spmd_partitioning
    }
    pub fn set_use_auto_spmd_partitioning(&mut self, value: bool) {
        self.use_auto_spmd_partitioning = value;
    }
    pub fn auto_spmd_partitioning_mesh_shape(&self) -> Vec<i64> {
        self.auto_spmd_partitioning_mesh_shape.clone()
    }
    pub fn set_auto_spmd_partitioning_mesh_shape(&mut self, value: Vec<i64>) -> &mut Self {
        self.auto_spmd_partitioning_mesh_shape = value;
        self
    }
    pub fn auto_spmd_partitioning_mesh_ids(&self) -> Vec<i64> {
        self.auto_spmd_partitioning_mesh_ids.clone()
    }
    pub fn set_auto_spmd_partitioning_mesh_ids(&mut self, value: Vec<i64>) -> &mut Self {
        self.auto_spmd_partitioning_mesh_ids = value;
        self
    }
    pub fn allow_spmd_sharding_propagation_to_parameters(&self) -> Vec<bool> {
        self.allow_spmd_sharding_propagation_to_parameters.clone()
    }
    pub fn set_allow_spmd_sharding_propagation_to_parameters(&mut self, value: Vec<bool>) {
        self.allow_spmd_sharding_propagation_to_parameters = value;
    }
    pub fn allow_spmd_sharding_propagation_to_output(&self) -> Vec<bool> {
        self.allow_spmd_sharding_propagation_to_output.clone()
    }
    pub fn set_allow_spmd_sharding_propagation_to_output(&mut self, value: Vec<bool>) {
        self.allow_spmd_sharding_propagation_to_output = value;
    }
    pub const fn use_shardy_partitioner(&self) -> bool {
        self.use_shardy_partitioner
    }
    pub fn set_use_shardy_partitioner(&mut self, value: bool) {
        self.use_shardy_partitioner = value;
    }

    pub fn repr(&self) -> String {
        format!("ExecutableBuildOptions({self:?})")
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct DeviceState {
    id: i64,
    process_index: i64,
    platform: String,
    device_kind: String,
    local_hardware_id: Option<i64>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ClientState {
    platform: String,
    platform_version: String,
    runtime_type: String,
    process_index: i64,
    devices: Vec<DeviceState>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Client {
    state: Arc<ClientState>,
}

impl Client {
    pub fn new(platform: impl Into<String>, device_count: usize) -> Self {
        let platform = platform.into();
        let devices = (0..device_count)
            .map(|id| DeviceState {
                id: id as i64,
                process_index: 0,
                platform: platform.clone(),
                device_kind: platform.to_uppercase(),
                local_hardware_id: Some(id as i64),
            })
            .collect();
        Self {
            state: Arc::new(ClientState {
                platform,
                platform_version: "0".to_owned(),
                runtime_type: "rust".to_owned(),
                process_index: 0,
                devices,
            }),
        }
    }

    pub fn platform(&self) -> &str {
        &self.state.platform
    }
    pub fn raw_platform(&self) -> &str {
        &self.state.platform
    }
    pub fn platform_version(&self) -> &str {
        &self.state.platform_version
    }
    pub fn unsafe_client_pointer(&self) -> usize {
        Arc::as_ptr(&self.state) as usize
    }
    pub fn runtime_type(&self) -> &str {
        &self.state.runtime_type
    }
    pub fn is_c_api(&self) -> bool {
        true
    }
    pub fn device_count(&self) -> usize {
        self.state.devices.len()
    }
    pub fn local_device_count(&self) -> usize {
        self.device_count()
    }
    pub fn devices(&self) -> Vec<Device> {
        self.state
            .devices
            .iter()
            .cloned()
            .map(|s| Device {
                state: s,
                client: self.clone(),
            })
            .collect()
    }
    pub fn local_devices(&self) -> Vec<Device> {
        self.devices()
    }
    pub fn live_executables(&self) -> Vec<LoadedExecutable> {
        Vec::new()
    }
    pub fn live_arrays(&self) -> Vec<Array> {
        Vec::new()
    }
    pub fn live_buffers(&self) -> Vec<Array> {
        Vec::new()
    }
    pub fn get_all_devices(&self) -> Vec<Device> {
        self.devices()
    }
    pub fn device_from_local_hardware_id(&self, id: i64) -> ContractResult<Device> {
        self.state
            .devices
            .iter()
            .find(|d| d.local_hardware_id == Some(id))
            .cloned()
            .map(|state| Device {
                state,
                client: self.clone(),
            })
            .ok_or_else(|| {
                NativeBoundaryError::invalid(
                    "jaxlib._jax.Client.device_from_local_hardware_id",
                    "unknown local hardware id",
                )
            })
    }
    pub fn process_index(&self) -> i64 {
        self.state.process_index
    }
    pub fn host_id(&self) -> i64 {
        self.process_index()
    }
    pub fn task_id(&self) -> i64 {
        self.process_index()
    }
    pub fn compile(
        &self,
        _computation: &[u8],
        _devices: &DeviceList,
        _options: &CompileOptions,
    ) -> ContractResult<Executable> {
        unsupported("jaxlib._jax.Client.compile")
    }
    pub fn compile_and_load(
        &self,
        _computation: &[u8],
        _devices: &DeviceList,
        _options: &CompileOptions,
    ) -> ContractResult<LoadedExecutable> {
        unsupported("jaxlib._jax.Client.compile_and_load")
    }
    pub fn compile_ifrt_program(
        &self,
        _program: &super::ifrt_programs::Program,
        _options: &super::ifrt_programs::CompileOptions,
    ) -> ContractResult<LoadedExecutable> {
        unsupported("jaxlib._jax.Client.compile_ifrt_program")
    }
    pub fn compile_and_load_ifrt_program(
        &self,
        _program: &super::ifrt_programs::Program,
        _options: &super::ifrt_programs::CompileOptions,
    ) -> ContractResult<LoadedExecutable> {
        unsupported("jaxlib._jax.Client.compile_and_load_ifrt_program")
    }
    pub fn serialize_executable(&self, _executable: &LoadedExecutable) -> ContractResult<Vec<u8>> {
        unsupported("jaxlib._jax.Client.serialize_executable")
    }
    pub fn deserialize_executable(
        &self,
        _serialized: &[u8],
        _devices: &DeviceList,
        _options: Option<&CompileOptions>,
    ) -> ContractResult<LoadedExecutable> {
        unsupported("jaxlib._jax.Client.deserialize_executable")
    }
    pub fn heap_profile(&self) -> ContractResult<Vec<u8>> {
        unsupported("jaxlib._jax.Client.heap_profile")
    }
    pub fn defragment(&self) -> ContractResult<()> {
        unsupported("jaxlib._jax.Client.defragment")
    }
    pub fn dma_map(&self, _address: usize, _size: usize) -> ContractResult<()> {
        unsupported("jaxlib._jax.Client.dma_map")
    }
    pub fn dma_unmap(&self, _address: usize) -> ContractResult<()> {
        unsupported("jaxlib._jax.Client.dma_unmap")
    }
    pub fn get_default_layout(
        &self,
        _dtype: &str,
        _shard_shape: &[i64],
        _device: &Device,
    ) -> ContractResult<PjRtLayout> {
        unsupported("jaxlib._jax.Client.get_default_layout")
    }
    pub fn make_python_callback_from_host_send_and_recv(
        &self,
        _callback: usize,
        _operands: &[Vec<u8>],
        _results: &[Vec<u8>],
    ) -> ContractResult<usize> {
        unsupported("jaxlib._jax.Client.make_python_callback_from_host_send_and_recv")
    }
    pub fn create_hlo_output_callback(
        &self,
        _callback_id: i64,
        _num_operands: i64,
        _callback: usize,
    ) -> ContractResult<usize> {
        unsupported("jaxlib._jax.Client.create_hlo_output_callback")
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Device {
    state: DeviceState,
    client: Client,
}

impl Device {
    pub fn new(
        client: Client,
        id: i64,
        device_kind: impl Into<String>,
        local_hardware_id: Option<i64>,
    ) -> Self {
        let platform = client.platform().to_owned();
        Self {
            state: DeviceState {
                id,
                process_index: client.process_index(),
                platform,
                device_kind: device_kind.into(),
                local_hardware_id,
            },
            client,
        }
    }
    pub const fn id(&self) -> i64 {
        self.state.id
    }
    pub const fn process_index(&self) -> i64 {
        self.state.process_index
    }
    pub const fn host_id(&self) -> i64 {
        self.state.process_index
    }
    pub const fn task_id(&self) -> i64 {
        self.state.process_index
    }
    pub fn platform(&self) -> &str {
        &self.state.platform
    }
    pub fn device_kind(&self) -> &str {
        &self.state.device_kind
    }
    pub fn client(&self) -> Client {
        self.client.clone()
    }
    pub const fn local_hardware_id(&self) -> Option<i64> {
        self.state.local_hardware_id
    }
    pub fn memory(&self, kind: impl Into<String>) -> Memory {
        Memory::new(
            self.process_index(),
            self.platform(),
            kind,
            vec![self.clone()],
        )
    }
    pub fn default_memory(&self) -> Memory {
        self.memory("device")
    }
    pub fn addressable_memories(&self) -> Vec<Memory> {
        vec![self.default_memory()]
    }
    pub fn live_buffers(&self) -> Vec<Array> {
        Vec::new()
    }
    pub fn memory_stats(&self) -> Option<BTreeMap<String, i64>> {
        None
    }
    pub fn get_stream_for_external_ready_events(&self) -> ContractResult<i64> {
        unsupported("jaxlib._jax.Device.get_stream_for_external_ready_events")
    }
    pub fn poison_execution(&self, _launch_id: i64, _error: &str) -> ContractResult<bool> {
        unsupported("jaxlib._jax.Device.poison_execution")
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.platform(), self.id())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Memory {
    process_index: i64,
    platform: String,
    kind: String,
    devices: Vec<Device>,
}

impl Memory {
    pub fn new(
        process_index: i64,
        platform: impl Into<String>,
        kind: impl Into<String>,
        devices: Vec<Device>,
    ) -> Self {
        Self {
            process_index,
            platform: platform.into(),
            kind: kind.into(),
            devices,
        }
    }
    pub const fn process_index(&self) -> i64 {
        self.process_index
    }
    pub fn platform(&self) -> &str {
        &self.platform
    }
    pub fn kind(&self) -> &str {
        &self.kind
    }
    pub fn addressable_by_devices(&self) -> Vec<Device> {
        self.devices.clone()
    }
}

impl fmt::Display for Memory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} memory ({})", self.platform, self.kind)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeviceList(Vec<Device>);

impl DeviceList {
    pub fn new(devices: Vec<Device>) -> Self {
        Self(devices)
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn get(&self, index: usize) -> Option<&Device> {
        self.0.get(index)
    }
    pub fn iter(&self) -> impl Iterator<Item = &Device> {
        self.0.iter()
    }
    pub fn is_fully_addressable(&self) -> bool {
        self.0.iter().all(|d| d.process_index() == 0)
    }
    pub fn addressable_device_list(&self) -> Self {
        Self(
            self.0
                .iter()
                .filter(|d| d.process_index() == 0)
                .cloned()
                .collect(),
        )
    }
    pub fn process_indices(&self) -> std::collections::BTreeSet<i64> {
        self.0.iter().map(Device::process_index).collect()
    }
    pub fn default_memory_kind(&self) -> Option<String> {
        self.0.first().map(|d| d.default_memory().kind().to_owned())
    }
    pub fn memory_kinds(&self) -> Vec<String> {
        self.0
            .iter()
            .map(|d| d.default_memory().kind().to_owned())
            .collect()
    }
    pub fn device_kind(&self) -> String {
        self.0
            .first()
            .map(|d| d.device_kind().to_owned())
            .unwrap_or_default()
    }
}

impl fmt::Display for DeviceList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "({})",
            self.0
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeviceTopology {
    platform: String,
    platform_version: String,
    serialized: Vec<u8>,
}

impl DeviceTopology {
    pub fn new(platform: impl Into<String>, platform_version: impl Into<String>) -> Self {
        Self {
            platform: platform.into(),
            platform_version: platform_version.into(),
            serialized: Vec::new(),
        }
    }
    pub fn make_compile_only_devices(&self) -> Vec<Device> {
        Vec::new()
    }
    pub fn serialize(&self) -> Vec<u8> {
        if self.serialized.is_empty() {
            format!("{}:{}", self.platform, self.platform_version).into_bytes()
        } else {
            self.serialized.clone()
        }
    }
    pub fn deserialize(serialized: Vec<u8>) -> Self {
        Self {
            platform: String::new(),
            platform_version: String::new(),
            serialized,
        }
    }
    pub fn platform(&self) -> &str {
        &self.platform
    }
    pub fn platform_version(&self) -> &str {
        &self.platform_version
    }
    pub fn fingerprint(&self) -> i64 {
        self.serialize().iter().fold(0_i64, |hash, byte| {
            hash.wrapping_mul(31).wrapping_add(*byte as i64)
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct PjRtLayout {
    serialized: Vec<u8>,
}

impl PjRtLayout {
    pub fn new(serialized: Vec<u8>) -> Self {
        Self { serialized }
    }
    pub fn getstate(&self) -> Vec<u8> {
        self.serialized.clone()
    }
    pub fn setstate(&mut self, value: Vec<u8>) {
        self.serialized = value;
    }
    pub fn xla_layout(&self) -> &[u8] {
        &self.serialized
    }
}

impl fmt::Display for PjRtLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PjRtLayout({:?})", self.serialized)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CpuCollectives {
    initialized: bool,
}

impl CpuCollectives {
    pub fn new() -> Self {
        Self { initialized: false }
    }
    pub fn init(&mut self) -> ContractResult<()> {
        self.initialized = true;
        Ok(())
    }
    pub fn finalize(&mut self) -> ContractResult<()> {
        self.initialized = false;
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Sharding {
    marker: String,
}

impl Sharding {
    pub fn new() -> Self {
        Self {
            marker: "sharding".to_owned(),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NamedSharding {
    mesh: Vec<u8>,
    spec: Vec<u8>,
    memory_kind: Option<Vec<u8>>,
    logical_device_ids: Option<Vec<i64>>,
    internal_devices: DeviceList,
}

impl NamedSharding {
    pub fn new(
        mesh: Vec<u8>,
        spec: Vec<u8>,
        memory_kind: Option<Vec<u8>>,
        logical_device_ids: Option<Vec<i64>>,
        devices: DeviceList,
    ) -> Self {
        Self {
            mesh,
            spec,
            memory_kind,
            logical_device_ids,
            internal_devices: devices,
        }
    }
    pub fn mesh(&self) -> &[u8] {
        &self.mesh
    }
    pub fn spec(&self) -> &[u8] {
        &self.spec
    }
    pub fn memory_kind(&self) -> Option<&[u8]> {
        self.memory_kind.as_deref()
    }
    pub fn logical_device_ids(&self) -> Option<&[i64]> {
        self.logical_device_ids.as_deref()
    }
    pub fn internal_device_list(&self) -> &DeviceList {
        &self.internal_devices
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SingleDeviceSharding {
    device: Vec<u8>,
    memory_kind: Option<Vec<u8>>,
    internal_devices: DeviceList,
}

impl SingleDeviceSharding {
    pub fn new(
        device: Vec<u8>,
        memory_kind: Option<Vec<u8>>,
        internal_devices: DeviceList,
    ) -> Self {
        Self {
            device,
            memory_kind,
            internal_devices,
        }
    }
    pub fn device(&self) -> &[u8] {
        &self.device
    }
    pub fn memory_kind(&self) -> Option<&[u8]> {
        self.memory_kind.as_deref()
    }
    pub fn internal_device_list(&self) -> &DeviceList {
        &self.internal_devices
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GSPMDSharding {
    devices: DeviceList,
    hlo_sharding: Vec<u8>,
    memory_kind: Option<Vec<u8>>,
}

impl GSPMDSharding {
    pub fn new(devices: DeviceList, hlo_sharding: Vec<u8>, memory_kind: Option<Vec<u8>>) -> Self {
        Self {
            devices,
            hlo_sharding,
            memory_kind,
        }
    }
    pub fn devices(&self) -> &DeviceList {
        &self.devices
    }
    pub fn hlo_sharding(&self) -> &[u8] {
        &self.hlo_sharding
    }
    pub fn memory_kind(&self) -> Option<&[u8]> {
        self.memory_kind.as_deref()
    }
    pub fn internal_device_list(&self) -> &DeviceList {
        &self.devices
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CompiledMemoryStats {
    values: BTreeMap<String, i64>,
    serialized_buffer_assignment_proto: Vec<u8>,
}

impl CompiledMemoryStats {
    pub fn new() -> Self {
        Self::default()
    }
    fn get(&self, name: &str) -> i64 {
        self.values.get(name).copied().unwrap_or_default()
    }
    fn set(&mut self, name: &str, value: i64) {
        self.values.insert(name.to_owned(), value);
    }
    pub fn serialized_buffer_assignment_proto(&self) -> Vec<u8> {
        self.serialized_buffer_assignment_proto.clone()
    }
    pub fn set_serialized_buffer_assignment_proto(&mut self, value: Vec<u8>) {
        self.serialized_buffer_assignment_proto = value;
    }
    pub fn to_string(&self) -> String {
        format!("CompiledMemoryStats({:?})", self.values)
    }
}

macro_rules! stats_property {
    ($get:ident, $set:ident, $name:literal) => {
        pub fn $get(&self) -> i64 {
            self.get($name)
        }
        pub fn $set(&mut self, value: i64) {
            self.set($name, value);
        }
    };
}
impl CompiledMemoryStats {
    stats_property!(
        generated_code_size_in_bytes,
        set_generated_code_size_in_bytes,
        "generated_code_size_in_bytes"
    );
    stats_property!(
        argument_size_in_bytes,
        set_argument_size_in_bytes,
        "argument_size_in_bytes"
    );
    stats_property!(
        output_size_in_bytes,
        set_output_size_in_bytes,
        "output_size_in_bytes"
    );
    stats_property!(
        alias_size_in_bytes,
        set_alias_size_in_bytes,
        "alias_size_in_bytes"
    );
    stats_property!(
        temp_size_in_bytes,
        set_temp_size_in_bytes,
        "temp_size_in_bytes"
    );
    stats_property!(
        host_generated_code_size_in_bytes,
        set_host_generated_code_size_in_bytes,
        "host_generated_code_size_in_bytes"
    );
    stats_property!(
        host_argument_size_in_bytes,
        set_host_argument_size_in_bytes,
        "host_argument_size_in_bytes"
    );
    stats_property!(
        host_output_size_in_bytes,
        set_host_output_size_in_bytes,
        "host_output_size_in_bytes"
    );
    stats_property!(
        host_alias_size_in_bytes,
        set_host_alias_size_in_bytes,
        "host_alias_size_in_bytes"
    );
    stats_property!(
        host_temp_size_in_bytes,
        set_host_temp_size_in_bytes,
        "host_temp_size_in_bytes"
    );
    stats_property!(
        peak_memory_in_bytes,
        set_peak_memory_in_bytes,
        "peak_memory_in_bytes"
    );
    stats_property!(
        total_allocation_bytes,
        set_total_allocation_bytes,
        "total_allocation_bytes"
    );
    stats_property!(
        indefinite_allocations,
        set_indefinite_allocations,
        "indefinite_allocations"
    );
    stats_property!(
        peak_unpadded_heap_bytes,
        set_peak_unpadded_heap_bytes,
        "peak_unpadded_heap_bytes"
    );
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LoadedExecutable {
    client: Client,
    raw_ptr: usize,
}

impl LoadedExecutable {
    pub fn from_native(client: Client, raw_ptr: usize) -> Self {
        Self { client, raw_ptr }
    }
    pub fn client(&self) -> Client {
        self.client.clone()
    }
    pub fn local_devices(&self) -> Vec<Device> {
        self.client.local_devices()
    }
    pub fn get_hlo_text(&self) -> ContractResult<String> {
        unsupported("jaxlib._jax.LoadedExecutable.get_hlo_text")
    }
    pub fn serialize(&self) -> ContractResult<Vec<u8>> {
        unsupported("jaxlib._jax.LoadedExecutable.serialize")
    }
    pub fn get_executable_version(&self) -> ContractResult<Vec<u8>> {
        unsupported("jaxlib._jax.LoadedExecutable.get_executable_version")
    }
    pub fn size_of_generated_code_in_bytes(&self) -> ContractResult<i64> {
        unsupported("jaxlib._jax.LoadedExecutable.size_of_generated_code_in_bytes")
    }
    pub fn get_compiled_memory_stats(&self) -> ContractResult<CompiledMemoryStats> {
        unsupported("jaxlib._jax.LoadedExecutable.get_compiled_memory_stats")
    }
    pub fn execute_sharded(
        &self,
        _arguments: &[Array],
        _with_tokens: bool,
        _launch_id: Option<i64>,
    ) -> ContractResult<ExecuteResults> {
        unsupported("jaxlib._jax.LoadedExecutable.execute_sharded")
    }
    pub fn hlo_modules(&self) -> ContractResult<Vec<Vec<u8>>> {
        unsupported("jaxlib._jax.LoadedExecutable.hlo_modules")
    }
    pub fn get_output_memory_kinds(&self) -> ContractResult<Vec<Vec<String>>> {
        unsupported("jaxlib._jax.LoadedExecutable.get_output_memory_kinds")
    }
    pub fn get_output_shardings(&self) -> ContractResult<Option<Vec<Vec<u8>>>> {
        unsupported("jaxlib._jax.LoadedExecutable.get_output_shardings")
    }
    pub fn get_parameter_layouts(&self) -> ContractResult<Vec<PjRtLayout>> {
        unsupported("jaxlib._jax.LoadedExecutable.get_parameter_layouts")
    }
    pub fn get_output_layouts(&self) -> ContractResult<Vec<PjRtLayout>> {
        unsupported("jaxlib._jax.LoadedExecutable.get_output_layouts")
    }
    pub fn get_parameter_shardings(&self) -> ContractResult<Option<Vec<Vec<u8>>>> {
        unsupported("jaxlib._jax.LoadedExecutable.get_parameter_shardings")
    }
    pub fn keep_alive(&self, _value: usize) -> ContractResult<()> {
        unsupported("jaxlib._jax.LoadedExecutable.keep_alive")
    }
    pub fn cost_analysis(&self) -> ContractResult<BTreeMap<String, ScalarOption>> {
        unsupported("jaxlib._jax.LoadedExecutable.cost_analysis")
    }
    pub fn unsafe_executable_pointer(&self) -> usize {
        self.raw_ptr
    }
    pub fn fingerprint(&self) -> usize {
        self.raw_ptr
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Executable {
    descriptor: Vec<u8>,
}

impl Executable {
    pub fn new(descriptor: Vec<u8>) -> Self {
        Self { descriptor }
    }
    pub fn hlo_modules(&self) -> ContractResult<Vec<Vec<u8>>> {
        unsupported("jaxlib._jax.Executable.hlo_modules")
    }
    pub fn get_output_memory_kinds(&self) -> ContractResult<Vec<Vec<String>>> {
        unsupported("jaxlib._jax.Executable.get_output_memory_kinds")
    }
    pub fn get_output_shardings(&self) -> ContractResult<Option<Vec<Vec<u8>>>> {
        unsupported("jaxlib._jax.Executable.get_output_shardings")
    }
    pub fn get_parameter_layouts(&self) -> ContractResult<Vec<PjRtLayout>> {
        unsupported("jaxlib._jax.Executable.get_parameter_layouts")
    }
    pub fn get_output_layouts(&self) -> ContractResult<Vec<PjRtLayout>> {
        unsupported("jaxlib._jax.Executable.get_output_layouts")
    }
    pub fn get_parameter_shardings(&self) -> ContractResult<Option<Vec<Vec<u8>>>> {
        unsupported("jaxlib._jax.Executable.get_parameter_shardings")
    }
    pub fn get_compiled_memory_stats(&self) -> ContractResult<CompiledMemoryStats> {
        unsupported("jaxlib._jax.Executable.get_compiled_memory_stats")
    }
    pub fn serialize(&self) -> ContractResult<Vec<u8>> {
        if self.descriptor.is_empty() {
            unsupported("jaxlib._jax.Executable.serialize")
        } else {
            Ok(self.descriptor.clone())
        }
    }
    pub fn cost_analysis(&self) -> ContractResult<BTreeMap<String, ScalarOption>> {
        unsupported("jaxlib._jax.Executable.cost_analysis")
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ExecuteResults {
    values: Vec<Vec<Array>>,
}
impl ExecuteResults {
    pub fn new(values: Vec<Vec<Array>>) -> Self {
        Self { values }
    }
    pub fn len(&self) -> usize {
        self.values.len()
    }
    pub fn disassemble_into_single_device_arrays(&self) -> Vec<Vec<Array>> {
        self.values.clone()
    }
    pub fn disassemble_prefix_into_single_device_arrays(&self, prefix: usize) -> Vec<Vec<Array>> {
        self.values.iter().take(prefix).cloned().collect()
    }
    pub fn consume_with_handlers(&self, _strict: bool) -> ContractResult<Vec<Array>> {
        unsupported("jaxlib._jax.ExecuteResults.consume_with_handlers")
    }
    pub fn consume_token(&self) -> ContractResult<ShardedToken> {
        unsupported("jaxlib._jax.ExecuteResults.consume_token")
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Token;
impl Token {
    pub fn block_until_ready(&self) -> ContractResult<()> {
        unsupported("jaxlib._jax.Token.block_until_ready")
    }
}
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ShardedToken {
    tokens: Vec<Token>,
}
impl ShardedToken {
    pub fn new(tokens: Vec<Token>) -> Self {
        Self { tokens }
    }
    pub fn block_until_ready(&self) -> ContractResult<()> {
        unsupported("jaxlib._jax.ShardedToken.block_until_ready")
    }
    pub fn get_token(&self, index: usize) -> Option<&Token> {
        self.tokens.get(index)
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ResultHandler {
    committed: bool,
}
impl ResultHandler {
    pub fn new(committed: bool) -> Self {
        Self { committed }
    }
    pub fn call(&self, _value: &[Array]) -> ContractResult<Array> {
        unsupported("jaxlib._jax.ResultHandler.__call__")
    }
    pub fn wrap(&self, _callback_token: usize) -> ContractResult<Self> {
        unsupported("jaxlib._jax.ResultHandler.wrap")
    }
    pub fn pre_wrap(&self, _callback_token: usize) -> ContractResult<Self> {
        unsupported("jaxlib._jax.ResultHandler.pre_wrap")
    }
    pub const fn committed(&self) -> bool {
        self.committed
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RawBuffer {
    ptr: usize,
}
impl RawBuffer {
    pub const fn new(ptr: usize) -> Self {
        Self { ptr }
    }
    pub const fn ptr(&self) -> usize {
        self.ptr
    }
}
impl fmt::Display for RawBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RawBuffer({:#x})", self.ptr)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PjitFunctionCache {
    capacity: usize,
    size: usize,
}
impl PjitFunctionCache {
    pub fn new(capacity: usize) -> Self {
        Self { capacity, size: 0 }
    }
    pub const fn size(&self) -> usize {
        self.size
    }
    pub const fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn clear(&mut self) {
        self.size = 0;
    }
    pub fn clear_all() {}
    pub fn getstate(&self) -> (usize, usize) {
        (self.capacity, self.size)
    }
    pub fn setstate(&mut self, state: (usize, usize)) {
        self.capacity = state.0;
        self.size = state.1.min(self.capacity);
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PjitFunction {
    function_name: String,
    cache_size: usize,
}
impl PjitFunction {
    pub fn new(function_name: impl Into<String>) -> Self {
        Self {
            function_name: function_name.into(),
            cache_size: 0,
        }
    }
    pub fn function_name(&self) -> &str {
        &self.function_name
    }
    pub fn cache_size(&self) -> usize {
        self.cache_size
    }
    pub fn clear_cache(&mut self) {
        self.cache_size = 0;
    }
    pub fn call(&self, _args: &[Array]) -> ContractResult<Vec<Array>> {
        unsupported("jaxlib._jax.PjitFunction.__call__")
    }
    pub fn cache_miss(&self) -> ContractResult<()> {
        unsupported("jaxlib._jax.PjitFunction._cache_miss")
    }
    pub fn getstate(&self) -> String {
        self.function_name.clone()
    }
    pub fn setstate(&mut self, state: impl Into<String>) {
        self.function_name = state.into();
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Frame {
    file_name: String,
    function_name: String,
    function_start_line: i64,
    line_num: i64,
}
impl Frame {
    pub fn new(
        file_name: impl Into<String>,
        function_name: impl Into<String>,
        function_start_line: i64,
        line_num: i64,
    ) -> Self {
        Self {
            file_name: file_name.into(),
            function_name: function_name.into(),
            function_start_line,
            line_num,
        }
    }
    pub fn file_name(&self) -> &str {
        &self.file_name
    }
    pub fn function_name(&self) -> &str {
        &self.function_name
    }
    pub const fn function_start_line(&self) -> i64 {
        self.function_start_line
    }
    pub const fn line_num(&self) -> i64 {
        self.line_num
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Traceback {
    frames: Vec<Frame>,
}
impl Traceback {
    pub fn new(frames: Vec<Frame>) -> Self {
        Self { frames }
    }
    pub fn get_traceback() -> Option<Self> {
        None
    }
    pub fn frames(&self) -> Vec<Frame> {
        self.frames.clone()
    }
    pub fn raw_frames(&self) -> Vec<Frame> {
        self.frames.clone()
    }
    pub fn as_python_traceback(&self) -> ContractResult<()> {
        unsupported("jaxlib._jax.Traceback.as_python_traceback")
    }
    pub fn traceback_from_frames(frames: Vec<Frame>) -> Self {
        Self::new(frames)
    }
    pub fn code_addr2line(_code: usize, _lasti: i64) -> ContractResult<i64> {
        unsupported("jaxlib._jax.Traceback.code_addr2line")
    }
    pub fn code_addr2location(_code: usize, _lasti: i64) -> ContractResult<(i64, i64, i64, i64)> {
        unsupported("jaxlib._jax.Traceback.code_addr2location")
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TracebackScope {
    previous: bool,
}
impl TracebackScope {
    pub fn new() -> Self {
        Self {
            previous: tracebacks_enabled(),
        }
    }
    pub fn enter(&self) -> &Self {
        self
    }
    pub fn exit(&self) {
        set_tracebacks_enabled(self.previous);
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TransferConnection;
impl TransferConnection {
    pub fn testonly_inject_failure(&self) -> ContractResult<()> {
        unsupported("jaxlib._jax.TransferConnection._testonly_inject_failure")
    }
    pub fn poison_connection(&self) -> ContractResult<()> {
        unsupported("jaxlib._jax.TransferConnection._poison_connection")
    }
    pub fn pull_flat(
        &self,
        _uuid: i64,
        _backend: &Client,
        _avals: &[Vec<u8>],
    ) -> ContractResult<Vec<Array>> {
        unsupported("jaxlib._jax.TransferConnection._pull_flat")
    }
    pub fn pull_into_flat(
        &self,
        _uuid: i64,
        _dests: &[Array],
        _slices: &[String],
    ) -> ContractResult<Vec<Token>> {
        unsupported("jaxlib._jax.TransferConnection._pull_into_flat")
    }
}
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TransferServer;
impl TransferServer {
    pub fn address(&self) -> ContractResult<String> {
        unsupported("jaxlib._jax.TransferServer.address")
    }
    pub fn await_pull_flat(&self, _uuid: i64, _inputs: &[Array]) -> ContractResult<()> {
        unsupported("jaxlib._jax.TransferServer._await_pull_flat")
    }
    pub fn reset_rendevous_table(&self) -> ContractResult<()> {
        unsupported("jaxlib._jax.TransferServer._reset_rendevous_table")
    }
    pub fn connect(&self, _address: &str) -> ContractResult<TransferConnection> {
        unsupported("jaxlib._jax.TransferServer.connect")
    }
}
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TransferServerInterfaceFactory;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PreemptionSyncManager;
impl PreemptionSyncManager {
    pub fn initialize(&self, _client: &DistributedRuntimeClient) -> ContractResult<()> {
        unsupported("jaxlib._jax.PreemptionSyncManager.initialize")
    }
    pub fn reached_sync_point(&self, _point: i64) -> ContractResult<bool> {
        unsupported("jaxlib._jax.PreemptionSyncManager.reached_sync_point")
    }
    pub fn shutdown(&self) -> ContractResult<()> {
        unsupported("jaxlib._jax.PreemptionSyncManager.shutdown")
    }
}
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DistributedRuntimeService;
impl DistributedRuntimeService {
    pub fn shutdown(&self) -> ContractResult<()> {
        unsupported("jaxlib._jax.DistributedRuntimeService.shutdown")
    }
}
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DistributedRuntimeClient;
impl DistributedRuntimeClient {
    pub fn connect(&self) -> ContractResult<()> {
        unsupported("jaxlib._jax.DistributedRuntimeClient.connect")
    }
    pub fn shutdown(&self) -> ContractResult<()> {
        unsupported("jaxlib._jax.DistributedRuntimeClient.shutdown")
    }
    pub fn blocking_key_value_get(&self, _key: &str, _timeout: i64) -> ContractResult<String> {
        unsupported("jaxlib._jax.DistributedRuntimeClient.blocking_key_value_get")
    }
    pub fn blocking_key_value_get_bytes(
        &self,
        _key: &str,
        _timeout: i64,
    ) -> ContractResult<Vec<u8>> {
        unsupported("jaxlib._jax.DistributedRuntimeClient.blocking_key_value_get_bytes")
    }
    pub fn key_value_try_get(&self, _key: &str) -> ContractResult<String> {
        unsupported("jaxlib._jax.DistributedRuntimeClient.key_value_try_get")
    }
    pub fn key_value_try_get_bytes(&self, _key: &str) -> ContractResult<Vec<u8>> {
        unsupported("jaxlib._jax.DistributedRuntimeClient.key_value_try_get_bytes")
    }
    pub fn key_value_increment(&self, _key: &str, _increment: i64) -> ContractResult<i64> {
        unsupported("jaxlib._jax.DistributedRuntimeClient.key_value_increment")
    }
    pub fn wait_at_barrier(
        &self,
        _barrier: &str,
        _timeout: i64,
        _processes: Option<&[i64]>,
    ) -> ContractResult<()> {
        unsupported("jaxlib._jax.DistributedRuntimeClient.wait_at_barrier")
    }
    pub fn get_live_nodes(&self, _processes: &[i64]) -> ContractResult<BTreeMap<i64, i64>> {
        unsupported("jaxlib._jax.DistributedRuntimeClient.get_live_nodes")
    }
    pub fn key_value_set(&self, _key: &str, _value: &str, _overwrite: bool) -> ContractResult<()> {
        unsupported("jaxlib._jax.DistributedRuntimeClient.key_value_set")
    }
    pub fn key_value_set_bytes(
        &self,
        _key: &str,
        _value: &[u8],
        _overwrite: bool,
    ) -> ContractResult<()> {
        unsupported("jaxlib._jax.DistributedRuntimeClient.key_value_set_bytes")
    }
    pub fn key_value_dir_get(&self, _key: &str) -> ContractResult<Vec<(String, String)>> {
        unsupported("jaxlib._jax.DistributedRuntimeClient.key_value_dir_get")
    }
    pub fn key_value_dir_get_bytes(&self, _key: &str) -> ContractResult<Vec<(String, Vec<u8>)>> {
        unsupported("jaxlib._jax.DistributedRuntimeClient.key_value_dir_get_bytes")
    }
    pub fn key_value_delete(&self, _key: &str) -> ContractResult<()> {
        unsupported("jaxlib._jax.DistributedRuntimeClient.key_value_delete")
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompileOnlyPyClient {
    client: Client,
}
impl CompileOnlyPyClient {
    pub fn new(client: Client) -> Self {
        Self { client }
    }
    pub fn client(&self) -> Client {
        self.client.clone()
    }
    pub fn compile(
        &self,
        computation: &[u8],
        devices: &DeviceList,
        options: &CompileOptions,
    ) -> ContractResult<Executable> {
        self.client.compile(computation, devices, options)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArrayMeta;
impl ArrayMeta {
    pub fn instancecheck(&self, value: Option<&Array>) -> bool {
        value.is_some()
    }
}

static STREAM_ID: AtomicI64 = AtomicI64::new(0);
static TRACEBACKS_ENABLED: AtomicBool = AtomicBool::new(false);
static EXCLUDED_PATHS: OnceLock<Mutex<Vec<String>>> = OnceLock::new();

pub fn hlo_module_cost_analysis(
    _client: &Client,
    _module: &[u8],
) -> ContractResult<BTreeMap<String, ScalarOption>> {
    unsupported("jaxlib._jax.hlo_module_cost_analysis")
}
pub fn _make_error_array(_client: &Client, _aval: usize, _message: &str) -> ContractResult<Array> {
    unsupported("jaxlib._jax._make_error_array")
}
pub fn make_gloo_tcp_collectives(
    _client: &DistributedRuntimeClient,
    _hostname: Option<&str>,
    _interface: Option<&str>,
) -> ContractResult<CpuCollectives> {
    Ok(CpuCollectives::new())
}
pub fn make_mpi_collectives() -> ContractResult<CpuCollectives> {
    Ok(CpuCollectives::new())
}
pub fn get_tfrt_cpu_client(
    _asynchronous: bool,
    _distributed: Option<&DistributedRuntimeClient>,
    _node_id: i64,
    _num_nodes: i64,
    _collectives: Option<&CpuCollectives>,
    _num_devices: Option<usize>,
    _transfer: Option<&TransferServerInterfaceFactory>,
) -> ContractResult<Client> {
    unsupported("jaxlib._jax.get_tfrt_cpu_client")
}
pub fn pjrt_plugin_loaded(_platform: &str) -> bool {
    false
}
pub fn load_pjrt_plugin(
    _platform: &str,
    _library_path: Option<&str>,
    _c_api: Option<usize>,
) -> ContractResult<usize> {
    unsupported("jaxlib._jax.load_pjrt_plugin")
}
pub fn get_pjrt_plugin(_platform: &str) -> ContractResult<usize> {
    unsupported("jaxlib._jax.get_pjrt_plugin")
}
pub fn pjrt_plugin_initialized(_platform: &str) -> bool {
    false
}
pub fn initialize_pjrt_plugin(_platform: &str) -> ContractResult<()> {
    unsupported("jaxlib._jax.initialize_pjrt_plugin")
}
pub fn get_c_api_client(
    _platform: &str,
    _options: &BTreeMap<String, ScalarOption>,
    _distributed: Option<&DistributedRuntimeClient>,
    _transfer: Option<&TransferServerInterfaceFactory>,
    _force_cross_host: bool,
    _sort: bool,
) -> ContractResult<Client> {
    unsupported("jaxlib._jax.get_c_api_client")
}
pub fn get_default_c_api_topology(
    _platform: &str,
    _platform_version: &str,
    _options: &BTreeMap<String, ScalarOption>,
) -> ContractResult<DeviceTopology> {
    unsupported("jaxlib._jax.get_default_c_api_topology")
}
pub fn get_c_api_topology(
    _c_api: usize,
    _platform: &str,
    _options: &BTreeMap<String, ScalarOption>,
) -> ContractResult<DeviceTopology> {
    unsupported("jaxlib._jax.get_c_api_topology")
}
pub fn get_topology_for_devices(devices: &[Device]) -> ContractResult<DeviceTopology> {
    Ok(DeviceTopology::new(
        devices.first().map(Device::platform).unwrap_or(""),
        "0",
    ))
}
pub fn set_tracer_class(_value: usize) -> ContractResult<()> {
    unsupported("jaxlib._jax.set_tracer_class")
}
pub fn batched_copy_array_to_devices_with_sharding(
    _arrays: &[Array],
    _devices: &[DeviceList],
    _shardings: &[usize],
    _copy: &[ArrayCopySemantics],
) -> ContractResult<Vec<Array>> {
    unsupported("jaxlib._jax.batched_copy_array_to_devices_with_sharding")
}
pub fn array_result_handler(_aval: &[u8], _sharding: &[u8], committed: bool) -> ResultHandler {
    ResultHandler::new(committed)
}
pub fn set_pspec_unconstrained(_value: usize) -> ContractResult<()> {
    unsupported("jaxlib._jax.set_pspec_unconstrained")
}
pub fn canonicalize_partition(partition: Option<usize>) -> Option<usize> {
    partition
}
pub fn canonicalize_partitions(partitions: &[Option<usize>]) -> Vec<Option<usize>> {
    partitions.to_vec()
}
pub fn get_execution_stream_id() -> i64 {
    STREAM_ID.load(Ordering::Relaxed)
}
pub fn set_execution_stream_id(value: i64) {
    STREAM_ID.store(value, Ordering::Relaxed);
}
pub fn buffer_to_dlpack_managed_tensor(
    _buffer: usize,
    _stream: Option<i64>,
    _max_version: Option<(i32, i32)>,
    _copied: bool,
) -> ContractResult<Vec<u8>> {
    unsupported("jaxlib._jax.buffer_to_dlpack_managed_tensor")
}
pub fn dlpack_managed_tensor_to_buffer(
    _dlpack: &[u8],
    _device: &Device,
    _stream: Option<i64>,
    _copy: Option<bool>,
    _dl_device_type: Option<i32>,
    _layout: Option<&[u8]>,
) -> ContractResult<ArrayImpl> {
    unsupported("jaxlib._jax.dlpack_managed_tensor_to_buffer")
}
pub fn cuda_array_interface_to_buffer(
    _cai: &BTreeMap<String, ScalarOption>,
    _backend: Option<&Client>,
    _device_id: Option<i64>,
) -> ContractResult<usize> {
    unsupported("jaxlib._jax.cuda_array_interface_to_buffer")
}
pub fn add_exclude_path(path: impl Into<String>) {
    EXCLUDED_PATHS
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .unwrap()
        .push(path.into());
}
pub fn set_send_traceback_to_runtime_global(_mode: RuntimeTracebackMode) -> ContractResult<()> {
    unsupported("jaxlib._jax.set_send_traceback_to_runtime_global")
}
pub fn set_send_traceback_to_runtime_thread_local(
    _mode: Option<RuntimeTracebackMode>,
) -> ContractResult<()> {
    unsupported("jaxlib._jax.set_send_traceback_to_runtime_thread_local")
}
pub fn tracebacks_enabled() -> bool {
    TRACEBACKS_ENABLED.load(Ordering::Relaxed)
}
pub fn set_tracebacks_enabled(value: bool) {
    TRACEBACKS_ENABLED.store(value, Ordering::Relaxed);
}
pub fn shard_args(
    _shardings: &[usize],
    _layouts: &[usize],
    _copy: &[ArrayCopySemantics],
    _args: &[Array],
    _fallback: Option<usize>,
) -> ContractResult<Vec<Array>> {
    unsupported("jaxlib._jax.shard_args")
}
pub fn pjit(
    _function_name: &str,
    _fun: Option<usize>,
    _cache_miss: usize,
    _static_argnums: &[i64],
    _static_argnames: &[String],
    _global_cache_key: usize,
    _cache: Option<&PjitFunctionCache>,
) -> ContractResult<PjitFunction> {
    unsupported("jaxlib._jax.pjit")
}
pub fn encode_inspect_sharding_callback(_callback: usize) -> ContractResult<Vec<u8>> {
    unsupported("jaxlib._jax.encode_inspect_sharding_callback")
}
pub fn register_custom_call_partitioner(
    _name: &str,
    _prop: usize,
    _partition: usize,
    _infer: usize,
    _replicated: bool,
    _c_api: Option<usize>,
) -> ContractResult<()> {
    unsupported("jaxlib._jax.register_custom_call_partitioner")
}
pub fn register_custom_call_as_batch_partitionable(
    _name: &str,
    _c_api: Option<usize>,
) -> ContractResult<()> {
    unsupported("jaxlib._jax.register_custom_call_as_batch_partitionable")
}
pub fn register_custom_call_target(
    _fn_name: &str,
    _fn: usize,
    _platform: &str,
    _api_version: i64,
    _traits: i64,
) -> ContractResult<()> {
    unsupported("jaxlib._jax.register_custom_call_target")
}
pub fn custom_call_targets(_platform: &str) -> BTreeMap<String, usize> {
    BTreeMap::new()
}
pub fn register_custom_type(_type_name: &str, _type_id: usize) -> ContractResult<()> {
    unsupported("jaxlib._jax.register_custom_type")
}
pub fn make_transfer_server_interface_factory(
    _transfer_size: i64,
    _timeout: i64,
    _distributed: Option<&DistributedRuntimeClient>,
    _socket_address: &str,
    _transport_addresses: &[String],
) -> ContractResult<TransferServerInterfaceFactory> {
    unsupported("jaxlib._jax.make_transfer_server_interface_factory")
}
pub fn start_transfer_server(
    _client: &Client,
    _address: &str,
    _transport_addresses: &[String],
    _max_copies: i64,
    _transfer_size: i64,
    _supports_pinned: bool,
    _use_raw_buffers: bool,
) -> ContractResult<TransferServer> {
    unsupported("jaxlib._jax.start_transfer_server")
}
pub fn make_preemption_sync_manager() -> PreemptionSyncManager {
    PreemptionSyncManager
}
pub fn create_preemption_sync_manager() -> PreemptionSyncManager {
    PreemptionSyncManager
}
pub fn get_distributed_runtime_service(
    _address: &str,
    _num_nodes: i64,
) -> ContractResult<DistributedRuntimeService> {
    unsupported("jaxlib._jax.get_distributed_runtime_service")
}
pub fn get_distributed_runtime_client(
    _address: &str,
    _node_id: i64,
) -> ContractResult<DistributedRuntimeClient> {
    unsupported("jaxlib._jax.get_distributed_runtime_client")
}
pub fn collect_garbage() {}
pub fn is_optimized_build() -> bool {
    cfg!(not(debug_assertions))
}
pub fn json_to_pprof_profile(_json: &str) -> ContractResult<Vec<u8>> {
    unsupported("jaxlib._jax.json_to_pprof_profile")
}
pub fn pprof_profile_to_json(_profile: &[u8]) -> ContractResult<String> {
    unsupported("jaxlib._jax.pprof_profile_to_json")
}
pub fn is_asan() -> bool {
    cfg!(jax_sanitizer = "address")
}
pub fn is_msan() -> bool {
    cfg!(jax_sanitizer = "memory")
}
pub fn is_tsan() -> bool {
    cfg!(jax_sanitizer = "thread")
}
pub fn is_sanitized() -> bool {
    is_asan() || is_msan() || is_tsan()
}
pub fn batched_device_put(
    _aval: &[u8],
    _sharding: &[u8],
    _xs: &[Array],
    _devices: &[Device],
    _committed: bool,
    _force_copy: bool,
    _host_buffer_semantics: HostBufferSemantics,
    _enable_x64: Option<bool>,
) -> ContractResult<Array> {
    unsupported("jaxlib._jax.batched_device_put")
}
pub fn reorder_shards(
    _x: &Array,
    _dst_sharding: &[u8],
    _copy: ArrayCopySemantics,
) -> ContractResult<Array> {
    unsupported("jaxlib._jax.reorder_shards")
}
pub fn batched_block_until_ready(_values: &[usize]) -> ContractResult<()> {
    unsupported("jaxlib._jax.batched_block_until_ready")
}
pub fn batched_copy_to_host_async(_arrays: &[Array]) -> ContractResult<()> {
    unsupported("jaxlib._jax.batched_copy_to_host_async")
}
pub fn check_and_canonicalize_memory_kind(
    memory_kind: Option<String>,
    device_list: &DeviceList,
) -> Option<String> {
    memory_kind.or_else(|| device_list.default_memory_kind())
}
pub fn get_internal_device_put_info() -> BTreeMap<String, i64> {
    BTreeMap::new()
}
pub fn set_typed_int_type(_value: usize) -> ContractResult<()> {
    unsupported("jaxlib._jax.set_typed_int_type")
}
pub fn set_typed_float_type(_value: usize) -> ContractResult<()> {
    unsupported("jaxlib._jax.set_typed_float_type")
}
pub fn set_typed_complex_type(_value: usize) -> ContractResult<()> {
    unsupported("jaxlib._jax.set_typed_complex_type")
}
pub fn set_typed_ndarray_type(_value: usize) -> ContractResult<()> {
    unsupported("jaxlib._jax.set_typed_ndarray_type")
}
pub fn set_invalid_input_exception(_value: usize) -> ContractResult<()> {
    unsupported("jaxlib._jax.set_invalid_input_exception")
}
pub fn set_valid_dtypes(_value: usize) -> ContractResult<()> {
    unsupported("jaxlib._jax.set_valid_dtypes")
}
pub fn register_canonicalize_value_handler(
    _type: usize,
    _handler: Option<usize>,
) -> ContractResult<()> {
    unsupported("jaxlib._jax.register_canonicalize_value_handler")
}
pub fn canonicalize_value(value: usize) -> usize {
    value
}
pub fn approx_top_k_reduction_output_size(
    _input_size: i64,
    _rank: i64,
    _top_k: i64,
    _recall_target: f64,
    _aggregate_to_topk: bool,
    _input_size_override: i64,
) -> ContractResult<(i64, i64)> {
    unsupported("jaxlib._jax.approx_top_k_reduction_output_size")
}
pub const DLPACK_VERSION: (i32, i32) = (1, 0);
pub const DL_PACK_VERSION: (i32, i32) = DLPACK_VERSION;
pub const XLA_VERSION_NUMBER: i64 = 0;
#[allow(non_upper_case_globals)]
pub const dlpack_version: (i32, i32) = DLPACK_VERSION;
#[allow(non_upper_case_globals)]
pub const xla_version_number: i64 = XLA_VERSION_NUMBER;

pub fn set_invalid_input_exception_type(value: usize) -> ContractResult<()> {
    set_invalid_input_exception(value)
}
