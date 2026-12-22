//! Frontend contract for the generated `jaxlib._sdy_mpmd` extension.
//!
//! The MPMD partitioner and IFRT executable remain native operations. This
//! module owns the Python-visible values and validates the request before it
//! crosses that boundary; it does not reimplement MLIR/XLA execution.

use std::collections::BTreeMap;
use std::fmt;
use std::ops::{BitOr, BitOrAssign};

use crate::mlir::{Module, NativeBoundaryError};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct PartitioningPhase(u8);

impl PartitioningPhase {
    pub const NONE: Self = Self(0);
    pub const IMPORT: Self = Self(1);
    pub const OPTIMIZE: Self = Self(2);
    pub const PARTITION: Self = Self(4);
    pub const ALL: Self = Self(7);

    pub const fn bits(self) -> u8 {
        self.0
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl BitOr for PartitioningPhase {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for PartitioningPhase {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

pub const NONE: PartitioningPhase = PartitioningPhase::NONE;
pub const IMPORT: PartitioningPhase = PartitioningPhase::IMPORT;
pub const OPTIMIZE: PartitioningPhase = PartitioningPhase::OPTIMIZE;
pub const PARTITION: PartitioningPhase = PartitioningPhase::PARTITION;
pub const ALL: PartitioningPhase = PartitioningPhase::ALL;

#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(i32)]
pub enum SplitFragmentType {
    KEEP_TRANSFERRED = 0,
    DROP_TRANSFERRED = 1,
}

pub const KEEP_TRANSFERRED: SplitFragmentType = SplitFragmentType::KEEP_TRANSFERRED;
pub const DROP_TRANSFERRED: SplitFragmentType = SplitFragmentType::DROP_TRANSFERRED;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FragmentOrigin {
    computation_name: String,
    transpose_count: i64,
}

impl FragmentOrigin {
    pub fn new(computation_name: impl Into<String>, transpose_count: i64) -> Self {
        Self {
            computation_name: computation_name.into(),
            transpose_count,
        }
    }

    pub fn computation_name(&self) -> &str {
        &self.computation_name
    }

    pub const fn transpose_count(&self) -> i64 {
        self.transpose_count
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FragmentInfo {
    origins: Vec<FragmentOrigin>,
    stage_id: Option<i64>,
    call_counter: Option<i64>,
    split_type: Option<SplitFragmentType>,
    mesh_name: String,
}

impl FragmentInfo {
    pub fn new(
        origins: Vec<FragmentOrigin>,
        stage_id: Option<i64>,
        call_counter: Option<i64>,
        split_type: Option<SplitFragmentType>,
        mesh_name: impl Into<String>,
    ) -> Self {
        Self {
            origins,
            stage_id,
            call_counter,
            split_type,
            mesh_name: mesh_name.into(),
        }
    }

    pub fn origins(&self) -> Vec<FragmentOrigin> {
        self.origins.clone()
    }

    pub const fn stage_id(&self) -> Option<i64> {
        self.stage_id
    }

    pub const fn call_counter(&self) -> Option<i64> {
        self.call_counter
    }

    pub const fn split_type(&self) -> Option<SplitFragmentType> {
        self.split_type
    }

    pub fn mesh_name(&self) -> &str {
        &self.mesh_name
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FragmentScheduleRule {
    ordered_fragments: Vec<FragmentInfo>,
}

impl FragmentScheduleRule {
    pub fn new(ordered_fragments: Vec<FragmentInfo>) -> Self {
        Self { ordered_fragments }
    }

    pub fn ordered_fragments(&self) -> Vec<FragmentInfo> {
        self.ordered_fragments.clone()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FragmentMergeRule {
    sources: Vec<FragmentInfo>,
    target: FragmentInfo,
}

impl FragmentMergeRule {
    pub fn new(sources: Vec<FragmentInfo>, target: FragmentInfo) -> Self {
        Self { sources, target }
    }

    pub fn sources(&self) -> Vec<FragmentInfo> {
        self.sources.clone()
    }

    pub fn target(&self) -> FragmentInfo {
        self.target.clone()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NamedSpmdShardingSpec {
    mesh_name: String,
    tensor_spec: Vec<Vec<String>>,
    unreduced_axes: Vec<String>,
    memory_kind: Option<String>,
}

impl NamedSpmdShardingSpec {
    pub fn new(
        mesh_name: impl Into<String>,
        tensor_spec: Vec<Vec<String>>,
        unreduced_axes: Option<Vec<String>>,
        memory_kind: Option<String>,
    ) -> Self {
        Self {
            mesh_name: mesh_name.into(),
            tensor_spec,
            unreduced_axes: unreduced_axes.unwrap_or_default(),
            memory_kind,
        }
    }

    pub fn mesh_name(&self) -> &str {
        &self.mesh_name
    }

    pub fn tensor_spec(&self) -> Vec<Vec<String>> {
        self.tensor_spec.clone()
    }

    pub fn unreduced_axes(&self) -> Vec<String> {
        self.unreduced_axes.clone()
    }

    pub fn memory_kind(&self) -> Option<&str> {
        self.memory_kind.as_deref()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FunctionIOShardingSpecsAndMeshes {
    input_specs: Vec<NamedSpmdShardingSpec>,
    output_specs: Vec<NamedSpmdShardingSpec>,
}

impl FunctionIOShardingSpecsAndMeshes {
    pub fn new(
        input_specs: Vec<NamedSpmdShardingSpec>,
        output_specs: Vec<NamedSpmdShardingSpec>,
    ) -> Self {
        Self {
            input_specs,
            output_specs,
        }
    }

    pub fn input_specs(&self) -> Vec<NamedSpmdShardingSpec> {
        self.input_specs.clone()
    }

    pub fn output_specs(&self) -> Vec<NamedSpmdShardingSpec> {
        self.output_specs.clone()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PartitioningResult {
    mpmd_module: Module,
    module_io_sharding_specs_and_meshes: FunctionIOShardingSpecsAndMeshes,
}

impl PartitioningResult {
    pub fn new(
        mpmd_module: Module,
        module_io_sharding_specs_and_meshes: FunctionIOShardingSpecsAndMeshes,
    ) -> Self {
        Self {
            mpmd_module,
            module_io_sharding_specs_and_meshes,
        }
    }

    pub fn mpmd_module(&self) -> &Module {
        &self.mpmd_module
    }

    pub fn module_io_sharding_specs_and_meshes(&self) -> &FunctionIOShardingSpecsAndMeshes {
        &self.module_io_sharding_specs_and_meshes
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MeshAssignment {
    Mesh(String),
    Axis(String, i64),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CompileOptionValue {
    String(String),
    Bool(bool),
    Int(i64),
    Float(String),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpaqueOpSharding {
    pub serialized: Vec<u8>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpaqueLayout {
    pub serialized: Vec<u8>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct IfrtIrProgramMemoryStats {
    argument_size_in_bytes: i64,
    output_size_in_bytes: i64,
    device_to_peak_bytes_used: BTreeMap<i64, i64>,
    device_to_min_memory_bytes_available: BTreeMap<i64, i64>,
    host_argument_size_in_bytes: i64,
    host_output_size_in_bytes: i64,
}

impl IfrtIrProgramMemoryStats {
    pub fn new(
        argument_size_in_bytes: i64,
        output_size_in_bytes: i64,
        device_to_peak_bytes_used: BTreeMap<i64, i64>,
        device_to_min_memory_bytes_available: BTreeMap<i64, i64>,
        host_argument_size_in_bytes: i64,
        host_output_size_in_bytes: i64,
    ) -> Self {
        Self {
            argument_size_in_bytes,
            output_size_in_bytes,
            device_to_peak_bytes_used,
            device_to_min_memory_bytes_available,
            host_argument_size_in_bytes,
            host_output_size_in_bytes,
        }
    }

    pub const fn argument_size_in_bytes(&self) -> i64 {
        self.argument_size_in_bytes
    }

    pub const fn output_size_in_bytes(&self) -> i64 {
        self.output_size_in_bytes
    }

    pub fn device_to_peak_bytes_used(&self) -> BTreeMap<i64, i64> {
        self.device_to_peak_bytes_used.clone()
    }

    pub fn device_to_min_memory_bytes_available(&self) -> BTreeMap<i64, i64> {
        self.device_to_min_memory_bytes_available.clone()
    }

    pub const fn host_argument_size_in_bytes(&self) -> i64 {
        self.host_argument_size_in_bytes
    }

    pub const fn host_output_size_in_bytes(&self) -> i64 {
        self.host_output_size_in_bytes
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MpmdLoadedExecutable {
    raw_ptr: usize,
}

impl MpmdLoadedExecutable {
    pub fn from_native(raw_ptr: usize) -> Self {
        Self { raw_ptr }
    }

    fn unavailable<T>(&self, operation: &'static str) -> Result<T, NativeBoundaryError> {
        Err(NativeBoundaryError::unsupported(operation))
    }

    pub fn execute(&self, _args: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, NativeBoundaryError> {
        self.unavailable("jaxlib._sdy_mpmd.MpmdLoadedExecutable.execute")
    }

    pub fn execute_fastpath(&self, _args: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, NativeBoundaryError> {
        self.unavailable("jaxlib._sdy_mpmd.MpmdLoadedExecutable.execute_fastpath")
    }

    pub fn setup_fastpath(
        &self,
        _callback_token: usize,
        _opaque: usize,
    ) -> Result<(), NativeBoundaryError> {
        self.unavailable("jaxlib._sdy_mpmd.MpmdLoadedExecutable.setup_fastpath")
    }

    pub fn input_shardings(&self) -> Result<Vec<OpaqueOpSharding>, NativeBoundaryError> {
        self.unavailable("jaxlib._sdy_mpmd.MpmdLoadedExecutable.input_shardings")
    }

    pub fn output_shardings(&self) -> Result<Vec<OpaqueOpSharding>, NativeBoundaryError> {
        self.unavailable("jaxlib._sdy_mpmd.MpmdLoadedExecutable.output_shardings")
    }

    pub fn input_layouts(&self) -> Result<Vec<OpaqueLayout>, NativeBoundaryError> {
        self.unavailable("jaxlib._sdy_mpmd.MpmdLoadedExecutable.input_layouts")
    }

    pub fn output_layouts(&self) -> Result<Vec<OpaqueLayout>, NativeBoundaryError> {
        self.unavailable("jaxlib._sdy_mpmd.MpmdLoadedExecutable.output_layouts")
    }

    pub fn get_compiled_memory_stats(
        &self,
    ) -> Result<BTreeMap<String, String>, NativeBoundaryError> {
        self.unavailable("jaxlib._sdy_mpmd.MpmdLoadedExecutable.get_compiled_memory_stats")
    }

    pub fn get_ifrt_ir_program_memory_stats(
        &self,
    ) -> Result<IfrtIrProgramMemoryStats, NativeBoundaryError> {
        self.unavailable("jaxlib._sdy_mpmd.MpmdLoadedExecutable.get_ifrt_ir_program_memory_stats")
    }

    pub fn get_ifrt_ir_program_xprof_url(&self) -> Result<String, NativeBoundaryError> {
        self.unavailable("jaxlib._sdy_mpmd.MpmdLoadedExecutable.get_ifrt_ir_program_xprof_url")
    }

    pub fn hlo_modules(&self) -> Result<BTreeMap<String, Vec<Vec<u8>>>, NativeBoundaryError> {
        self.unavailable("jaxlib._sdy_mpmd.MpmdLoadedExecutable.hlo_modules")
    }

    pub fn cost_analysis(
        &self,
    ) -> Result<BTreeMap<String, BTreeMap<String, CompileOptionValue>>, NativeBoundaryError> {
        self.unavailable("jaxlib._sdy_mpmd.MpmdLoadedExecutable.cost_analysis")
    }

    pub const fn get_raw_ptr(&self) -> usize {
        self.raw_ptr
    }
}

impl fmt::Display for PartitioningPhase {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "PartitioningPhase({})", self.0)
    }
}

fn validate_partition_request(
    func_name: &str,
    named_meshes: &[(String, Vec<(String, i64)>)],
    input_meshes: &[Option<String>],
    output_meshes: &[Option<String>],
) -> Result<(), NativeBoundaryError> {
    if func_name.is_empty() {
        return Err(NativeBoundaryError::invalid(
            "jaxlib._sdy_mpmd.apply_mpmd_partitioning",
            "func_name must not be empty",
        ));
    }
    let mut names = std::collections::BTreeSet::new();
    for (name, axes) in named_meshes {
        if name.is_empty() || !names.insert(name) {
            return Err(NativeBoundaryError::invalid(
                "jaxlib._sdy_mpmd.apply_mpmd_partitioning",
                "named_meshes must contain unique non-empty names",
            ));
        }
        if axes
            .iter()
            .any(|(axis, size)| axis.is_empty() || *size <= 0)
        {
            return Err(NativeBoundaryError::invalid(
                "jaxlib._sdy_mpmd.apply_mpmd_partitioning",
                "mesh axes must have non-empty names and positive sizes",
            ));
        }
    }
    let _ = (input_meshes, output_meshes);
    Ok(())
}

pub fn apply_mpmd_partitioning(
    module: &Module,
    func_name: &str,
    named_meshes: &[(String, Vec<(String, i64)>)],
    assignment: &BTreeMap<String, MeshAssignment>,
    input_meshes: &[Option<String>],
    output_meshes: &[Option<String>],
    donate_argnums: &[i64],
    partitioning_options: Option<&BTreeMap<String, CompileOptionValue>>,
    fragment_merge_rules: &[FragmentMergeRule],
    fragment_schedule_rules: &[FragmentScheduleRule],
    phases: PartitioningPhase,
) -> Result<PartitioningResult, NativeBoundaryError> {
    validate_partition_request(func_name, named_meshes, input_meshes, output_meshes)?;
    let _ = (
        module,
        assignment,
        donate_argnums,
        partitioning_options,
        fragment_merge_rules,
        fragment_schedule_rules,
        phases,
    );
    Err(NativeBoundaryError::unsupported(
        "jaxlib._sdy_mpmd.apply_mpmd_partitioning",
    ))
}

pub fn get_fragment_info(module: &Module) -> Result<Vec<FragmentInfo>, NativeBoundaryError> {
    let _ = module;
    Err(NativeBoundaryError::unsupported(
        "jaxlib._sdy_mpmd.get_fragment_info",
    ))
}

pub fn clone_mlir_module(
    module: &Module,
    unit_attributes: &[String],
) -> Result<Module, NativeBoundaryError> {
    let _ = (module, unit_attributes);
    Err(NativeBoundaryError::unsupported(
        "jaxlib._sdy_mpmd.clone_mlir_module",
    ))
}

pub fn lower_to_ifrt(module: &mut Module) -> Result<(), NativeBoundaryError> {
    let _ = module;
    Err(NativeBoundaryError::unsupported(
        "jaxlib._sdy_mpmd.lower_to_ifrt",
    ))
}

pub fn get_compile_options(
    module: &Module,
    options: &BTreeMap<String, Vec<(String, CompileOptionValue)>>,
) -> Result<BTreeMap<String, CompileOptionValue>, NativeBoundaryError> {
    let _ = (module, options);
    Err(NativeBoundaryError::unsupported(
        "jaxlib._sdy_mpmd.get_compile_options",
    ))
}

pub fn compile_mpmd<B, D, A, S>(
    backend: &B,
    ifrt_mlir_module: &Module,
    devices: &[D],
    out_avals: &[A],
    out_shardings: Option<&[S]>,
    xla_compile_options: Option<&BTreeMap<String, String>>,
    ifrt_ir_compile_options: Option<&BTreeMap<String, CompileOptionValue>>,
    loaded_executable_bindings: Option<&BTreeMap<String, usize>>,
    host_callbacks: &[usize],
) -> Result<MpmdLoadedExecutable, NativeBoundaryError> {
    let _ = (
        backend,
        ifrt_mlir_module,
        devices,
        out_avals,
        out_shardings,
        xla_compile_options,
        ifrt_ir_compile_options,
        loaded_executable_bindings,
        host_callbacks,
    );
    Err(NativeBoundaryError::unsupported(
        "jaxlib._sdy_mpmd.compile_mpmd",
    ))
}
