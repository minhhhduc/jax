//! Compilation bridge connecting `Jaxpr`/StableHLO lowering to `jaxlib`'s
//! PJRT executable API (upstream `jax/_src/compiler.py`).

use core::ffi::c_char;
use std::fmt;
use std::ptr;

use jaxlib::pjrt_client::PjrtClient;
use jaxlib::pjrt_executable::{
    PJRT_PROGRAM_STRUCT_SIZE, PJRT_Program, PjrtExecutable, PjrtExecutableError,
    PjrtLoadedExecutable,
};

use crate::_src::core::{CoreIrError, CoreIrValue, Jaxpr};
use crate::_src::interpreters::mlir::{
    lower_jaxpr_to_stablehlo_with_consts_for_platform,
    lowering_platform_for_name,
};

const MLIR_FORMAT: &[u8] = b"mlir";
const MAX_COMPILE_DIMENSION: usize = i32::MAX as usize;

/// XLA compiler effort levels exposed by the source compiler options.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum CompilerEffortLevel {
    Unknown = 0,
    O0 = 9,
    O1 = 19,
    O2 = 29,
    O3 = 39,
}

impl CompilerEffortLevel {
    /// Parse the source enum names used by compiler configuration.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "UNKNOWN" => Some(Self::Unknown),
            "O0" => Some(Self::O0),
            "O1" => Some(Self::O1),
            "O2" => Some(Self::O2),
            "O3" => Some(Self::O3),
            _ => None,
        }
    }

    pub fn value(self) -> i32 {
        self as i32
    }
}

/// Add an HLO pass to a comma-separated disabled-pass list without dropping
/// entries supplied through `XLA_FLAGS`.
pub fn add_disabled_hlo_pass(disabled_passes: &str, pass_name: &str) -> String {
    let mut passes = disabled_passes
        .split(',')
        .map(str::trim)
        .filter(|pass| !pass.is_empty())
        .collect::<Vec<_>>();
    if !passes.iter().any(|pass| *pass == pass_name) {
        passes.push(pass_name);
    }
    passes.join(",")
}

/// Source `CompileOptionsProto` defaults for a single-device compile:
/// `executable_build_options { num_replicas = 1; num_partitions = 1 }`.
///
/// The XLA CPU client rejects an absent `CompileOptionsProto` because
/// `ParseDeviceAssignmentCompileOptions` then derives a zero replica count;
/// upstream JAX always serializes these build options.
pub const DEFAULT_COMPILE_OPTIONS: &[u8] = &[0x1A, 0x04, 0x20, 0x01, 0x28, 0x01];

/// The topology and frontend option portion of the source `CompileOptionsProto`
/// descriptor.
///
/// Device assignment and backend-specific overrides remain opaque bytes at
/// the PJRT boundary. `serialize()` encodes the verified
/// `executable_build_options` fields from `openxla/xla`
/// `xla/pjrt/proto/compile_options.proto` (`num_replicas = 4`,
/// `num_partitions = 5`, plus optional `use_spmd_partitioning = 6`,
/// `use_shardy_partitioner = 19`, `optimization_level = 24`,
/// `memory_fitting_level = 25` when set).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CompileOptions {
    num_replicas: u32,
    num_partitions: u32,
    use_spmd_partitioning: Option<bool>,
    use_shardy_partitioner: Option<bool>,
    optimization_level: Option<CompilerEffortLevel>,
    memory_fitting_level: Option<CompilerEffortLevel>,
}

impl CompileOptions {
    /// Build compile options with the positive int32 dimensions accepted by
    /// XLA's `CompileOptionsProto`.
    pub fn new(num_replicas: usize, num_partitions: usize) -> Result<Self, CompilerError> {
        if num_replicas == 0 || num_partitions == 0 {
            return Err(CompilerError::Lowering(CoreIrError::ValueError {
                message: "num_replicas and num_partitions must be positive".to_owned(),
            }));
        }
        let num_replicas = u32::try_from(num_replicas).ok().filter(|&value| {
            value <= MAX_COMPILE_DIMENSION as u32
        });
        let num_partitions = u32::try_from(num_partitions).ok().filter(|&value| {
            value <= MAX_COMPILE_DIMENSION as u32
        });
        match (num_replicas, num_partitions) {
            (Some(num_replicas), Some(num_partitions)) => Ok(Self {
                num_replicas,
                num_partitions,
                use_spmd_partitioning: None,
                use_shardy_partitioner: None,
                optimization_level: None,
                memory_fitting_level: None,
            }),
            _ => Err(CompilerError::Lowering(CoreIrError::ValueError {
                message: "num_replicas and num_partitions must fit in int32".to_owned(),
            })),
        }
    }

    /// Enable the upstream `get_compile_options` SPMD/Shardy defaults.
    pub const fn with_spmd_defaults(mut self) -> Self {
        self.use_spmd_partitioning = Some(true);
        self.use_shardy_partitioner = Some(true);
        self
    }

    /// Set `executable_build_options.use_spmd_partitioning`.
    pub const fn with_use_spmd_partitioning(mut self, enabled: bool) -> Self {
        self.use_spmd_partitioning = Some(enabled);
        self
    }

    /// Set `executable_build_options.use_shardy_partitioner`.
    pub const fn with_use_shardy_partitioner(mut self, enabled: bool) -> Self {
        self.use_shardy_partitioner = Some(enabled);
        self
    }

    /// Set `executable_build_options.optimization_level`.
    pub const fn with_optimization_level(mut self, level: CompilerEffortLevel) -> Self {
        self.optimization_level = Some(level);
        self
    }

    /// Set `executable_build_options.memory_fitting_level`.
    pub const fn with_memory_fitting_level(mut self, level: CompilerEffortLevel) -> Self {
        self.memory_fitting_level = Some(level);
        self
    }

    /// Return the replica count used by the descriptor.
    pub const fn num_replicas(self) -> usize {
        self.num_replicas as usize
    }

    /// Return the partition count used by the descriptor.
    pub const fn num_partitions(self) -> usize {
        self.num_partitions as usize
    }

    pub const fn use_spmd_partitioning(self) -> Option<bool> {
        self.use_spmd_partitioning
    }

    pub const fn use_shardy_partitioner(self) -> Option<bool> {
        self.use_shardy_partitioner
    }

    pub const fn optimization_level(self) -> Option<CompilerEffortLevel> {
        self.optimization_level
    }

    pub const fn memory_fitting_level(self) -> Option<CompilerEffortLevel> {
        self.memory_fitting_level
    }

    /// Serialize the nested `executable_build_options` protobuf fields used by
    /// the PJRT compile boundary.
    pub fn serialize(self) -> Vec<u8> {
        let mut build_options = Vec::with_capacity(16);
        encode_varint_field(&mut build_options, 4, 0, self.num_replicas as u64);
        encode_varint_field(&mut build_options, 5, 0, self.num_partitions as u64);
        if let Some(enabled) = self.use_spmd_partitioning {
            encode_varint_field(&mut build_options, 6, 0, u64::from(enabled));
        }
        if let Some(enabled) = self.use_shardy_partitioner {
            encode_varint_field(&mut build_options, 19, 0, u64::from(enabled));
        }
        if let Some(level) = self.optimization_level {
            encode_varint_field(&mut build_options, 24, 0, level.value() as i64 as u64);
        }
        if let Some(level) = self.memory_fitting_level {
            encode_varint_field(&mut build_options, 25, 0, level.value() as i64 as u64);
        }

        let mut options = Vec::with_capacity(build_options.len() + 2);
        encode_bytes_field(&mut options, 3, &build_options);
        options
    }
}

/// Normalized logical-to-physical device assignment passed by the compiler
/// frontend. The native PJRT layer still owns the device assignment ABI.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeviceAssignment {
    shape: [usize; 2],
    ids: Vec<i32>,
}

impl DeviceAssignment {
    /// Normalize a rank-1 single-partition assignment and validate its IDs.
    pub fn new(
        num_replicas: usize,
        num_partitions: usize,
        shape: &[usize],
        ids: &[i32],
    ) -> Result<Self, CompilerError> {
        let shape = validate_device_assignment_shape(num_replicas, num_partitions, shape)?;
        let expected = shape[0].checked_mul(shape[1]).ok_or_else(|| {
            CompilerError::Lowering(CoreIrError::ValueError {
                message: "device_assignment size overflow".to_owned(),
            })
        })?;
        if ids.len() != expected {
            return Err(CompilerError::Lowering(CoreIrError::ValueError {
                message: format!(
                    "device_assignment contains {} device ids, expected {expected}",
                    ids.len()
                ),
            }));
        }
        Ok(Self {
            shape,
            ids: ids.to_vec(),
        })
    }

    pub const fn shape(&self) -> [usize; 2] {
        self.shape
    }

    pub fn ids(&self) -> &[i32] {
        &self.ids
    }
}

/// Frontend compile metadata collected before the opaque PJRT compile call.
///
/// This mirrors the source `get_compile_options` contract while keeping the
/// native serialized options and backend-specific algorithms opaque.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompilerOptionsContract {
    pub topology: CompileOptions,
    pub device_assignment: Option<DeviceAssignment>,
    pub use_spmd_partitioning: bool,
    pub use_shardy_partitioner: bool,
    pub optimization_level: CompilerEffortLevel,
    pub memory_fitting_level: CompilerEffortLevel,
    pub fdo_profile: Option<Vec<u8>>,
    pub xla_gpu_cuda_data_dir: Option<String>,
    pub detailed_logging: bool,
    pub disable_most_optimizations: bool,
    pub remat_opt_pass_enabled: bool,
    pub disabled_hlo_passes: String,
    pub profile_version: i32,
    pub env_option_overrides: Vec<(String, serde_json::Value)>,
}

impl CompilerOptionsContract {
    /// Use the source defaults for compiler frontend metadata.
    pub fn new(num_replicas: usize, num_partitions: usize) -> Result<Self, CompilerError> {
        Ok(Self {
            topology: CompileOptions::new(num_replicas, num_partitions)?,
            device_assignment: None,
            use_spmd_partitioning: true,
            use_shardy_partitioner: true,
            optimization_level: CompilerEffortLevel::Unknown,
            memory_fitting_level: CompilerEffortLevel::O2,
            fdo_profile: None,
            xla_gpu_cuda_data_dir: None,
            detailed_logging: true,
            disable_most_optimizations: false,
            remat_opt_pass_enabled: true,
            disabled_hlo_passes: String::new(),
            profile_version: -1,
            env_option_overrides: Vec::new(),
        })
    }

    /// Enable the upstream `get_compile_options` SPMD/Shardy defaults.
    pub fn with_spmd_defaults(mut self) -> Self {
        self.use_spmd_partitioning = true;
        self.use_shardy_partitioner = true;
        self.topology = self.topology.with_spmd_defaults();
        self
    }

    pub fn with_optimization_level(mut self, level: CompilerEffortLevel) -> Self {
        self.optimization_level = level;
        self.topology = self.topology.with_optimization_level(level);
        self
    }

    pub fn with_memory_fitting_level(mut self, level: CompilerEffortLevel) -> Self {
        self.memory_fitting_level = level;
        self.topology = self.topology.with_memory_fitting_level(level);
        self
    }

    pub fn with_cuda_data_dir(mut self, path: impl Into<String>) -> Self {
        self.xla_gpu_cuda_data_dir = Some(path.into());
        self
    }

    pub fn with_device_assignment(
        mut self,
        shape: &[usize],
        ids: &[i32],
    ) -> Result<Self, CompilerError> {
        self.device_assignment = Some(DeviceAssignment::new(
            self.topology.num_replicas(),
            self.topology.num_partitions(),
            shape,
            ids,
        )?);
        Ok(self)
    }

    /// Apply the source rematerialization-pass policy without dropping flags.
    pub fn with_remat_opt_pass_policy(mut self, existing_disabled_passes: &str) -> Self {
        self.disabled_hlo_passes = if self.remat_opt_pass_enabled {
            existing_disabled_passes.to_owned()
        } else {
            add_disabled_hlo_pass(existing_disabled_passes, "rematerialization")
        };
        self
    }

    /// Encode verified `xla.DebugOptions` fields from `xla/xla.proto`:
    /// `xla_disable_hlo_passes = 30`, `xla_backend_optimization_level = 31`,
    /// `xla_gpu_cuda_data_dir = 61`, `xla_llvm_disable_expensive_passes = 73`,
    /// `xla_test_all_input_layouts = 91`, `xla_detailed_logging = 252`.
    pub fn encode_debug_options(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for pass in self
            .disabled_hlo_passes
            .split(',')
            .map(str::trim)
            .filter(|pass| !pass.is_empty())
        {
            encode_bytes_field(&mut out, 30, pass.as_bytes());
        }
        if self.disable_most_optimizations {
            encode_varint_field(&mut out, 31, 0, 0);
        }
        if let Some(ref dir) = self.xla_gpu_cuda_data_dir
            && !dir.is_empty()
        {
            encode_bytes_field(&mut out, 61, dir.as_bytes());
        }
        if self.disable_most_optimizations {
            encode_varint_field(&mut out, 73, 0, 1);
            encode_varint_field(&mut out, 91, 0, 0);
        }
        encode_varint_field(&mut out, 252, 0, u64::from(self.detailed_logging));
        out
    }

    /// Serialize `CompileOptionsProto` using verified field tags from pinned
    /// `openxla/xla` commit `97b8433b3ed82b78b742f751d2c7f510e5d78d25`.
    pub fn serialize_compile_options(&self) -> Vec<u8> {
        let debug_options = self.encode_debug_options();
        let mut build_options = Vec::with_capacity(debug_options.len() + 32);
        if !debug_options.is_empty() {
            encode_bytes_field(&mut build_options, 3, &debug_options);
        }
        encode_varint_field(&mut build_options, 4, 0, self.topology.num_replicas() as u64);
        encode_varint_field(
            &mut build_options,
            5,
            0,
            self.topology.num_partitions() as u64,
        );
        let use_spmd = self
            .topology
            .use_spmd_partitioning()
            .unwrap_or(self.use_spmd_partitioning);
        let use_shardy = self
            .topology
            .use_shardy_partitioner()
            .unwrap_or(self.use_shardy_partitioner);
        let opt_level = self
            .topology
            .optimization_level()
            .unwrap_or(self.optimization_level);
        let mem_level = self
            .topology
            .memory_fitting_level()
            .unwrap_or(self.memory_fitting_level);

        encode_varint_field(&mut build_options, 6, 0, u64::from(use_spmd));
        if let Some(ref fdo_profile) = self.fdo_profile
            && !fdo_profile.is_empty()
        {
            encode_bytes_field(&mut build_options, 14, fdo_profile);
        }
        encode_varint_field(&mut build_options, 19, 0, u64::from(use_shardy));
        encode_varint_field(&mut build_options, 24, 0, opt_level.value() as i64 as u64);
        encode_varint_field(&mut build_options, 25, 0, mem_level.value() as i64 as u64);

        let mut out = Vec::with_capacity(build_options.len() + 16);
        encode_bytes_field(&mut out, 3, &build_options);
        if self.profile_version != 0 {
            encode_varint_field(&mut out, 5, 0, i64::from(self.profile_version) as u64);
        }
        out
    }

    /// Resolve the source AutoFDO precedence without invoking native code.
    pub const fn resolve_profile_version(configured: i32, latest: Option<i32>) -> i32 {
        if configured > 0 {
            configured
        } else {
            match latest {
                Some(version) if version != 0 => version,
                _ => -1,
            }
        }
    }
}

/// Normalize and validate the source `device_assignment` shape before it is
/// handed to the PJRT compile boundary.
pub fn validate_device_assignment_shape(
    num_replicas: usize,
    num_partitions: usize,
    shape: &[usize],
) -> Result<[usize; 2], CompilerError> {
    let normalized = match shape {
        [replicas] if num_partitions == 1 => [*replicas, 1],
        [replicas, partitions] => [*replicas, *partitions],
        _ => {
            return Err(CompilerError::Lowering(CoreIrError::ValueError {
                message: format!("device_assignment must have rank 1 or 2, got shape {shape:?}"),
            }));
        }
    };
    if normalized[0] != num_replicas {
        return Err(CompilerError::Lowering(CoreIrError::ValueError {
            message: format!(
                "device_assignment does not match num_replicas: {shape:?} vs {num_replicas}"
            ),
        }));
    }
    if normalized[1] != num_partitions {
        return Err(CompilerError::Lowering(CoreIrError::ValueError {
            message: format!(
                "device_assignment does not match num_partitions: {shape:?} vs {num_partitions}"
            ),
        }));
    }
    Ok(normalized)
}

fn encode_varint(output: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        output.push((value as u8 & 0x7f) | 0x80);
        value >>= 7;
    }
    output.push(value as u8);
}

fn encode_varint_field(output: &mut Vec<u8>, field_number: u32, wire_type: u8, value: u64) {
    encode_varint(output, (u64::from(field_number) << 3) | u64::from(wire_type));
    encode_varint(output, value);
}

fn encode_bytes_field(output: &mut Vec<u8>, field_number: u32, bytes: &[u8]) {
    encode_varint_field(output, field_number, 2, bytes.len() as u64);
    output.extend_from_slice(bytes);
}

fn compile_options_or_default(compile_options: &[u8]) -> &[u8] {
    if compile_options.is_empty() {
        DEFAULT_COMPILE_OPTIONS
    } else {
        compile_options
    }
}

/// Validate textual StableHLO before handing it to the PJRT C API.
pub fn validate_stablehlo_text(mlir_text: &str) -> Result<(), CompilerError> {
    if mlir_text.trim().is_empty() {
        return Err(CompilerError::Lowering(CoreIrError::ValueError {
            message: "StableHLO MLIR text must not be empty".to_owned(),
        }));
    }
    Ok(())
}

/// Errors raised while lowering or compiling a program for a PJRT backend.
#[derive(Debug)]
pub enum CompilerError {
    Lowering(CoreIrError),
    Pjrt(PjrtExecutableError),
}

impl fmt::Display for CompilerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lowering(err) => write!(f, "compiler lowering error: {err}"),
            Self::Pjrt(err) => write!(f, "compiler PJRT error: {err}"),
        }
    }
}

impl std::error::Error for CompilerError {}

impl From<CoreIrError> for CompilerError {
    fn from(err: CoreIrError) -> Self {
        Self::Lowering(err)
    }
}

impl From<PjrtExecutableError> for CompilerError {
    fn from(err: PjrtExecutableError) -> Self {
        Self::Pjrt(err)
    }
}

/// Compile textual StableHLO MLIR on `client`.
///
/// `compile_options` is passed as opaque serialized bytes (or empty slice for
/// backend defaults).
pub fn compile_stablehlo(
    client: &PjrtClient,
    mlir_text: &str,
    compile_options: &[u8],
) -> Result<PjrtLoadedExecutable, CompilerError> {
    validate_stablehlo_text(mlir_text)?;
    if std::env::var_os("RUST_JAX_DUMP_STABLEHLO").is_some() {
        eprintln!("--- stablehlo ---\n{mlir_text}\n--- end stablehlo ---");
    }
    let program = PJRT_Program {
        struct_size: PJRT_PROGRAM_STRUCT_SIZE,
        extension_start: ptr::null_mut(),
        code: if mlir_text.is_empty() {
            ptr::null_mut()
        } else {
            // SAFETY: PJRT_Client_Compile treats `program.code` as read-only input.
            mlir_text.as_ptr().cast_mut().cast::<c_char>()
        },
        code_size: mlir_text.len(),
        format: MLIR_FORMAT.as_ptr().cast::<c_char>(),
        format_size: MLIR_FORMAT.len(),
    };
    let compile_options = compile_options_or_default(compile_options);
    let options_ptr = compile_options.as_ptr().cast::<c_char>();
    // SAFETY: `program` and its backing `code`/`MLIR_FORMAT`/`compile_options`
    // buffers remain valid for the duration of the synchronous `compile_raw` call.
    let executable =
        unsafe { client.compile_raw(&program, options_ptr, compile_options.len())? };
    Ok(executable)
}

/// Compile textual StableHLO with front-end topology options.
pub fn compile_stablehlo_with_options(
    client: &PjrtClient,
    mlir_text: &str,
    options: CompileOptions,
) -> Result<PjrtLoadedExecutable, CompilerError> {
    let serialized = options.serialize();
    compile_stablehlo(client, mlir_text, &serialized)
}

/// Lower `jaxpr` with inlineable `consts` and compile it on `client`,
/// returning the compiled executable alongside the remaining runtime const
/// indices.
pub fn compile_jaxpr_with_consts(
    client: &PjrtClient,
    module_name: &str,
    jaxpr: &Jaxpr,
    consts: &[CoreIrValue],
    compile_options: &[u8],
) -> Result<(PjrtLoadedExecutable, Vec<usize>), CompilerError> {
    let platform = lowering_platform_for_name(&client.platform().unwrap_or_default());
    let (mlir, remaining_consts) =
        lower_jaxpr_to_stablehlo_with_consts_for_platform(module_name, jaxpr, consts, platform)?;
    let executable = compile_stablehlo(client, &mlir, compile_options)?;
    Ok((executable, remaining_consts))
}

/// Lower `jaxpr` with inlineable `consts` and compile it with front-end
/// topology options, returning the remaining runtime const indices.
pub fn compile_jaxpr_with_options_and_consts(
    client: &PjrtClient,
    module_name: &str,
    jaxpr: &Jaxpr,
    consts: &[CoreIrValue],
    options: CompileOptions,
) -> Result<(PjrtLoadedExecutable, Vec<usize>), CompilerError> {
    let serialized = options.serialize();
    compile_jaxpr_with_consts(client, module_name, jaxpr, consts, &serialized)
}

/// Lower `jaxpr` to textual StableHLO and compile it on `client`.
pub fn compile_jaxpr(
    client: &PjrtClient,
    module_name: &str,
    jaxpr: &Jaxpr,
    compile_options: &[u8],
) -> Result<PjrtLoadedExecutable, CompilerError> {
    compile_jaxpr_with_consts(client, module_name, jaxpr, &[], compile_options)
        .map(|(executable, _)| executable)
}

/// Lower and compile a `Jaxpr` with front-end topology options.
pub fn compile_jaxpr_with_options(
    client: &PjrtClient,
    module_name: &str,
    jaxpr: &Jaxpr,
    options: CompileOptions,
) -> Result<PjrtLoadedExecutable, CompilerError> {
    compile_jaxpr_with_options_and_consts(client, module_name, jaxpr, &[], options)
        .map(|(executable, _)| executable)
}

/// Serialize a compiled PJRT executable to opaque platform bytes.
pub fn serialize_executable(executable: &PjrtExecutable) -> Result<Vec<u8>, CompilerError> {
    Ok(executable.serialize()?)
}

/// Deserialize and load a previously serialized PJRT executable on `client`.
pub fn deserialize_executable(
    client: &PjrtClient,
    bytes: &[u8],
    compile_options: &[u8],
) -> Result<PjrtLoadedExecutable, CompilerError> {
    let compile_options = compile_options_or_default(compile_options);
    Ok(client.deserialize_and_load(bytes, Some(compile_options))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compile_options_builders_preserve_copy_and_serialized_bytes() {
        let base = CompileOptions::new(300, 129).unwrap();
        assert_eq!(
            DEFAULT_COMPILE_OPTIONS,
            &[0x1A, 0x04, 0x20, 0x01, 0x28, 0x01]
        );
        assert_eq!(
            base.serialize(),
            [0x1A, 0x06, 0x20, 0xAC, 0x02, 0x28, 0x81, 0x01]
        );

        let opts = base
            .with_spmd_defaults()
            .with_optimization_level(CompilerEffortLevel::O1)
            .with_memory_fitting_level(CompilerEffortLevel::O3);
        let copied = opts;
        assert_eq!(copied.use_spmd_partitioning(), Some(true));
        assert_eq!(copied.use_shardy_partitioner(), Some(true));
        assert_eq!(copied.optimization_level(), Some(CompilerEffortLevel::O1));
        assert_eq!(copied.memory_fitting_level(), Some(CompilerEffortLevel::O3));

        // executable_build_options (field 3, len 17):
        //   4: num_replicas = 300 ([0x20, 0xAC, 0x02])
        //   5: num_partitions = 129 ([0x28, 0x81, 0x01])
        //   6: use_spmd_partitioning = true ([0x30, 0x01])
        //  19: use_shardy_partitioner = true ([0x98, 0x01, 0x01])
        //  24: optimization_level = O1 (19) ([0xC0, 0x01, 0x13])
        //  25: memory_fitting_level = O3 (39) ([0xC8, 0x01, 0x27])
        assert_eq!(
            copied.serialize(),
            [
                0x1A, 17, 0x20, 0xAC, 0x02, 0x28, 0x81, 0x01, 0x30, 0x01, 0x98, 0x01, 0x01, 0xC0,
                0x01, 19, 0xC8, 0x01, 39,
            ]
        );
    }

    #[test]
    fn encode_debug_options_and_compile_options_use_verified_varint_tags() {
        let defaults = CompilerOptionsContract::new(1, 1).unwrap();
        assert!(defaults.use_spmd_partitioning);
        assert!(defaults.use_shardy_partitioner);
        assert_eq!(defaults.optimization_level, CompilerEffortLevel::Unknown);
        assert_eq!(defaults.memory_fitting_level, CompilerEffortLevel::O2);
        assert_eq!(defaults.xla_gpu_cuda_data_dir, None);
        // field 252 (wire 0): (252 << 3) | 0 = 2016 -> [0xE0, 0x0F], value = 1.
        assert_eq!(defaults.encode_debug_options(), vec![0xE0, 0x0F, 0x01]);

        let contract = CompilerOptionsContract {
            disable_most_optimizations: true,
            remat_opt_pass_enabled: false,
            detailed_logging: false,
            fdo_profile: Some(vec![0xDE, 0xAD]),
            profile_version: 7,
            ..CompilerOptionsContract::new(1, 1).unwrap()
        }
        .with_spmd_defaults()
        .with_optimization_level(CompilerEffortLevel::O2)
        .with_memory_fitting_level(CompilerEffortLevel::O3)
        .with_cuda_data_dir("/cuda")
        .with_remat_opt_pass_policy("cse, ,");

        let mut expected_debug = Vec::new();
        // field 30 (wire 2): xla_disable_hlo_passes = "cse", "rematerialization"
        expected_debug.extend_from_slice(&[0xF2, 0x01, 3]);
        expected_debug.extend_from_slice(b"cse");
        expected_debug.extend_from_slice(&[0xF2, 0x01, 17]);
        expected_debug.extend_from_slice(b"rematerialization");
        // field 31 (wire 0): xla_backend_optimization_level = 0
        expected_debug.extend_from_slice(&[0xF8, 0x01, 0x00]);
        // field 61 (wire 2): xla_gpu_cuda_data_dir = "/cuda"
        expected_debug.extend_from_slice(&[0xEA, 0x03, 5]);
        expected_debug.extend_from_slice(b"/cuda");
        // field 73 (wire 0): xla_llvm_disable_expensive_passes = true
        expected_debug.extend_from_slice(&[0xC8, 0x04, 0x01]);
        // field 91 (wire 0): xla_test_all_input_layouts = false
        expected_debug.extend_from_slice(&[0xD8, 0x05, 0x00]);
        // field 252 (wire 0): xla_detailed_logging = false
        expected_debug.extend_from_slice(&[0xE0, 0x0F, 0x00]);

        assert_eq!(contract.encode_debug_options(), expected_debug);

        let mut expected_build = Vec::new();
        expected_build.push(0x1A); // debug_options = 3 (len-delimited)
        expected_build.push(expected_debug.len() as u8);
        expected_build.extend_from_slice(&expected_debug);
        expected_build.extend_from_slice(&[0x20, 0x01]); // num_replicas = 4
        expected_build.extend_from_slice(&[0x28, 0x01]); // num_partitions = 5
        expected_build.extend_from_slice(&[0x30, 0x01]); // use_spmd_partitioning = 6
        expected_build.extend_from_slice(&[0x72, 0x02, 0xDE, 0xAD]); // fdo_profile = 14
        expected_build.extend_from_slice(&[0x98, 0x01, 0x01]); // use_shardy_partitioner = 19
        expected_build.extend_from_slice(&[0xC0, 0x01, 29]); // optimization_level = 24 (O2)
        expected_build.extend_from_slice(&[0xC8, 0x01, 39]); // memory_fitting_level = 25 (O3)

        let mut expected_options = Vec::new();
        expected_options.push(0x1A); // executable_build_options = 3
        expected_options.push(expected_build.len() as u8);
        expected_options.extend_from_slice(&expected_build);
        expected_options.extend_from_slice(&[0x28, 0x07]); // profile_version = 5

        assert_eq!(contract.serialize_compile_options(), expected_options);
    }

    #[test]
    fn serialize_compile_options_prefers_topology_overrides() {
        let contract = CompilerOptionsContract {
            topology: CompileOptions::new(2, 3)
                .unwrap()
                .with_use_spmd_partitioning(false)
                .with_use_shardy_partitioner(false)
                .with_optimization_level(CompilerEffortLevel::O0)
                .with_memory_fitting_level(CompilerEffortLevel::O1),
            profile_version: 0,
            ..CompilerOptionsContract::new(1, 1).unwrap()
        };
        let expected_debug = [0xE0, 0x0F, 0x01]; // detailed_logging = true (default)
        let mut expected_build = vec![0x1A, expected_debug.len() as u8];
        expected_build.extend_from_slice(&expected_debug);
        expected_build.extend_from_slice(&[0x20, 2]); // num_replicas = 2
        expected_build.extend_from_slice(&[0x28, 3]); // num_partitions = 3
        expected_build.extend_from_slice(&[0x30, 0]); // use_spmd_partitioning = false
        expected_build.extend_from_slice(&[0x98, 0x01, 0]); // use_shardy_partitioner = false
        expected_build.extend_from_slice(&[0xC0, 0x01, 9]); // optimization_level = O0 (9)
        expected_build.extend_from_slice(&[0xC8, 0x01, 19]); // memory_fitting_level = O1 (19)

        let mut expected = vec![0x1A, expected_build.len() as u8];
        expected.extend_from_slice(&expected_build);
        assert_eq!(contract.serialize_compile_options(), expected);
    }
}
