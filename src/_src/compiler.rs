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

use crate::_src::core::{CoreIrError, Jaxpr};
use crate::_src::interpreters::mlir::lower_jaxpr_to_stablehlo;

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

/// The topology portion of the source `CompileOptionsProto` descriptor.
///
/// Device assignment and backend-specific overrides remain opaque bytes at
/// the PJRT boundary; this value covers the front-end replica/partition
/// contract shared by `jit`, `pjit`, and `pmap`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CompileOptions {
    num_replicas: u32,
    num_partitions: u32,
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
            }),
            _ => Err(CompilerError::Lowering(CoreIrError::ValueError {
                message: "num_replicas and num_partitions must fit in int32".to_owned(),
            })),
        }
    }

    /// Return the replica count used by the descriptor.
    pub const fn num_replicas(self) -> usize {
        self.num_replicas as usize
    }

    /// Return the partition count used by the descriptor.
    pub const fn num_partitions(self) -> usize {
        self.num_partitions as usize
    }

    /// Serialize the nested `executable_build_options` protobuf fields used by
    /// the PJRT compile boundary.
    pub fn serialize(self) -> Vec<u8> {
        let mut build_options = Vec::with_capacity(4);
        encode_varint_field(&mut build_options, 4, 0, self.num_replicas as u64);
        encode_varint_field(&mut build_options, 5, 0, self.num_partitions as u64);

        let mut options = Vec::with_capacity(build_options.len() + 2);
        encode_varint_field(&mut options, 3, 2, build_options.len() as u64);
        options.extend_from_slice(&build_options);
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
    pub optimization_level: CompilerEffortLevel,
    pub memory_fitting_level: CompilerEffortLevel,
    pub fdo_profile: Option<Vec<u8>>,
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
            optimization_level: CompilerEffortLevel::Unknown,
            memory_fitting_level: CompilerEffortLevel::O2,
            fdo_profile: None,
            detailed_logging: true,
            disable_most_optimizations: false,
            remat_opt_pass_enabled: true,
            disabled_hlo_passes: String::new(),
            profile_version: -1,
            env_option_overrides: Vec::new(),
        })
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

fn encode_varint_field(output: &mut Vec<u8>, field_number: u8, wire_type: u8, value: u64) {
    output.push(field_number << 3 | wire_type);
    let mut value = value;
    while value >= 0x80 {
        output.push((value as u8 & 0x7f) | 0x80);
        value >>= 7;
    }
    output.push(value as u8);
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
    let mut code = mlir_text.as_bytes().to_vec();
    let program = PJRT_Program {
        struct_size: PJRT_PROGRAM_STRUCT_SIZE,
        extension_start: ptr::null_mut(),
        code: if code.is_empty() {
            ptr::null_mut()
        } else {
            code.as_mut_ptr().cast::<c_char>()
        },
        code_size: code.len(),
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

/// Lower `jaxpr` to textual StableHLO and compile it on `client`.
pub fn compile_jaxpr(
    client: &PjrtClient,
    module_name: &str,
    jaxpr: &Jaxpr,
    compile_options: &[u8],
) -> Result<PjrtLoadedExecutable, CompilerError> {
    let mlir = lower_jaxpr_to_stablehlo(module_name, jaxpr)?;
    compile_stablehlo(client, &mlir, compile_options)
}

/// Lower and compile a `Jaxpr` with front-end topology options.
pub fn compile_jaxpr_with_options(
    client: &PjrtClient,
    module_name: &str,
    jaxpr: &Jaxpr,
    options: CompileOptions,
) -> Result<PjrtLoadedExecutable, CompilerError> {
    let mlir = lower_jaxpr_to_stablehlo(module_name, jaxpr)?;
    compile_stablehlo_with_options(client, &mlir, options)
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
