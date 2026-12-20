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
