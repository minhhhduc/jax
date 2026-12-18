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

/// Errors raised while lowering or compiling a program for a PJRT backend.
#[derive(Debug)]
pub enum CompilerError {
    Lowering(CoreIrError),
    Pjrt(PjrtExecutableError),
}

impl fmt::Display for CompilerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lowering(err) => write!(f, "compiler lowering error: {err:?}"),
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
    let options_ptr = if compile_options.is_empty() {
        ptr::null()
    } else {
        compile_options.as_ptr().cast::<c_char>()
    };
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
    let options = if compile_options.is_empty() {
        None
    } else {
        Some(compile_options)
    };
    Ok(client.deserialize_and_load(bytes, options)?)
}
