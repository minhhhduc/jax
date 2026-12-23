//! Contract boundary for the native Thunky MLIR extension.

use crate::mlir::{Context, Module, NativeBoundaryError, Type};

pub fn register_dialect(_context: &Context, _load: bool) {}

pub fn jax_executable_to_mlir(
    serialized_bytes: &[u8],
    _context: Option<&Context>,
) -> Result<Module, NativeBoundaryError> {
    if serialized_bytes.is_empty() {
        return Err(NativeBoundaryError::invalid(
            "jaxlib.mlir._mlir_libs._thunky_ext.jax_executable_to_mlir",
            "serialized executable must be non-empty",
        ));
    }
    Err(NativeBoundaryError::unsupported(
        "jaxlib.mlir._mlir_libs._thunky_ext.jax_executable_to_mlir",
    ))
}

pub fn mlir_module_to_gpu_executable_proto(
    _module: &Module,
) -> Result<Vec<u8>, NativeBoundaryError> {
    Err(NativeBoundaryError::unsupported(
        "jaxlib.mlir._mlir_libs._thunky_ext.mlir_module_to_gpu_executable_proto",
    ))
}

pub fn mlir_buffer_type(size: usize, _context: Option<&Context>) -> Type {
    Type::new(format!("!thunky.buffer<{size}>"))
}

pub fn mlir_token_type(_context: Option<&Context>) -> Type {
    Type::new("!thunky.token")
}
