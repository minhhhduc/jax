//! Frontend contract for `jaxlib._jax.mlir`.

use crate::mlir::NativeBoundaryError;

pub type MlirResult<T> = Result<T, NativeBoundaryError>;

pub trait MlirInput {
    fn into_bytes(self) -> Vec<u8>;
}

impl MlirInput for &[u8] {
    fn into_bytes(self) -> Vec<u8> {
        self.to_vec()
    }
}

impl MlirInput for Vec<u8> {
    fn into_bytes(self) -> Vec<u8> {
        self
    }
}

impl MlirInput for &str {
    fn into_bytes(self) -> Vec<u8> {
        self.as_bytes().to_vec()
    }
}

impl MlirInput for String {
    fn into_bytes(self) -> Vec<u8> {
        self.into_bytes()
    }
}

fn unavailable<T>(operation: &'static str) -> MlirResult<T> {
    Err(NativeBoundaryError::unsupported(operation))
}

pub fn hlo_to_stablehlo(_computation: &[u8]) -> MlirResult<Vec<u8>> {
    unavailable("jaxlib._jax.mlir.hlo_to_stablehlo")
}

pub fn xla_computation_to_mlir_module(_computation: &[u8]) -> MlirResult<String> {
    unavailable("jaxlib._jax.mlir.xla_computation_to_mlir_module")
}

pub fn mlir_module_to_xla_computation<T: MlirInput>(
    _mlir_module: T,
    _use_tuple_args: bool,
    _return_tuple: bool,
) -> MlirResult<Vec<u8>> {
    unavailable("jaxlib._jax.mlir.mlir_module_to_xla_computation")
}

pub fn mhlo_to_stablehlo<T: MlirInput>(_mlir_module: T) -> MlirResult<Vec<u8>> {
    unavailable("jaxlib._jax.mlir.mhlo_to_stablehlo")
}

pub fn serialize_portable_artifact<T: MlirInput>(
    _mlir_module: T,
    _target: &str,
    _use_mixed_serialization: bool,
) -> MlirResult<Vec<u8>> {
    unavailable("jaxlib._jax.mlir.serialize_portable_artifact")
}

pub fn deserialize_portable_artifact(
    _mlir_module: &[u8],
    _context: Option<&crate::mlir::Context>,
) -> MlirResult<crate::mlir::Module> {
    unavailable("jaxlib._jax.mlir.deserialize_portable_artifact")
}

pub fn refine_polymorphic_shapes(
    _mlir_module: &[u8],
    _enable_shape_assertions: bool,
    _validate_static_shapes: bool,
    _enable_shardy: bool,
) -> MlirResult<Vec<u8>> {
    unavailable("jaxlib._jax.mlir.refine_polymorphic_shapes")
}
