//! Port of `jax/extend/mlir/__init__.py`.

pub mod dialects;
pub mod ir;
pub mod passmanager;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
pub use ir::{Context, MlirModule};
pub use passmanager::PassManager;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn validate_text(text: &str, what: &str) -> Result<(), CoreIrError> {
    if text.trim().is_empty() {
        return Err(value_error(format!("{what} must be non-empty")));
    }
    Ok(())
}

/// Inputs accepted by the native portable-artifact serializer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortableArtifactInput<'a> {
    Module(&'a MlirModule),
    Text(&'a str),
    Bytes(&'a [u8]),
}

/// Validate serializer arguments before the opaque native MLIR call.
pub fn serialize_portable_artifact(
    module: PortableArtifactInput<'_>,
    target: &str,
    _use_mixed_serialization: bool,
) -> Result<Vec<u8>, CoreIrError> {
    validate_text(target, "portable artifact target")?;
    match module {
        PortableArtifactInput::Module(module) => validate_text(module.as_str(), "MLIR module")?,
        PortableArtifactInput::Text(text) => validate_text(text, "MLIR module")?,
        PortableArtifactInput::Bytes(bytes) if bytes.is_empty() => {
            return Err(value_error("MLIR module bytes must be non-empty"));
        }
        PortableArtifactInput::Bytes(_) => {}
    }
    Err(CoreIrError::UnsupportedProvider {
        operation: "jax.extend.mlir.serialize_portable_artifact native provider",
    })
}

/// Validate an opaque portable artifact before handing it to native MLIR.
pub fn deserialize_portable_artifact(bytes: &[u8]) -> Result<MlirModule, CoreIrError> {
    if bytes.is_empty() {
        return Err(value_error("portable artifact bytes must be non-empty"));
    }
    Err(CoreIrError::UnsupportedProvider {
        operation: "jax.extend.mlir.deserialize_portable_artifact native provider",
    })
}

/// Source defaults for shape refinement, with native shape analysis delegated.
pub fn refine_polymorphic_shapes(module: &MlirModule) -> Result<MlirModule, CoreIrError> {
    refine_polymorphic_shapes_with_options(module, true, true, false)
}

pub fn refine_polymorphic_shapes_with_options(
    module: &MlirModule,
    _enable_shape_assertions: bool,
    _validate_static_shapes: bool,
    _enable_shardy: bool,
) -> Result<MlirModule, CoreIrError> {
    validate_text(module.as_str(), "MLIR module")?;
    Err(CoreIrError::UnsupportedProvider {
        operation: "jax.extend.mlir.refine_polymorphic_shapes native provider",
    })
}

/// Convert an opaque HLO computation through the native StableHLO converter.
pub fn hlo_to_stablehlo(computation: &str) -> Result<String, CoreIrError> {
    validate_text(computation, "HLO computation")?;
    Err(CoreIrError::UnsupportedProvider {
        operation: "jax.extend.mlir.hlo_to_stablehlo native provider",
    })
}

/// Preserve the source early-return rules before the SDY sharding wrapper.
pub fn lower_with_sharding_in_types(
    op: &str,
    is_token: bool,
    mesh_empty: bool,
    all_axes_manual: bool,
    all_axes_auto: bool,
) -> Result<String, CoreIrError> {
    if is_token || mesh_empty || all_axes_manual || all_axes_auto {
        return Ok(op.to_owned());
    }
    Err(CoreIrError::UnsupportedProvider {
        operation: "jax.extend.mlir.lower_with_sharding_in_types native SDY provider",
    })
}

pub const EXTEND_MLIR_PUBLIC_EXPORTS: &[&str] = &[
    "deserialize_portable_artifact",
    "serialize_portable_artifact",
    "refine_polymorphic_shapes",
    "hlo_to_stablehlo",
    "lower_with_sharding_in_types",
    "ir",
    "passmanager",
    "dialects",
];

pub fn has_mlir_export(name: &str) -> bool {
    EXTEND_MLIR_PUBLIC_EXPORTS.contains(&name)
}
