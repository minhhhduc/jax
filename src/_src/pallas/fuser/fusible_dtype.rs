//! Source translation of `jax/_src/pallas/fuser/fusible_dtype.py`
//! (`pack_dtype` / `unpack_dtype` primitive metadata and diagnostics).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const PACK_DTYPE_PRIMITIVE_NAME: &str = "pack_dtype";
pub const UNPACK_DTYPE_PRIMITIVE_NAME: &str = "unpack_dtype";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusibleElementDType {
    pub name: String,
    pub component_count: usize,
}

impl FusibleElementDType {
    pub fn new(name: impl Into<String>, component_count: usize) -> Result<Self, CoreIrError> {
        if component_count == 0 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "Fusion dtype must have at least one component",
            )));
        }
        Ok(Self {
            name: name.into(),
            component_count,
        })
    }

    pub fn validate_pack(&self, actual: usize) -> Result<(), CoreIrError> {
        validate_component_count("pack", &self.name, self.component_count, actual)
    }

    pub fn validate_unpack(&self, actual: usize) -> Result<(), CoreIrError> {
        validate_component_count("unpack", &self.name, self.component_count, actual)
    }
}

pub fn pack_non_fusion_dtype_error(dtype_name: &str) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::ValueError,
        format!("Attempted to pack non-fusion dtype: {dtype_name}"),
    ))
}

pub fn unpack_non_fusion_dtype_error(dtype_name: &str) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::ValueError,
        format!("Attempted to unpack non-fusion dtype: {dtype_name}"),
    ))
}

/// Validate component counts before invoking a custom dtype's abstract pack or
/// unpack callback.
pub fn validate_component_count(
    operation: &str,
    dtype_name: &str,
    expected: usize,
    actual: usize,
) -> Result<(), CoreIrError> {
    if expected != actual {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "{operation} for fusion dtype {dtype_name} expected {expected} components, got {actual}"
            ),
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Fusion dtypes
// ---------------------------------------------------------------------------

use std::any::Any;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, RwLock};

use crate::_src::core::{AbstractValueRef, CoreIrValue, Jaxpr, PrimitiveRef};

/// Source `FusibleTyRules`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FusibleTyRules {
    /// Fusion dtypes never allow conversion.
    pub allow_conversion: bool,
}

/// Source `FusionDType`: abstract pack/unpack plus the block-spec hooks.
pub trait FusionDType: Send + Sync {
    /// The dtype name (source `str(self)`).
    fn name(&self) -> String;
    /// Source `abstract_unpack`.
    fn abstract_unpack(&self, x: &AbstractValueRef) -> Result<Vec<AbstractValueRef>, CoreIrError>;
    /// Source `abstract_pack`.
    fn abstract_pack(&self, xs: &[AbstractValueRef]) -> Result<AbstractValueRef, CoreIrError>;
    /// Source `pull_block_spec_one_step`.
    fn pull_block_spec_one_step(
        &self,
        aval_out: &AbstractValueRef,
    ) -> Result<Option<CoreIrValue>, CoreIrError> {
        let _ = aval_out;
        Err(CoreIrError::NotImplemented {
            method: "pull_block_spec_one_step",
        })
    }
    /// Source `unpack_push_block_spec`.
    fn unpack_push_block_spec(
        &self,
        aval_in: &AbstractValueRef,
    ) -> Result<Option<CoreIrValue>, CoreIrError> {
        let _ = aval_in;
        Err(CoreIrError::NotImplemented {
            method: "unpack_push_block_spec",
        })
    }
    /// Source `unpack_pull_block_spec`.
    fn unpack_pull_block_spec(
        &self,
        aval_in: &AbstractValueRef,
    ) -> Result<Option<CoreIrValue>, CoreIrError> {
        let _ = aval_in;
        Err(CoreIrError::NotImplemented {
            method: "unpack_pull_block_spec",
        })
    }
    /// Per-subclass operation rule registry (`_op_registry`).
    fn op_registry(&self) -> &FusionOpRegistry {
        static EMPTY: LazyLock<FusionOpRegistry> = LazyLock::new(FusionOpRegistry::new);
        &EMPTY
    }
}

/// Source `FusionDType._op_registry`: rules keyed by primitive identity.
#[derive(Default)]
pub struct FusionOpRegistry {
    rules: RwLock<HashMap<usize, Arc<dyn Any + Send + Sync>>>,
}

impl FusionOpRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Source `register_op`.
    pub fn register_op(&self, primitive: &PrimitiveRef, rule: impl Any + Send + Sync) {
        self.rules
            .write()
            .expect("fusion op registry lock poisoned")
            .insert(primitive.allocation_id(), Arc::new(rule));
    }

    /// Source `get_op_rule`.
    pub fn get_op_rule(&self, primitive: &PrimitiveRef) -> Option<Arc<dyn Any + Send + Sync>> {
        self.rules
            .read()
            .expect("fusion op registry lock poisoned")
            .get(&primitive.allocation_id())
            .cloned()
    }

    pub fn is_empty(&self) -> bool {
        self.rules
            .read()
            .expect("fusion op registry lock poisoned")
            .is_empty()
    }
}

/// Source `pack_dtype_abstract_eval`.
pub fn pack_dtype_abstract_eval(
    xs: &[AbstractValueRef],
    dtype: Option<&dyn FusionDType>,
    dtype_name: &str,
) -> Result<AbstractValueRef, CoreIrError> {
    match dtype {
        Some(dtype) => dtype.abstract_pack(xs),
        None => Err(pack_non_fusion_dtype_error(dtype_name)),
    }
}

/// Source `unpack_dtype_abstract_eval`.
pub fn unpack_dtype_abstract_eval(
    x: &AbstractValueRef,
    dtype: Option<&dyn FusionDType>,
    dtype_name: &str,
) -> Result<Vec<AbstractValueRef>, CoreIrError> {
    match dtype {
        Some(dtype) => dtype.abstract_unpack(x),
        None => Err(unpack_non_fusion_dtype_error(dtype_name)),
    }
}

pub fn pack(
    xs: &[AbstractValueRef],
    dtype: Option<&dyn FusionDType>,
    dtype_name: &str,
) -> Result<AbstractValueRef, CoreIrError> {
    pack_dtype_abstract_eval(xs, dtype, dtype_name)
}

pub fn unpack(
    x: &AbstractValueRef,
    dtype: Option<&dyn FusionDType>,
    dtype_name: &str,
) -> Result<Vec<AbstractValueRef>, CoreIrError> {
    unpack_dtype_abstract_eval(x, dtype, dtype_name)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Context {
    pub resolve_fusion_dtypes: bool,
}

impl Default for Context {
    fn default() -> Self {
        Self {
            resolve_fusion_dtypes: true,
        }
    }
}

/// Source `_is_fusion_type`.
///
/// Provider boundary: the port's `AbstractValueRef` comparison exposes only
/// builtin dtypes, so an aval cannot carry a fusion extended dtype; there is
/// no fusion type to detect.
pub fn is_fusion_type(_aval: &AbstractValueRef) -> bool {
    false
}

/// Source `_assert_no_fusion_types`.
pub fn assert_no_fusion_types(avals: &[AbstractValueRef]) -> Result<(), CoreIrError> {
    let _ = avals;
    Ok(())
}

/// Source `has_fusion_dtypes`.
///
/// Provider boundary: fusion dtypes cannot be stored on avals in this port, so
/// no jaxpr can contain one; physicalization reports that boundary instead.
pub fn has_fusion_dtypes(_jaxpr: &Jaxpr) -> bool {
    false
}

/// Source `physicalize`.
pub fn physicalize() -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        "physicalize needs extended fusion dtypes on avals and the physicalization pass",
    ))
}

/// Source `physicalize_closed_jaxpr`.
pub fn physicalize_closed_jaxpr() -> CoreIrError {
    physicalize()
}

/// Source `physicalize_jaxpr`.
pub fn physicalize_jaxpr() -> CoreIrError {
    physicalize()
}
