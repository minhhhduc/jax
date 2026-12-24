//! Source translation of `jax/_src/pallas/fuser/fusible.py`
//! (`DISABLE_NESTED_FUSE` and `Fusible` batching/metadata rules).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Config state name matching `pallas_fuser_disable_nested_fuse`.
pub const DISABLE_NESTED_FUSE_CONFIG: &str = "pallas_fuser_disable_nested_fuse";

/// Checks `Fusible.batch` precondition: only trivial batch size 1 is supported.
pub fn validate_fusible_batch_size(axis_size: usize) -> Result<(), CoreIrError> {
    if axis_size != 1 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "Fusible does not support non-trivial batching",
        )));
    }
    Ok(())
}

/// Validate the flattened const/argument split stored on a fusible primitive.
pub fn validate_fusible_metadata(
    num_consts: usize,
    num_in_avals: usize,
) -> Result<(), CoreIrError> {
    if num_consts > num_in_avals {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("Fusible has {num_consts} consts but only {num_in_avals} input avals"),
        )));
    }
    Ok(())
}

/// The decorator needs tracing and higher-order primitive registration. The
/// payload validation remains usable without that provider.
pub fn fusible_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "pallas.fuser.fusible (primitive tracing)",
    }
}

/// Metadata stored on a `Fusible` higher-order primitive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusibleMeta {
    pub num_consts: usize,
    pub num_in_avals: usize,
    pub output_fusion_prefix: bool,
}

impl FusibleMeta {
    pub fn new(num_consts: usize, num_in_avals: usize, output_fusion_prefix: bool) -> Self {
        Self {
            num_consts,
            num_in_avals,
            output_fusion_prefix,
        }
    }
}

use std::sync::Arc;

use crate::_src::core::{AbstractValueRef, Jaxpr};
use crate::_src::effects::Effects;

/// Source `Fusible`: the fusible higher-order primitive payload.
///
/// Tracing, JVP/VJP and batching over tracers are boundaries; the payload and
/// its effect set are modelled.
#[derive(Clone)]
pub struct Fusible {
    /// The fused jaxpr.
    pub jaxpr: Jaxpr,
    /// The flattened input avals (`consts + args`).
    pub in_avals: Vec<AbstractValueRef>,
    /// The output aval (possibly a RustTree).
    pub out_aval: AbstractValueRef,
    /// Source `output_fusion_prefix`.
    pub output_fusion_prefix: bool,
    /// Number of leading const arguments.
    pub num_consts: usize,
    /// The positional effects of the jaxpr.
    pub effects: Arc<Effects>,
}

impl Fusible {
    /// Source `__init__` (payload part).
    pub fn new(
        jaxpr: Jaxpr,
        in_avals: Vec<AbstractValueRef>,
        out_aval: AbstractValueRef,
        output_fusion_prefix: bool,
        num_consts: usize,
    ) -> Self {
        debug_assert!(num_consts <= in_avals.len());
        let effects = Arc::new(crate::_src::core::positional_effects(&jaxpr));
        Self {
            jaxpr,
            in_avals,
            out_aval,
            output_fusion_prefix,
            num_consts,
            effects,
        }
    }

    /// Validate this payload before it is handed to a fusion/native boundary.
    pub fn validate(&self) -> Result<(), CoreIrError> {
        validate_fusible_metadata(self.num_consts, self.in_avals.len())
    }

    /// Source `physicalize`: requires fusion-dtype physicalization, a boundary.
    pub fn physicalize_boundary() -> CoreIrError {
        CoreIrError::UnsupportedProvider {
            operation: "pallas.fuser.Fusible.physicalize (fusion dtype physicalization)",
        }
    }
}
