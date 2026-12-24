//! Source translation of `jax/_src/pallas/fuser/custom_evaluate.py`.

use std::collections::BTreeSet;

use crate::_src::core::{CoreIrError, Jaxpr, SourceError, SourceErrorClass};
use crate::_src::pallas::fuser::fuser_utils::jaxpr_all_prims;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CustomEvaluateSettings {
    pub allow_transpose: bool,
}

impl Default for CustomEvaluateSettings {
    fn default() -> Self {
        Self {
            allow_transpose: true,
        }
    }
}

/// Disallowed higher-order primitives matching `{lax.scan_p, lax.while_p, lax.cond_p}`.
pub const DISALLOWED_PRIMITIVES: [&str; 3] = ["scan", "while", "cond"];

/// Validates `jaxpr` under `settings` (rejects disallowed higher-order primitives
/// and `transpose` when `!settings.allow_transpose`).
pub fn validate_jaxpr_for_custom_evaluate(
    settings: CustomEvaluateSettings,
    jaxpr: &Jaxpr,
) -> Result<(), CoreIrError> {
    let all_prims: BTreeSet<String> = jaxpr_all_prims(jaxpr)
        .map_err(CoreIrError::Source)?
        .into_iter()
        .collect();
    let disallowed: Vec<String> = DISALLOWED_PRIMITIVES
        .iter()
        .filter(|&&p| all_prims.contains(p))
        .map(|&p| p.to_owned())
        .collect();
    if !disallowed.is_empty() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("Primitives {disallowed:?} not supported."),
        )));
    }
    if !settings.allow_transpose && all_prims.contains("transpose") {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "Transpose not allowed.",
        )));
    }
    Ok(())
}

use crate::_src::core::{CoreIrValue, JaxprError, JaxprEvalProvider};

/// Source `_custom_evaluate_jaxpr`: validate the fuser constraints, then
/// evaluate the jaxpr equation by equation through `provider`.
pub fn custom_evaluate_jaxpr(
    settings: CustomEvaluateSettings,
    jaxpr: &Jaxpr,
    consts: &[CoreIrValue],
    args: &[CoreIrValue],
    provider: &mut dyn JaxprEvalProvider,
) -> Result<Vec<CoreIrValue>, JaxprError> {
    validate_jaxpr_for_custom_evaluate(settings, jaxpr).map_err(JaxprError::Core)?;
    crate::_src::core::eval_jaxpr(jaxpr, consts, args, true, provider)
}

/// Source `evaluate`: traces `f` and re-binds its jaxpr equation by equation.
///
/// Provider boundary: needs the `fuser_utils.make_jaxpr` tracing entry point.
pub fn evaluate_boundary() -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        "evaluate needs fuser_utils.make_jaxpr tracing and rusttree flattening",
    ))
}
