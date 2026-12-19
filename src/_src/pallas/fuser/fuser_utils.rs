//! Source translation of `jax/_src/pallas/fuser/fuser_utils.py`
//! (`jaxpr_all_prims` and equation/primitive traversal helpers).

use std::collections::BTreeSet;

use crate::_src::core::{self, Jaxpr, SourceError};

pub const MODULE_NAME: &str = "fuser_utils";

/// Source `jaxpr_all_prims`: collects every primitive name used in `jaxpr`
/// and recursively inside its subjaxprs.
pub fn jaxpr_all_prims(jaxpr: &Jaxpr) -> Result<BTreeSet<String>, SourceError> {
    let mut prims = BTreeSet::new();
    let eqns = jaxpr.eqns();
    let guard = eqns.read().unwrap_or_else(|e| e.into_inner());
    for eqn in guard.iter() {
        prims.insert(eqn.primitive().name()?);
    }
    drop(guard);
    for sub in core::subjaxprs(jaxpr) {
        prims.extend(jaxpr_all_prims(&sub?)?);
    }
    Ok(prims)
}

/// Counts total equations across `jaxpr` and all nested subjaxprs.
pub fn jaxpr_total_eqns(jaxpr: &Jaxpr) -> Result<usize, SourceError> {
    let local = jaxpr.eqns().read().unwrap_or_else(|e| e.into_inner()).len();
    let mut nested = 0_usize;
    for sub in core::subjaxprs(jaxpr) {
        nested += jaxpr_total_eqns(&sub?)?;
    }
    Ok(local + nested)
}
