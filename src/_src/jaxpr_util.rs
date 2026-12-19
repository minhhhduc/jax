//! Port of `jax/_src/jaxpr_util.py` (Jaxpr inspection helpers).

use std::collections::BTreeMap;

use crate::_src::core::{Jaxpr, JaxprEqn};

/// Collect a snapshot of all equations in `jaxpr` in evaluation order.
pub fn all_eqns(jaxpr: &Jaxpr) -> Vec<JaxprEqn> {
    let arc = jaxpr.eqns();
    let guard = arc.read().unwrap_or_else(|e| e.into_inner());
    guard.clone()
}

/// Count occurrences of each primitive name in `jaxpr.eqns()`.
pub fn count_eqns(jaxpr: &Jaxpr) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    let arc = jaxpr.eqns();
    let guard = arc.read().unwrap_or_else(|e| e.into_inner());
    for eqn in guard.iter() {
        let name = eqn
            .primitive()
            .name()
            .unwrap_or_else(|_| "<unknown>".to_owned());
        *counts.entry(name).or_insert(0) += 1;
    }
    counts
}
