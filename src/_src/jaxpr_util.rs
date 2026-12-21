//! Port of `jax/_src/jaxpr_util.py` (Jaxpr inspection helpers).

use std::collections::{BTreeMap, HashSet};

use crate::_src::core::{Jaxpr, JaxprEqn, SourceError, jaxprs_in_params, subjaxprs};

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

/// Collect equations from a Jaxpr and each nested Jaxpr in source order.
///
/// The boolean matches `jaxpr_util.all_eqns(..., revisit_inner_jaxprs=...)`:
/// shared nested Jaxprs are visited once when it is false.
pub fn all_eqns_recursive(
    jaxpr: &Jaxpr,
    revisit_inner_jaxprs: bool,
) -> Result<Vec<(Jaxpr, JaxprEqn)>, SourceError> {
    fn visit(
        jaxpr: &Jaxpr,
        revisit_inner_jaxprs: bool,
        visited: &mut HashSet<Jaxpr>,
        output: &mut Vec<(Jaxpr, JaxprEqn)>,
    ) -> Result<(), SourceError> {
        if !revisit_inner_jaxprs && !visited.insert(jaxpr.clone()) {
            return Ok(());
        }
        for eqn in all_eqns(jaxpr) {
            output.push((jaxpr.clone(), eqn));
        }
        for nested in subjaxprs(jaxpr) {
            visit(&nested?, revisit_inner_jaxprs, visited, output)?;
        }
        Ok(())
    }

    let mut output = Vec::new();
    visit(
        jaxpr,
        revisit_inner_jaxprs,
        &mut HashSet::new(),
        &mut output,
    )?;
    Ok(output)
}

/// Count equations across a Jaxpr tree, preserving source traversal errors.
pub fn count_eqns_recursive(
    jaxpr: &Jaxpr,
    revisit_inner_jaxprs: bool,
) -> Result<usize, SourceError> {
    Ok(all_eqns_recursive(jaxpr, revisit_inner_jaxprs)?.len())
}

/// Count primitive names across a Jaxpr tree.
pub fn primitive_histogram_recursive(
    jaxpr: &Jaxpr,
    revisit_inner_jaxprs: bool,
) -> Result<BTreeMap<String, usize>, SourceError> {
    let mut histogram = BTreeMap::new();
    for (_, eqn) in all_eqns_recursive(jaxpr, revisit_inner_jaxprs)? {
        let name = eqn.primitive().name()?;
        *histogram.entry(name).or_insert(0) += 1;
    }
    Ok(histogram)
}

/// Return the nested Jaxprs carried by a single equation's parameters.
pub fn nested_jaxprs(eqn: &JaxprEqn) -> Result<Vec<Jaxpr>, SourceError> {
    jaxprs_in_params(&eqn.params()).collect()
}
