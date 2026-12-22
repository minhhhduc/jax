//! Port of `jax/_src/jaxpr_util.py` (Jaxpr inspection helpers).

use std::any::Any;
use std::collections::{BTreeMap, HashSet};
use std::hash::Hash;

use indexmap::IndexMap;

use crate::_src::core::{
    Atom, Jaxpr, JaxprEqn, SourceError, SourceErrorClass, Var, jaxprs_in_params, subjaxprs,
};
use crate::_src::source_info_util::{SourceInfo, summarize};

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

/// Source `collect_eqns`: group all equations by a caller-provided key.
pub fn collect_eqns<K, F>(jaxpr: &Jaxpr, key: F) -> Result<IndexMap<K, Vec<JaxprEqn>>, SourceError>
where
    K: Eq + Hash,
    F: Fn(&JaxprEqn) -> K,
{
    let mut grouped = IndexMap::new();
    for (_, eqn) in all_eqns_recursive(jaxpr, true)? {
        grouped.entry(key(&eqn)).or_insert_with(Vec::new).push(eqn);
    }
    Ok(grouped)
}

/// Source `histogram`: return group sizes while preserving first-seen order.
pub fn histogram<K, F>(jaxpr: &Jaxpr, key: F) -> Result<IndexMap<K, usize>, SourceError>
where
    K: Eq + Hash,
    F: Fn(&JaxprEqn) -> K,
{
    Ok(collect_eqns(jaxpr, key)?
        .into_iter()
        .map(|(key, eqns)| (key, eqns.len()))
        .collect())
}

/// Source `primitives`.
pub fn primitives(jaxpr: &Jaxpr) -> Result<IndexMap<String, usize>, SourceError> {
    histogram(jaxpr, |eqn| {
        eqn.primitive().name().unwrap_or_else(|_| "<unknown>".to_owned())
    })
}

fn source_location(eqn: &JaxprEqn) -> String {
    let source_info = eqn.source_info();
    (&*source_info as &dyn Any)
        .downcast_ref::<SourceInfo>()
        .map(|info| summarize(info, 1))
        .unwrap_or_default()
}

/// Source `primitives_by_source`.
pub fn primitives_by_source(jaxpr: &Jaxpr) -> Result<IndexMap<String, usize>, SourceError> {
    histogram(jaxpr, |eqn| {
        format!(
            "{} @ {}",
            eqn.primitive().name().unwrap_or_else(|_| "<unknown>".to_owned()),
            source_location(eqn)
        )
    })
}

/// Source `primitives_by_shape` using the existing aval short printer.
pub fn primitives_by_shape(jaxpr: &Jaxpr) -> Result<IndexMap<String, usize>, SourceError> {
    let mut grouped = IndexMap::new();
    for (_, eqn) in all_eqns_recursive(jaxpr, true)? {
        let primitive = eqn.primitive().name()?;
        let invar_handle = eqn.invars();
        let invars = invar_handle
            .read()
            .expect("jaxpr eqn invars lock poisoned");
        let shape = invars
            .iter()
            .map(|atom| atom.aval().str_short(false, false))
            .collect::<Result<Vec<_>, _>>()?
            .join(" ");
        *grouped.entry(format!("{primitive} :: {shape}")).or_insert(0) += 1;
    }
    Ok(grouped)
}

/// Source `source_locations`.
pub fn source_locations(jaxpr: &Jaxpr) -> Result<IndexMap<String, usize>, SourceError> {
    histogram(jaxpr, source_location)
}

pub type MaybeEqn = Option<JaxprEqn>;
pub type VarDefRef = (Var, MaybeEqn, Vec<MaybeEqn>);
pub type VarDefsAndRefs = (Jaxpr, Vec<VarDefRef>);

fn var_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::AssertionError, message)
}

fn write_var(
    defs: &mut IndexMap<Var, MaybeEqn>,
    refs: &mut IndexMap<Var, Vec<MaybeEqn>>,
    var: Var,
    eqn: MaybeEqn,
) -> Result<(), SourceError> {
    if var.is_drop_var() {
        return Ok(());
    }
    if defs.contains_key(&var) || refs.contains_key(&var) {
        return Err(var_error(format!("variable is defined more than once: {var}")));
    }
    defs.insert(var.clone(), eqn);
    refs.insert(var, Vec::new());
    Ok(())
}

fn read_atom(
    refs: &mut IndexMap<Var, Vec<MaybeEqn>>,
    atom: &Atom,
    eqn: MaybeEqn,
) -> Result<(), SourceError> {
    let Atom::Var(var) = atom else { return Ok(()) };
    let Some(values) = refs.get_mut(var) else {
        return Err(var_error(format!("variable is read before definition: {var}")));
    };
    values.push(eqn);
    Ok(())
}

/// Source `var_defs_and_refs`, including nested parameter Jaxprs.
pub fn var_defs_and_refs(jaxpr: &Jaxpr) -> Result<Vec<VarDefsAndRefs>, SourceError> {
    let mut defs: IndexMap<Var, MaybeEqn> = IndexMap::new();
    let mut refs: IndexMap<Var, Vec<MaybeEqn>> = IndexMap::new();

    for var in jaxpr.constvars().read().expect("jaxpr constvars lock poisoned").iter().cloned() {
        write_var(&mut defs, &mut refs, var, None)?;
    }
    for var in jaxpr.invars().read().expect("jaxpr invars lock poisoned").iter().cloned() {
        write_var(&mut defs, &mut refs, var, None)?;
    }
    let eqns = jaxpr.eqns().read().expect("jaxpr eqns lock poisoned").clone();
    for eqn in &eqns {
        for atom in eqn.invars().read().expect("jaxpr eqn invars lock poisoned").iter() {
            read_atom(&mut refs, atom, Some(eqn.clone()))?;
        }
        for var in eqn.outvars().read().expect("jaxpr eqn outvars lock poisoned").iter().cloned() {
            write_var(&mut defs, &mut refs, var, Some(eqn.clone()))?;
        }
    }
    for atom in jaxpr.outvars().read().expect("jaxpr outvars lock poisoned").iter() {
        read_atom(&mut refs, atom, None)?;
    }

    let current = defs
        .into_iter()
        .map(|(var, definition)| {
            let uses = refs
                .get(&var)
                .cloned()
                .expect("definition/reference maps must stay paired");
            (var, definition, uses)
        })
        .collect();
    let mut result = vec![(jaxpr.clone(), current)];
    for nested in subjaxprs(jaxpr) {
        result.extend(var_defs_and_refs(&nested?)?);
    }
    Ok(result)
}

/// Find the equations using an input and its first binder position.
pub fn eqns_using_var_with_invar_index(jaxpr: &Jaxpr, invar: &Var) -> Vec<(JaxprEqn, usize)> {
    let mut result = Vec::new();
    for eqn in jaxpr.eqns().read().expect("jaxpr eqns lock poisoned").iter() {
        if let Some(index) = eqn
            .invars()
            .read()
            .expect("jaxpr eqn invars lock poisoned")
            .iter()
            .position(|atom| matches!(atom, Atom::Var(var) if var == invar))
        {
            result.push((eqn.clone(), index));
        }
    }
    result
}

/// Find nested Jaxpr binders at a parameter input index.
pub fn jaxpr_and_binder_in_params(
    params: &crate::_src::core::JaxprParams,
    index: usize,
) -> Result<Vec<(Jaxpr, Var)>, SourceError> {
    jaxprs_in_params(params)
        .map(|jaxpr| {
            let jaxpr = jaxpr?;
            let invar_handle = jaxpr.invars();
            let invars = invar_handle
                .read()
                .expect("jaxpr invars lock poisoned");
            let var = invars.get(index).cloned().ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::RuntimeError,
                    format!("Failed to find index {index} in jaxpr.invars while building report"),
                )
            })?;
            Ok((jaxpr, var))
        })
        .collect()
}

/// Find leaf equations using an input through nested Jaxpr parameters.
pub fn eqns_using_var(jaxpr: &Jaxpr, invar: &Var) -> Result<Vec<JaxprEqn>, SourceError> {
    let mut result = Vec::new();
    for (eqn, index) in eqns_using_var_with_invar_index(jaxpr, invar) {
        let nested = jaxpr_and_binder_in_params(&eqn.params(), index)?;
        if nested.is_empty() {
            result.push(eqn);
        } else {
            for (child, binder) in nested {
                result.extend(eqns_using_var(&child, &binder)?);
            }
        }
    }
    Ok(result)
}

/// Render one source-compatible, deterministic HTML view of a Jaxpr.
pub fn jaxpr_to_html(jaxpr: &Jaxpr) -> Result<String, SourceError> {
    use crate::_src::core::{dropvars, pp_jaxpr, JaxprPpContext, JaxprPpSettings};
    use crate::_src::pretty_printer::{format_doc, OutputFormat};
    let context = JaxprPpContext::new(Some(dropvars(jaxpr)));
    let doc = pp_jaxpr(jaxpr, &context, &JaxprPpSettings::default())?;
    let text = format_doc(&doc, 80, false, OutputFormat::Text, false, " # ", None);
    let escaped = text
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    Ok(format!("<!DOCTYPE html><html><body><pre>{escaped}</pre></body></html>"))
}

/// Dump the textual Jaxpr when the corresponding source environment is set.
pub fn maybe_dump_jaxpr_to_file(fun_name: &str, jaxpr: &Jaxpr) -> Result<Option<String>, SourceError> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
    let out_dir = std::env::var("JAX_DUMP_IR_TO").unwrap_or_default();
    let modes = std::env::var("JAX_DUMP_IR_MODES").unwrap_or_default();
    if out_dir.is_empty()
        || !(modes.split(',').any(|mode| matches!(mode, "jaxpr" | "jaxpr_html" | "eqn_count_pprof")))
    {
        return Ok(None);
    }
    let directory = crate::_src::path::make_jax_dump_dir(&out_dir)
        .map_err(|error| SourceError::new(SourceErrorClass::RuntimeError, error.to_string()))?
        .expect("non-empty dump directory");
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let path = directory.join(format!("jax_{id:06}_{fun_name}.jaxpr.txt"));
    let text = jaxpr_to_html(jaxpr)?;
    std::fs::write(&path, text)
        .map_err(|error| SourceError::new(SourceErrorClass::RuntimeError, error.to_string()))?;
    Ok(Some(path.to_string_lossy().into_owned()))
}

/// Return the nested Jaxprs carried by a single equation's parameters.
pub fn nested_jaxprs(eqn: &JaxprEqn) -> Result<Vec<Jaxpr>, SourceError> {
    jaxprs_in_params(&eqn.params()).collect()
}
