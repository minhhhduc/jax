//! Source translation of `jax/_src/pallas/mpmd.py`
//! (`get_super_mesh_shape` and `mpmd_map` primitive metadata).

use std::collections::BTreeMap;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const MPMD_MAP_PRIMITIVE_NAME: &str = "mpmd_map";

/// Validate the source `_mpmd_map` non-empty mesh/function contract.
pub fn validate_mpmd_map_inputs(pair_count: usize) -> Result<(), CoreIrError> {
    if pair_count == 0 {
        return Err(value_error("At least one mesh/function pair is required"));
    }
    Ok(())
}

/// Computes the union mesh shape across `meshes`, returning `AssertionError`
/// on conflicting axis sizes matching `get_super_mesh_shape`.
pub fn get_super_mesh_shape(
    meshes: &[BTreeMap<String, usize>],
) -> Result<BTreeMap<String, usize>, CoreIrError> {
    let mut super_mesh = BTreeMap::new();
    for mesh in meshes {
        for (axis, &size) in mesh {
            if let Some(&prev) = super_mesh.get(axis) {
                if prev != size {
                    return Err(CoreIrError::Source(SourceError::new(
                        SourceErrorClass::AssertionError,
                        format!("Conflicting size for axis {axis}"),
                    )));
                }
            }
            super_mesh.insert(axis.clone(), size);
        }
    }
    Ok(super_mesh)
}

// ---------------------------------------------------------------------------
// Pure mpmd helpers
// ---------------------------------------------------------------------------

use std::sync::Arc;

use crate::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Jaxpr,
};
use crate::_src::pallas::core::{MemorySpace as PallasMemorySpace, Mesh};
use crate::_src::state::types::AbstractRef;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Source `_default_memory_space`: all meshes must agree on one space.
pub fn default_memory_space(meshes: &[&dyn Mesh]) -> Result<PallasMemorySpace, CoreIrError> {
    let mut defaults: Vec<PallasMemorySpace> = Vec::new();
    for mesh in meshes {
        let space = mesh.default_memory_space();
        if !defaults.contains(&space) {
            defaults.push(space);
        }
    }
    match defaults.as_slice() {
        [single] => Ok(*single),
        _ => Err(value_error(
            "Multiple meshes with different default memory spaces are not supported.",
        )),
    }
}

fn ref_aval(inner: AbstractValueRef, core_space: Option<crate::_src::core::MemorySpace>) -> Result<AbstractValueRef, CoreIrError> {
    let reference = AbstractRef::new(inner, core_space, None).map_err(CoreIrError::Source)?;
    Ok(AbstractValueRef::new(reference))
}

/// Source `_aval_to_ref_aval`: convert an aval to a ref aval for mpmd_map.
pub fn aval_to_ref_aval(
    aval: &AbstractValueRef,
    meshes: &[&dyn Mesh],
) -> Result<AbstractValueRef, CoreIrError> {
    if aval.ref_parts().is_some() {
        return Ok(aval.clone());
    }
    let Some(comparison) = aval.comparison() else {
        // A non-shaped `AbstractValue` becomes a ref with no memory space.
        return ref_aval(aval.clone(), None);
    };
    if comparison.memory_space == crate::_src::core::MemorySpace::Device {
        let space = default_memory_space(meshes)?;
        return ref_aval(aval.clone(), Some(space.to_core()));
    }
    ref_aval(aval.clone(), Some(comparison.memory_space))
}

/// Source `_error_if_non_ref_consts`: closed-over arrays must be scalars.
pub fn error_if_non_ref_consts(
    consts: &[AbstractValueRef],
    func_src_info: &str,
) -> Result<(), CoreIrError> {
    let const_avals: Vec<&AbstractValueRef> = consts
        .iter()
        .filter(|aval| aval.ref_parts().is_none())
        .collect();
    let non_scalar: Vec<&&AbstractValueRef> = const_avals
        .iter()
        .filter(|aval| {
            !aval
                .comparison()
                .is_some_and(|comparison| comparison.shape.is_empty())
        })
        .collect();
    if non_scalar.is_empty() {
        return Ok(());
    }
    let rendered: Vec<String> = non_scalar
        .iter()
        .map(|aval| {
            aval.source_repr()
                .unwrap_or_else(|_| "<aval>".to_owned())
        })
        .collect();
    Err(value_error(format!(
        "The kernel function in mpmd_map {func_src_info} captures non-scalar array constants \
         [{}]. You can only close over scalars and Refs; arrays must be passed as explicit inputs.",
        rendered.join(", ")
    )))
}

/// Source `_get_unique_consts`: deduplicate constants by identity.
pub fn get_unique_consts(consts: &[Vec<CoreIrValue>]) -> (Vec<CoreIrValue>, Vec<usize>) {
    let mut unique = Vec::new();
    let mut ids = Vec::new();
    for group in consts {
        for value in group {
            let id = Arc::as_ptr(value) as *const () as usize;
            if !ids.contains(&id) {
                unique.push(value.clone());
                ids.push(id);
            }
        }
    }
    (unique, ids)
}

/// Source `_jaxpr_has_unbatchable_dataflow`.
///
/// Provider boundary: `emit_pipeline`'s `args_tree` (which identifies the
/// index-map constants) is not translated, so a batched variable flowing into
/// an `emit_pipeline` eqn is treated conservatively as unbatchable.
pub fn jaxpr_has_unbatchable_dataflow(jaxpr: &Jaxpr, batched_vars: &[crate::_src::core::Var]) -> bool {
    if batched_vars.is_empty() {
        return false;
    }
    let eqns = jaxpr.eqns().read().expect("jaxpr eqns lock").clone();
    for eqn in eqns.iter() {
        let name = eqn.primitive().name().unwrap_or_default();
        let invars = eqn.invars().read().expect("eqn invars lock").clone();
        let uses_batched = invars.iter().any(|atom| match atom {
            Atom::Var(var) => batched_vars.contains(var),
            Atom::Literal(_) => false,
        });
        if name == "emit_pipeline" {
            if uses_batched {
                return true;
            }
        } else if uses_batched {
            return true;
        }
    }
    false
}

/// Source `_dedup_consts_and_unify_jaxpr_signatures`.
pub fn dedup_consts_and_unify_jaxpr_signatures() -> Result<(), CoreIrError> {
    Err(CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        "dedup_consts_and_unify_jaxpr_signatures needs the jaxpr tracing layer",
    )))
}
