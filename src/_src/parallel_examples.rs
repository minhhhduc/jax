//! Frontend contracts used by `jax/docs/parallel.py`.

use num_bigint::BigInt;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::mesh::{AbstractMesh, AxisType};

fn error(class: SourceErrorClass, message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(class, message))
}

fn axes(mesh: &AbstractMesh, selected: Option<&[&str]>) -> Result<Vec<String>, CoreIrError> {
    let names = selected
        .map(|values| values.iter().map(|value| (*value).to_owned()).collect())
        .unwrap_or_else(|| mesh.axis_names().to_vec());
    let known = mesh.axis_names();
    for name in &names {
        if !known.iter().any(|candidate| candidate == name) {
            return Err(error(SourceErrorClass::KeyError, format!("unknown mesh axis {name:?}")));
        }
    }
    Ok(names)
}

fn switch_axes(
    mesh: &AbstractMesh,
    selected: Option<&[&str]>,
    target: AxisType,
) -> Result<AbstractMesh, CoreIrError> {
    let names = axes(mesh, selected)?;
    for name in &names {
        let index = mesh
            .axis_names()
            .iter()
            .position(|candidate| candidate == name)
            .expect("axes validates names");
        if mesh.axis_types()[index] == AxisType::Manual && target != AxisType::Manual {
            return Err(error(
                SourceErrorClass::NotImplementedError,
                "Going from `Manual` AxisType to `Auto` or `Explicit` AxisType is not allowed.",
            ));
        }
    }
    mesh.update_axis_types(
        &names
            .into_iter()
            .map(|name| (name, target))
            .collect::<Vec<_>>(),
    )
    .map_err(CoreIrError::Source)
}

/// Build the abstract mesh used by the explicit/automatic examples.
pub fn abstract_mesh(
    axis_sizes: &[usize],
    axis_names: &[&str],
    axis_types: Option<&[AxisType]>,
) -> Result<AbstractMesh, CoreIrError> {
    AbstractMesh::new(
        axis_sizes.iter().map(|size| BigInt::from(*size)).collect(),
        axis_names.iter().map(|name| (*name).to_owned()).collect(),
        axis_types,
        None,
    )
    .map_err(CoreIrError::Source)
}

/// Apply the source `auto_axes` mesh transition and its required argument.
pub fn auto_axes(
    mesh: &AbstractMesh,
    selected_axes: Option<&[&str]>,
    out_sharding_present: bool,
) -> Result<Option<AbstractMesh>, CoreIrError> {
    if !out_sharding_present {
        return Err(error(
            SourceErrorClass::TypeError,
            "Missing required keyword argument: 'out_sharding'",
        ));
    }
    if mesh.empty() {
        return Ok(None);
    }
    switch_axes(mesh, selected_axes, AxisType::Auto).map(Some)
}

/// Apply the source `explicit_axes` mesh transition and its required argument.
pub fn explicit_axes(
    mesh: &AbstractMesh,
    selected_axes: Option<&[&str]>,
    in_sharding_present: bool,
    partitioning_enabled: bool,
) -> Result<AbstractMesh, CoreIrError> {
    if !in_sharding_present {
        return Err(error(
            SourceErrorClass::TypeError,
            "Missing required keyword argument: 'in_sharding'",
        ));
    }
    if mesh.empty() {
        return Err(error(
            SourceErrorClass::ValueError,
            "Context mesh cannot be empty when using `explicit_axes` API.",
        ));
    }
    if partitioning_enabled && !mesh.meta().are_all_axes_explicit_or_manual() {
        return Err(error(
            SourceErrorClass::ValueError,
            "`explicit_axes` is only supported on an all-Explicit mesh when `jax_partitioning` is enabled.",
        ));
    }
    switch_axes(mesh, selected_axes, AxisType::Explicit)
}

/// Preserve `_get_new_mesh`'s context/sharding mesh identity check.
pub fn validate_context_mesh_match(
    context_mesh: &AbstractMesh,
    sharding_mesh: &AbstractMesh,
) -> Result<(), CoreIrError> {
    if !context_mesh.empty() && !sharding_mesh.empty() && context_mesh != sharding_mesh {
        return Err(error(
            SourceErrorClass::ValueError,
            format!(
                "Context mesh {context_mesh} must match the mesh passed to shardings {sharding_mesh}."
            ),
        ));
    }
    Ok(())
}
