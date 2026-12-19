//! Source translation of `jax/_src/pallas/mpmd.py`
//! (`get_super_mesh_shape` and `mpmd_map` primitive metadata).

use std::collections::BTreeMap;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const MPMD_MAP_PRIMITIVE_NAME: &str = "mpmd_map";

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
