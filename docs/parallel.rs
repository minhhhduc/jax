//! Contract mapping for the `docs/parallel.ipynb` cells.

use jax::_src::core::CoreIrError;

pub use jax::_src::mesh::{AbstractMesh, AxisType};
pub use jax::_src::parallel_examples::{
    auto_axes, explicit_axes, validate_context_mesh_match,
};

pub const CPU_DEVICE_COUNT: usize = 8;
pub const EXPLICIT_MESH_SHAPE: [usize; 2] = [4, 2];
pub const EXPLICIT_MESH_AXES: [&str; 2] = ["X", "Y"];
pub const SINGLE_AXIS_MESH_SHAPE: [usize; 1] = [8];
pub const SINGLE_AXIS_MESH_NAME: &str = "A";
pub const REDUCTION_MARKER: &str = "all-reduce(";

pub fn explicit_mesh() -> Result<AbstractMesh, CoreIrError> {
    jax::_src::parallel_examples::abstract_mesh(
        &EXPLICIT_MESH_SHAPE,
        &EXPLICIT_MESH_AXES,
        Some(&[AxisType::Explicit, AxisType::Explicit]),
    )
}

pub fn single_axis_explicit_mesh() -> Result<AbstractMesh, CoreIrError> {
    jax::_src::parallel_examples::abstract_mesh(
        &SINGLE_AXIS_MESH_SHAPE,
        &[SINGLE_AXIS_MESH_NAME],
        Some(&[AxisType::Explicit]),
    )
}

pub fn auto_mesh() -> Result<AbstractMesh, CoreIrError> {
    jax::_src::parallel_examples::abstract_mesh(
        &EXPLICIT_MESH_SHAPE,
        &EXPLICIT_MESH_AXES,
        Some(&[AxisType::Auto, AxisType::Auto]),
    )
}
