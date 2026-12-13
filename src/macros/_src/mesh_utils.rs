//! Function-like macro forwards for bounded `mesh_utils` helpers.

#[macro_export]
macro_rules! _get_prime_factors {
    ($x:expr $(,)?) => {{ $crate::_src::mesh_utils::_get_prime_factors($x) }};
}

#[macro_export]
macro_rules! _enumerate_feasible_logical_axis_assignments {
    ($physical_mesh_shape:expr, $assignment:expr, $logical_axis_size:expr $(,)?) => {{
        let physical_mesh_shape = $physical_mesh_shape;
        let assignment = $assignment;
        let logical_axis_size = $logical_axis_size;
        $crate::_src::mesh_utils::_enumerate_feasible_logical_axis_assignments(
            &physical_mesh_shape,
            &assignment,
            logical_axis_size,
        )
    }};
}

#[macro_export]
macro_rules! _tpu_v2_v3_create_device_mesh {
    ($shape:expr, $devices:expr $(,)?) => {{ $crate::_src::mesh_utils::_tpu_v2_v3_create_device_mesh(&$shape, &$devices) }};
}

#[macro_export]
macro_rules! _v4i_v8i_create_device_mesh {
    ($shape:expr, $devices:expr $(,)?) => {{ $crate::_src::mesh_utils::_v4i_v8i_create_device_mesh(&$shape, &$devices) }};
}

#[macro_export]
macro_rules! _v5e_create_device_mesh {
    ($shape:expr, $devices:expr $(,)?) => {{ $crate::_src::mesh_utils::_v5e_create_device_mesh(&$shape, &$devices) }};
}

#[macro_export]
macro_rules! _v5p_create_device_mesh {
    ($shape:expr, $devices:expr $(,)?) => {{ $crate::_src::mesh_utils::_v5p_create_device_mesh(&$shape, &$devices) }};
}

#[macro_export]
macro_rules! _get_physical_tpu_mesh {
    ($devices:expr $(,)?) => {{ $crate::_src::mesh_utils::_get_physical_tpu_mesh(&$devices) }};
}

#[macro_export]
macro_rules! _7x_create_device_mesh {
    ($shape:expr, $devices:expr $(,)?) => {{ $crate::_src::mesh_utils::_7x_create_device_mesh(&$shape, &$devices) }};
}

pub use crate::_get_prime_factors;
pub use crate::{
    _7x_create_device_mesh, _enumerate_feasible_logical_axis_assignments, _get_physical_tpu_mesh,
    _tpu_v2_v3_create_device_mesh, _v4i_v8i_create_device_mesh, _v5e_create_device_mesh,
    _v5p_create_device_mesh,
};
