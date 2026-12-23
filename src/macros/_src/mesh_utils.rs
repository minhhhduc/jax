//! Function-like macro forwards for bounded `mesh_utils` helpers.

#[macro_export]
macro_rules! _get_prime_factors {
    ($x:expr $(,)?) => {{ $crate::_src::mesh_utils::_get_prime_factors($x) }};
}

#[macro_export]
macro_rules! _transpose_trick {
    ($physical_mesh:expr, $mesh_shape:expr $(,)?) => {{ $crate::_src::mesh_utils::_transpose_trick($physical_mesh, $mesh_shape) }};
}

#[macro_export]
macro_rules! _create_device_mesh_for_nd_torus_splitting_axes {
    ($physical_mesh:expr, $mesh_shape:expr $(,)?) => {{
        $crate::_src::mesh_utils::_create_device_mesh_for_nd_torus_splitting_axes(
            $physical_mesh,
            $mesh_shape,
        )
    }};
}

#[macro_export]
macro_rules! _canonicalize_axis_sizes {
    ($axis_sizes:expr $(,)?) => {{ $crate::_src::mesh_utils::_canonicalize_axis_sizes($axis_sizes) }};
}

#[macro_export]
macro_rules! _create_device_mesh_for_nd_torus {
    ($physical_mesh:expr, $mesh_shape:expr $(,)?) => {{
        let physical_mesh = $physical_mesh;
        let mesh_shape = $mesh_shape;
        $crate::_src::mesh_utils::_create_device_mesh_for_nd_torus(&physical_mesh, &mesh_shape)
    }};
    ($physical_mesh:expr, $mesh_shape:expr, $allow_split_physical_axes:expr $(,)?) => {{
        let physical_mesh = $physical_mesh;
        let mesh_shape = $mesh_shape;
        let allow_split_physical_axes = $allow_split_physical_axes;
        $crate::_src::mesh_utils::_create_device_mesh_for_nd_torus_with_options(
            &physical_mesh,
            &mesh_shape,
            allow_split_physical_axes,
        )
    }};
}

#[macro_export]
macro_rules! _enumerate_feasible_logical_axis_assignments {
    ($physical_mesh_shape:expr, $assignment:expr, $logical_axis_size:expr $(,)?) => {{
        $crate::_src::mesh_utils::_enumerate_feasible_logical_axis_assignments(
            $physical_mesh_shape,
            $assignment,
            $logical_axis_size,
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

#[macro_export]
macro_rules! create_device_mesh {
    ($mesh_shape:expr, $devices:expr $(,)?) => {{
        let mesh_shape = $mesh_shape;
        let devices = $devices;
        $crate::_src::mesh_utils::create_device_mesh(&mesh_shape, &devices, false, false)
    }};
    ($mesh_shape:expr, $devices:expr, $contiguous_submeshes:expr, $allow_split_physical_axes:expr $(,)?) => {{
        let mesh_shape = $mesh_shape;
        let devices = $devices;
        let contiguous_submeshes = $contiguous_submeshes;
        let allow_split_physical_axes = $allow_split_physical_axes;
        $crate::_src::mesh_utils::create_device_mesh(
            &mesh_shape,
            &devices,
            contiguous_submeshes,
            allow_split_physical_axes,
        )
    }};
}

#[macro_export]
macro_rules! create_hybrid_device_mesh {
    ($mesh_shape:expr, $dcn_mesh_shape:expr, $devices:expr $(,)?) => {{
        let mesh_shape = $mesh_shape;
        let dcn_mesh_shape = $dcn_mesh_shape;
        let devices = $devices;
        $crate::_src::mesh_utils::create_hybrid_device_mesh(
            &mesh_shape,
            &dcn_mesh_shape,
            &devices,
            false,
            true,
            false,
        )
    }};
    ($mesh_shape:expr, $dcn_mesh_shape:expr, $devices:expr, $process_is_granule:expr, $should_sort_granules_by_key:expr, $allow_split_physical_axes:expr $(,)?) => {{
        let mesh_shape = $mesh_shape;
        let dcn_mesh_shape = $dcn_mesh_shape;
        let devices = $devices;
        let process_is_granule = $process_is_granule;
        let should_sort_granules_by_key = $should_sort_granules_by_key;
        let allow_split_physical_axes = $allow_split_physical_axes;
        $crate::_src::mesh_utils::create_hybrid_device_mesh(
            &mesh_shape,
            &dcn_mesh_shape,
            &devices,
            process_is_granule,
            should_sort_granules_by_key,
            allow_split_physical_axes,
        )
    }};
}

#[macro_export]
macro_rules! _prefer_first_logical_axis_assignment {
    ($x:expr, $y:expr, $physical_mesh_shape:expr, $assignment:expr $(,)?) => {{
        let x = $x;
        let y = $y;
        let physical_mesh_shape = $physical_mesh_shape;
        let assignment = $assignment;
        $crate::_src::mesh_utils::_prefer_first_logical_axis_assignment(
            &x,
            &y,
            &physical_mesh_shape,
            &assignment,
        )
    }};
}

#[macro_export]
macro_rules! _generate_logical_mesh {
    ($physical_mesh:expr, $logical_mesh_shape:expr, $assignment:expr $(,)?) => {{
        let physical_mesh = $physical_mesh;
        let logical_mesh_shape = $logical_mesh_shape;
        let assignment = $assignment;
        $crate::_src::mesh_utils::_generate_logical_mesh(
            &physical_mesh,
            &logical_mesh_shape,
            &assignment,
        )
    }};
}

pub use crate::_get_prime_factors;
pub use crate::{
    _7x_create_device_mesh, _canonicalize_axis_sizes, _create_device_mesh_for_nd_torus,
    _create_device_mesh_for_nd_torus_splitting_axes, _enumerate_feasible_logical_axis_assignments,
    _generate_logical_mesh, _get_physical_tpu_mesh, _prefer_first_logical_axis_assignment,
    _tpu_v2_v3_create_device_mesh, _transpose_trick, _v4i_v8i_create_device_mesh,
    _v5e_create_device_mesh, _v5p_create_device_mesh, create_device_mesh,
    create_hybrid_device_mesh,
};
