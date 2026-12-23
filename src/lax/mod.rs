//! Public `jax.lax` namespace (upstream `jax/lax/__init__.py`).
//!
//! Re-exports the translated `jax._src.lax` modules. Like the source facade,
//! the array-level names of `lax` win over the scalar helper ports in
//! `exp_log`/`trig`, which stay available under `_src::lax` until their array
//! primitives are translated.

use crate::_src::core::CoreIrError;

pub use crate::_src::lax::*;

pub use crate::_src::lax::ann::*;
pub use crate::_src::lax::control_flow::*;
pub use crate::_src::lax::fft::*;
pub use crate::_src::lax::lax::*;
pub use crate::_src::lax::other::*;
pub use crate::_src::lax::parallel::*;
pub use crate::_src::lax::scaled_dot::*;
pub use crate::_src::lax::slicing::*;
pub use crate::_src::lax::special::*;

pub use crate::_src::lax::convolution::{
    ConvDimensionNumbers, ConvDimensionNumbersSpec, conv_dimension_numbers, conv_general_dilated,
    conv_general_permutations, conv_output_length, conv_vjp_lhs_padding,
};

pub use crate::_src::lax::windowed_reductions::{
    ReduceComputation, common_reduce_window_shape_rule, reduce_window, reduce_window_max,
    reduce_window_max_p, reduce_window_min, reduce_window_min_p, reduce_window_shape_tuple,
    reduce_window_sum, reduce_window_sum_p, select_and_gather_add_p, select_and_scatter_add_p,
    select_and_scatter_p,
};

pub mod linalg;

/// Direct names owned by the pinned `jax.lax.__init__` facade rather than by
/// one of the already translated internal modules.
pub const LAX_PUBLIC_EXPORTS: &[&str] = &["linalg", "precv", "psend"];

pub fn has_lax_public_export(name: &str) -> bool {
    LAX_PUBLIC_EXPORTS.contains(&name) || crate::_src::lax::has_lax_export(name)
}

/// Deprecated `psend`/`precv` lowering stays at the native provider boundary.
pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
