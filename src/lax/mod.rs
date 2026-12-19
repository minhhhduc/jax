//! Public `jax.lax` namespace (upstream `jax/lax/__init__.py`).
//!
//! Re-exports the translated `jax._src.lax` modules. Like the source facade,
//! the array-level names of `lax` win over the scalar helper ports in
//! `exp_log`/`trig`, which stay available under `_src::lax` until their array
//! primitives are translated.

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
    ConvDimensionNumbers, ConvDimensionNumbersSpec, conv_dimension_numbers,
    conv_general_dilated, conv_general_permutations, conv_vjp_lhs_padding, conv_output_length,
};

pub use crate::_src::lax::windowed_reductions::{
    ReduceComputation, common_reduce_window_shape_rule, reduce_window, reduce_window_max,
    reduce_window_max_p, reduce_window_min, reduce_window_min_p, reduce_window_shape_tuple,
    reduce_window_sum, reduce_window_sum_p, select_and_gather_add_p, select_and_scatter_add_p,
    select_and_scatter_p,
};

pub mod linalg;
