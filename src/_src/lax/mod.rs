//! Primitive operations (`jax._src.lax`).
pub mod control_flow;
#[allow(clippy::module_inception)]
pub mod lax;
pub mod slicing;
pub mod utils;

pub use control_flow::{cond, fori_loop, scan, switch, while_loop};
pub use lax::*;
pub use slicing::{dynamic_slice, dynamic_update_slice, gather, scatter_add, slice, slice_in_dim};
pub use utils::{
    broadcast_shapes, broadcasting_shape_rule, canonicalize_axis, check_floating_or_complex,
    check_int_or_bool, check_real_floating, check_same_dtypes, input_dtype, try_broadcast_shapes,
};
