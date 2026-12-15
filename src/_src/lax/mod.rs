//! Primitive operations (`jax._src.lax`).
#[allow(clippy::module_inception)]
pub mod lax;
pub mod utils;

pub use lax::*;
pub use utils::{
    broadcast_shapes, broadcasting_shape_rule, canonicalize_axis, check_floating_or_complex,
    check_int_or_bool, check_real_floating, check_same_dtypes, input_dtype, try_broadcast_shapes,
};
