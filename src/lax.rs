//! Public `jax::lax` namespace re-exports.
pub use crate::_src::lax::control_flow::{TraceFn, cond, fori_loop, scan, switch, while_loop};
pub use crate::_src::lax::lax::*;
pub use crate::_src::lax::slicing::{
    dynamic_slice, dynamic_update_slice, gather, scatter_add, slice, slice_in_dim,
};
pub use crate::_src::lax::utils::{broadcast_shapes, canonicalize_axis, try_broadcast_shapes};
