//! Macro facades for `jax::_src::state::types`.

#[macro_export]
macro_rules! state_register_state_effects {
    () => {{ $crate::_src::state::types::register_state_effects() }};
}

#[macro_export]
macro_rules! state_eval_bitcast_shape {
    ($shape:expr, $src_dtype:expr, $dst_dtype:expr $(,)?) => {{ $crate::_src::state::types::eval_bitcast_shape($shape, $src_dtype, $dst_dtype) }};
}

#[macro_export]
macro_rules! state_canonicalize_reshape {
    ($input_shape:expr, $target_shape:expr $(,)?) => {{ $crate::_src::state::types::canonicalize_reshape($input_shape, $target_shape) }};
}

pub use crate::{
    state_canonicalize_reshape as canonicalize_reshape,
    state_eval_bitcast_shape as eval_bitcast_shape,
    state_register_state_effects as register_state_effects,
};
