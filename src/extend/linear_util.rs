//! Public linear-util exports following `jax.extend.linear_util`.

pub use crate::_src::linear_util::{
    _missing_debug_info, StoreException, WrappedFun, merge_linear_aux, transformation_with_aux2,
    transformation2, wrap_init,
};

// The upstream public helper exposes the internal constructor under this
// private name; Rust's existing constructor is the same implementation.
pub use crate::_src::linear_util::wrap_init as _wrap_init;
