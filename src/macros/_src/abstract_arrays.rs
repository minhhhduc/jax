//! Macro facades for `jax::_src::abstract_arrays`.

#[macro_export]
macro_rules! abstract_arrays_shaped_abstractify {
    ($value:expr, $config:expr $(,)?) => {{ $crate::_src::abstract_arrays::shaped_abstractify($value, $config) }};
}

#[macro_export]
macro_rules! abstract_arrays_masked_array_error {
    () => {{ $crate::_src::abstract_arrays::masked_array_error() }};
}

pub use crate::{
    abstract_arrays_masked_array_error as masked_array_error,
    abstract_arrays_shaped_abstractify as shaped_abstractify,
};
