//! Macro facades for `jax::_src::avals`.

#[macro_export]
macro_rules! avals_shaped {
    ($aval_dtype:expr, $shape:expr $(,)?) => {{ $crate::_src::avals::aval_shaped($aval_dtype, $shape) }};
}

pub use crate::avals_shaped as shaped;
