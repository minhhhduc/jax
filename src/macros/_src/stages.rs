//! Macro facades for `jax::_src::stages`.

#[macro_export]
macro_rules! stages_make_args_info {
    ($in_tree:expr, $in_avals:expr, $donate_argnums:expr $(,)?) => {{ $crate::_src::stages::make_args_info($in_tree, $in_avals, $donate_argnums) }};
}

pub use crate::stages_make_args_info as make_args_info;
