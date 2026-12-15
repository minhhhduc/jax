//! Function-like macro facades for `jax._src.traceback_util`.

#[macro_export]
macro_rules! traceback_util_register_exclusion {
    ($path:expr $(,)?) => {{ $crate::_src::traceback_util::register_exclusion($path) }};
}

#[macro_export]
macro_rules! traceback_util_include_filename {
    ($filename:expr $(,)?) => {{ $crate::_src::traceback_util::include_filename($filename) }};
}

#[macro_export]
macro_rules! traceback_util_filter_traceback {
    ($frames:expr $(,)?) => {{ $crate::_src::traceback_util::filter_traceback($frames) }};
}

#[macro_export]
macro_rules! traceback_util_api_boundary {
    ($mode:expr, $frames:expr, $f:expr $(,)?) => {{ $crate::_src::traceback_util::api_boundary($mode, $frames, $f) }};
}

pub use crate::{
    traceback_util_api_boundary as api_boundary,
    traceback_util_filter_traceback as filter_traceback,
    traceback_util_include_filename as include_filename,
    traceback_util_register_exclusion as register_exclusion,
};
