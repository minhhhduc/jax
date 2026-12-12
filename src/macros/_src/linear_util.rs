//! Bang-macro forwards for linear-util debug metadata.

#[macro_export]
macro_rules! linear_util_initial_result_paths {
    () => {{ $crate::_src::linear_util::initial_result_paths() }};
}

#[macro_export]
macro_rules! linear_util_missing_debug_info {
    ($for_what:expr $(,)?) => {{ $crate::_src::linear_util::missing_debug_info($for_what) }};
}

#[macro_export]
macro_rules! linear_util_debug_info {
    ($traced_for:expr, $func_src_info:expr, $arg_names:expr, $result_paths:expr $(,)?) => {{
        $crate::_src::linear_util::debug_info(
            $traced_for,
            $func_src_info,
            $arg_names,
            $result_paths,
        )
    }};
}

#[macro_export]
macro_rules! linear_util__missing_debug_info {
    ($for_what:expr $(,)?) => {{ $crate::_src::linear_util::_missing_debug_info($for_what) }};
}

#[macro_export]
macro_rules! linear_util_clean_keystr_arg_names {
    ($path:expr $(,)?) => {{ $crate::_src::linear_util::clean_keystr_arg_names($path) }};
}

pub use crate::{
    linear_util__missing_debug_info as _missing_debug_info,
    linear_util_clean_keystr_arg_names as clean_keystr_arg_names,
    linear_util_debug_info as debug_info, linear_util_initial_result_paths as initial_result_paths,
    linear_util_missing_debug_info as missing_debug_info,
};
