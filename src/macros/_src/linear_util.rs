//! Bang-macro forwards for linear-util debug metadata.

#[macro_export]
macro_rules! linear_util_store {
    () => {{ $crate::_src::linear_util::Store::new() }};
}

#[macro_export]
macro_rules! linear_util_equal_store {
    () => {{ $crate::_src::linear_util::EqualStore::new() }};
}

#[macro_export]
macro_rules! linear_util_merge_linear_aux {
    ($aux1:expr, $aux2:expr $(,)?) => {{ $crate::_src::linear_util::merge_linear_aux($aux1, $aux2) }};
}

#[macro_export]
macro_rules! linear_util_empty_store_value {
    () => {{ $crate::_src::linear_util::empty_store_value() }};
}

#[macro_export]
macro_rules! linear_util__empty_store_value {
    () => {{ $crate::_src::linear_util::_empty_store_value() }};
}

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

#[macro_export]
macro_rules! linear_util_wrap_init {
    ($name:expr, $f:expr, $params:expr, $debug_info:expr $(,)?) => {{ $crate::_src::linear_util::wrap_init($name, $f, $params, $debug_info) }};
}

#[macro_export]
macro_rules! linear_util_annotate {
    ($fun:expr, $in_type:expr $(,)?) => {{ $crate::_src::linear_util::annotate($fun, $in_type) }};
}

pub use crate::{
    linear_util__empty_store_value as _empty_store_value,
    linear_util__missing_debug_info as _missing_debug_info, linear_util_annotate as annotate,
    linear_util_clean_keystr_arg_names as clean_keystr_arg_names,
    linear_util_debug_info as debug_info, linear_util_empty_store_value as empty_store_value,
    linear_util_equal_store as equal_store,
    linear_util_initial_result_paths as initial_result_paths,
    linear_util_merge_linear_aux as merge_linear_aux,
    linear_util_missing_debug_info as missing_debug_info, linear_util_store as store,
    linear_util_wrap_init as wrap_init,
};
