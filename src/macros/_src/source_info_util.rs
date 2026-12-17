//! Function-like macro forwards for source name-stack metadata.

#[macro_export]
macro_rules! source_info_util_new_name_stack {
    () => {{ $crate::_src::source_info_util::new_name_stack() }};
    ($name:expr $(,)?) => {{ $crate::_src::source_info_util::new_name_stack_with_name($name) }};
}

#[macro_export]
macro_rules! source_info_util_extend_name_stack {
    ($name:expr $(,)?) => {{ $crate::_src::source_info_util::extend_name_stack($name) }};
}

#[macro_export]
macro_rules! source_info_util_set_name_stack {
    ($name_stack:expr $(,)?) => {{ $crate::_src::source_info_util::set_name_stack($name_stack) }};
}

#[macro_export]
macro_rules! source_info_util_transform_name_stack {
    ($name:expr $(,)?) => {{ $crate::_src::source_info_util::transform_name_stack($name) }};
}

#[macro_export]
macro_rules! source_info_util_user_context {
    ($traceback:expr $(,)?) => {{ $crate::_src::source_info_util::user_context($traceback, None) }};
    ($traceback:expr, $name_stack:expr $(,)?) => {{ $crate::_src::source_info_util::user_context($traceback, Some($name_stack)) }};
}

#[macro_export]
macro_rules! source_info_util__summarize_frame {
    ($frame:expr $(,)?) => {{
        let frame = $frame;
        $crate::_src::source_info_util::_summarize_frame(&frame)
    }};
}

pub use crate::{
    source_info_util__summarize_frame as _summarize_frame,
    source_info_util_extend_name_stack as extend_name_stack,
    source_info_util_new_name_stack as new_name_stack,
    source_info_util_set_name_stack as set_name_stack,
    source_info_util_transform_name_stack as transform_name_stack,
    source_info_util_user_context as user_context,
};
