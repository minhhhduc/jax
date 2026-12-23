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
macro_rules! source_info_util_current {
    () => {{ $crate::_src::source_info_util::current() }};
}

#[macro_export]
macro_rules! source_info_util_current_name_stack {
    () => {{ $crate::_src::source_info_util::current_name_stack() }};
}

#[macro_export]
macro_rules! source_info_util_new_source_info {
    () => {{ $crate::_src::source_info_util::new_source_info() }};
}

#[macro_export]
macro_rules! source_info_util_has_user_context {
    ($error:expr $(,)?) => {{
        let error = $error;
        $crate::_src::source_info_util::has_user_context(error)
    }};
}

#[macro_export]
macro_rules! source_info_util_register_exclusion {
    ($path:expr $(,)?) => {{ $crate::_src::source_info_util::register_exclusion($path) }};
}

#[macro_export]
macro_rules! source_info_util_register_inclusion {
    ($path:expr $(,)?) => {{ $crate::_src::source_info_util::register_inclusion($path) }};
}

#[macro_export]
macro_rules! source_info_util_is_user_filename {
    ($filename:expr $(,)?) => {{ $crate::_src::source_info_util::is_user_filename($filename) }};
}

#[macro_export]
macro_rules! source_info_util_reset_name_stack {
    () => {{ $crate::_src::source_info_util::reset_name_stack() }};
}

#[macro_export]
macro_rules! source_info_util_summarize {
    ($source_info:expr $(,)?) => {{
        let source_info = $source_info;
        $crate::_src::source_info_util::summarize(source_info, 1)
    }};
    ($source_info:expr, $num_frames:expr $(,)?) => {{
        let source_info = $source_info;
        let num_frames = $num_frames;
        $crate::_src::source_info_util::summarize(source_info, num_frames)
    }};
}

#[macro_export]
macro_rules! source_info_util_summarize_frames {
    ($frames:expr, $num_frames:expr $(,)?) => {{ $crate::_src::source_info_util::summarize_frames($frames, $num_frames) }};
}

#[macro_export]
macro_rules! source_info_util__summarize_frame {
    ($frame:expr $(,)?) => {{
        let frame = $frame;
        $crate::_src::source_info_util::_summarize_frame(&frame)
    }};
}

pub use crate::{
    source_info_util__summarize_frame as _summarize_frame, source_info_util_current as current,
    source_info_util_current_name_stack as current_name_stack,
    source_info_util_extend_name_stack as extend_name_stack,
    source_info_util_has_user_context as has_user_context,
    source_info_util_is_user_filename as is_user_filename,
    source_info_util_new_name_stack as new_name_stack,
    source_info_util_new_source_info as new_source_info,
    source_info_util_register_exclusion as register_exclusion,
    source_info_util_register_inclusion as register_inclusion,
    source_info_util_reset_name_stack as reset_name_stack,
    source_info_util_set_name_stack as set_name_stack, source_info_util_summarize as summarize,
    source_info_util_summarize_frames as summarize_frames,
    source_info_util_transform_name_stack as transform_name_stack,
    source_info_util_user_context as user_context,
};
