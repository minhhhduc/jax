//! Function-like macro forwards for source name-stack metadata.

#[macro_export]
macro_rules! source_info_util_new_name_stack {
    () => {{ $crate::_src::source_info_util::new_name_stack() }};
    ($name:expr $(,)?) => {{ $crate::_src::source_info_util::new_name_stack_with_name($name) }};
}

pub use crate::source_info_util_new_name_stack as new_name_stack;
