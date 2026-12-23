//! Public source-info helpers following `jax.extend.source_info_util`.
//!
//! The implementation remains in the upstream-shaped internal module.  This
//! facade intentionally reexports only the names present in the pinned public
//! module; traceback context management is still an internal/provider frontier.

pub use crate::_src::source_info_util::{
    NameStack, SourceInfo, current, current_name_stack, extend_name_stack, new_name_stack,
    new_source_info, register_exclusion, reset_name_stack, set_name_stack, summarize,
    transform_name_stack, user_context,
};
