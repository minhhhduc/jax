//! Function-like macro forwards for public source-info helpers.

pub use crate::{
    source_info_util_current as current, source_info_util_current_name_stack as current_name_stack,
    source_info_util_extend_name_stack as extend_name_stack,
    source_info_util_new_name_stack as new_name_stack,
    source_info_util_new_source_info as new_source_info,
    source_info_util_register_exclusion as register_exclusion,
    source_info_util_reset_name_stack as reset_name_stack,
    source_info_util_set_name_stack as set_name_stack, source_info_util_summarize as summarize,
    source_info_util_transform_name_stack as transform_name_stack,
    source_info_util_user_context as user_context,
};
