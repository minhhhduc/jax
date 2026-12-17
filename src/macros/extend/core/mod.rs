//! Function-like macro forwards for public core helpers.

pub use crate::{
    check_jaxpr, find_top_trace, gensym, get_opaque_trace_state, jaxpr_as_fun, jaxprs_in_params,
    nonempty_axis_env, set_current_trace, subjaxprs, take_current_trace,
    unsafe_am_i_under_a_jit as unsafe_am_i_under_a_jit_DO_NOT_USE,
    unsafe_am_i_under_a_vmap as unsafe_am_i_under_a_vmap_DO_NOT_USE,
    unsafe_get_axis_names as unsafe_get_axis_names_DO_NOT_USE,
};
