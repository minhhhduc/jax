//! Function-like forwards for `jax._src.test_util`.

#[macro_export]
macro_rules! initialize_event_listener {
    () => {{ $crate::_src::test_util::initialize_event_listener() }};
}

#[macro_export]
macro_rules! event_listener {
    ($name:expr, $args:expr $(,)?) => {{ $crate::_src::test_util::event_listener($name, $args) }};
}

#[macro_export]
macro_rules! count_events {
    ($event:expr $(,)?) => {{ $crate::_src::test_util::count_events($event) }};
}

#[macro_export]
macro_rules! count_device_put {
    () => {{ $crate::_src::test_util::count_device_put() }};
}

#[macro_export]
macro_rules! count_device_put_fast_path_hit {
    () => {{ $crate::_src::test_util::count_device_put_fast_path_hit() }};
}

#[macro_export]
macro_rules! count_pjit_cpp_cache_miss {
    () => {{ $crate::_src::test_util::count_pjit_cpp_cache_miss() }};
}
#[macro_export]
macro_rules! count_jit_tracing_cache_miss {
    () => {{ $crate::_src::test_util::count_jit_tracing_cache_miss() }};
}
#[macro_export]
macro_rules! count_aot_jit_cpp_cache_miss {
    () => {{ $crate::_src::test_util::count_aot_jit_cpp_cache_miss() }};
}
#[macro_export]
macro_rules! count_jit_and_pmap_lowerings {
    () => {{ $crate::_src::test_util::count_jit_and_pmap_lowerings() }};
}
#[macro_export]
macro_rules! count_jit_compilation_cache_miss {
    () => {{ $crate::_src::test_util::count_jit_compilation_cache_miss() }};
}
#[macro_export]
macro_rules! count_compilation_after_persistent_cache_miss {
    () => {{ $crate::_src::test_util::count_compilation_after_persistent_cache_miss() }};
}
#[macro_export]
macro_rules! count_jax_array_shard_arg_calls {
    () => {{ $crate::_src::test_util::count_jax_array_shard_arg_calls() }};
}
#[macro_export]
macro_rules! count_infer_params_cache_miss {
    () => {{ $crate::_src::test_util::count_infer_params_cache_miss() }};
}

#[macro_export]
macro_rules! count_subjaxpr_to_hlo_conversion {
    ($name:expr $(,)?) => {{ $crate::_src::test_util::count_subjaxpr_to_hlo_conversion($name) }};
}

#[macro_export]
macro_rules! collect_lowered_jaxprs {
    () => {{ $crate::_src::test_util::collect_lowered_jaxprs() }};
}

pub use crate::{
    collect_lowered_jaxprs, count_aot_jit_cpp_cache_miss,
    count_compilation_after_persistent_cache_miss, count_device_put,
    count_device_put_fast_path_hit, count_events, count_infer_params_cache_miss,
    count_jax_array_shard_arg_calls, count_jit_and_pmap_lowerings,
    count_jit_compilation_cache_miss, count_jit_tracing_cache_miss, count_pjit_cpp_cache_miss,
    count_subjaxpr_to_hlo_conversion, event_listener, initialize_event_listener,
};
