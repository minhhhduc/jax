//! Rust translation of JAX 0.12.1.
pub extern crate inventory;
extern crate self as jax;
pub mod _src;
pub mod ad_checkpoint;
pub mod api;
pub mod api_util;
mod array;
pub mod avals;
pub mod collect_profile;
pub mod config;
pub mod core;
pub mod custom_batching;
pub mod custom_derivatives;
pub mod debug;
pub mod distributed;
pub mod dlpack;
pub mod docs;
pub mod dtypes;
pub mod errors;
pub mod example_libraries;
pub mod experimental;
pub mod export;
pub mod extend;
pub mod ffi;
pub mod flatten_util;
pub mod image;
pub mod interpreters;
pub mod jax_plugins;
pub mod lax;
pub mod lib {
    use crate::_src::core::CoreIrError;

    /// Source `jax.lib.__version__`.
    #[allow(non_upper_case_globals)]
    pub const __version__: &str = crate::version::VERSION;

    pub const LIB_PUBLIC_EXPORTS: &[&str] = &["__version__"];

    pub fn has_lib_export(name: &str) -> bool {
        LIB_PUBLIC_EXPORTS.contains(&name)
    }

    pub fn native_boundary(operation: &'static str) -> CoreIrError {
        CoreIrError::UnsupportedProvider { operation }
    }
}
pub mod macros;
pub mod monitoring;
pub mod nn;
pub mod pmap;
pub mod thunky;
pub mod numpy;
pub mod ops;
pub mod pallas;
pub mod profiler;
pub mod random;
pub mod r#ref;
pub mod scipy;
pub mod sharding;
pub mod stages;
pub mod test_util;
pub mod tools;
pub mod tree;
pub mod tree_util;
pub mod typing;
pub mod version;

pub use _src::api::{
    CustomJvp, CustomVjp, GradFn, GradOptions, JaxCallable, JitCompiled, JitFn, JitOptions,
    PJRT_CPU_PLUGIN_PATH_ENV, RematFn, RematOptions, ValueAndGradFn, VjpPullback, VmapFn,
    VmapOptions, custom_jvp, custom_vjp, default_backend, default_cpu_backend, device_count,
    devices, eval_shape, jit_compile_jaxpr, jit_compile_jaxpr_with_options, jvp,
    local_device_count, local_devices, make_jaxpr, process_index, trace_to_jaxpr, vjp,
};
pub use _src::core_ops::{JaxExpr, JaxValue, jax_val};
pub use _src::shard_map::{ShardMap, ShardMapOptions, shard_map};
pub use api::{
    ArrayTree, CustomGradient, DeviceArrayRef, IntoShapedAval, block_until_ready, checkpoint,
    checkpoint_with_options, clear_caches, current_default_device, custom_gradient,
    default_device, device_get, disable_jit, eval_shape_array, grad, grad_many, grad_tree,
    grad_with_options, hessian, jacfwd, jacobian, jacrev, jit, jit_with_options, jvp_array,
    make_jaxpr_array, remat, remat_with_options, value_and_grad, value_and_grad_many,
    value_and_grad_tree, value_and_grad_with_options, vjp_array, vmap, vmap_with_options,
};
pub use array::Array;

pub fn device_put(
    client: &jaxlib::pjrt_client::PjrtClient,
    device: &jaxlib::pjrt_client::PjrtDevice,
    host: &_src::ndarray_host::NdArrayValue,
) -> Result<Array, _src::core::CoreIrError> {
    _src::api::device_put(client, device, host).map(Array::from_native)
}

pub fn device_put_default(
    host: &_src::ndarray_host::NdArrayValue,
) -> Result<Array, _src::core::CoreIrError> {
    if let Some(device) = api::current_default_device() {
        return device_put(&device.client(), &device, host);
    }
    _src::api::device_put_default(host).map(Array::from_native)
}
pub use jax_macros::{checkpoint, custom_jvp, custom_vjp, grad, jit, remat, value_and_grad, vmap};

/// Names exported by the baseline `jax` package facade.
pub const JAX_PUBLIC_EXPORTS: &[&str] = &[
    "__version__",
    "__version_info__",
    "Array",
    "tree",
    "typing",
    "config",
    "enable_checks",
    "enable_x64",
    "debug_key_reuse",
    "check_tracer_leaks",
    "checking_leaks",
    "enable_custom_prng",
    "softmax_custom_jvp",
    "debug_nans",
    "debug_infs",
    "log_compiles",
    "no_tracing",
    "no_execution",
    "explain_cache_misses",
    "default_device",
    "default_matmul_precision",
    "default_prng_impl",
    "numpy_dtype_promotion",
    "numpy_rank_promotion",
    "allow_f16_reductions",
    "jax2tf_associative_scan_reductions",
    "legacy_prng_key",
    "threefry_partitionable",
    "array_garbage_collection_guard",
    "transfer_guard",
    "transfer_guard_host_to_device",
    "transfer_guard_device_to_device",
    "transfer_guard_device_to_host",
    "make_user_context",
    "remove_size_one_mesh_axis_from_type",
    "thread_guard",
    "auto_pcast",
    "print_environment_info",
    "Device",
    "typeof",
    "ensure_compile_time_eval",
    "ShapeDtypeStruct",
    "CompilerEffortLevel",
    "effects_barrier",
    "block_until_ready",
    "clear_caches",
    "copy_to_host_async",
    "device_get",
    "device_put",
    "disable_jit",
    "eval_shape",
    "fwd_and_bwd",
    "grad",
    "hessian",
    "jacobian",
    "jacfwd",
    "jacrev",
    "jit",
    "Inline",
    "jvp",
    "linearize",
    "linear_transpose",
    "live_arrays",
    "make_jaxpr",
    "named_call",
    "named_scope",
    "value_and_grad",
    "vjp",
    "vmap",
    "checkpoint",
    "checkpoint_policies",
    "remat",
    "closure_convert",
    "custom_gradient",
    "custom_jvp",
    "custom_vjp",
    "float0",
    "default_backend",
    "device_count",
    "devices",
    "host_count",
    "host_id",
    "host_ids",
    "local_device_count",
    "local_devices",
    "process_count",
    "process_index",
    "process_indices",
    "pmap",
    "pure_callback",
    "ds",
    "NamedSharding",
    "make_mesh",
    "set_mesh",
    "get_mesh",
    "use_abstract_mesh",
    "get_abstract_mesh",
    "P",
    "reshard",
    "shard_map",
    "smap",
    "new_ref",
    "empty_ref",
    "free_ref",
    "freeze",
    "Ref",
    "make_array_from_single_device_arrays",
    "make_array_from_callback",
    "make_array_from_process_local_data",
    "custom_derivatives",
    "custom_batching",
    "api_util",
    "avals",
    "distributed",
    "debug",
    "dlpack",
    "dtypes",
    "errors",
    "export",
    "ffi",
    "image",
    "lax",
    "lib",
    "monitoring",
    "nn",
    "numpy",
    "ops",
    "profiler",
    "random",
    "scipy",
    "sharding",
    "stages",
    "tree_util",
    "Shard",
    "ad",
    "memory",
];

pub fn has_jax_export(name: &str) -> bool {
    JAX_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> crate::_src::core::CoreIrError {
    crate::_src::core::CoreIrError::UnsupportedProvider { operation }
}
