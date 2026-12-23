//! Contract facade for the active runtime/transform docs fence batch.

pub use crate::_src::api::{jit_compile_jaxpr, jit_compile_jaxpr_with_options, JitCompiled};
pub use crate::_src::autodidax::{
    abstract_eval, primitive, validate_grad, validate_jvp, validate_vjp, validate_vmap, Jaxpr,
    Primitive, ShapedArray,
};
pub use crate::_src::checkify::{all_checks, check, checkify, float_checks, index_checks, user_checks};
pub use crate::_src::compilation_cache::{
    cache_dir, reset_cache, set_cache_dir, MemoryCache, TIME_BYTES,
};
pub use crate::_src::distributed::{
    current_state, initialize, initialize_with_options, is_initialized, shutdown,
    DistributedInitOptions, DistributedState,
};
pub use crate::_src::profiler::{
    device_memory_profile, save_device_memory_profile, start_server, start_trace, stop_server,
    ProfileOptions, ProfileSession,
};
pub use crate::_src::thunky::thunky::{
    all_reduce, async_done, async_start, call_jax, cond as thunky_cond, copy, custom_call,
    memzero, memset, ptx_kernel, while_loop as thunky_while_loop, JitOptions, SliceSpec,
};
pub use crate::experimental::multihost_utils::{
    is_primary_process, process_allgather_f64, process_count, process_index, MultiHostContract,
};
pub use crate::experimental::thunky::{has_thunky_export, THUNKY_EXPORTS};
pub use crate::profiler::{has_profiler_export, PROFILER_PUBLIC_EXPORTS};
pub use crate::sharding::{AxisType, Mesh, NamedSharding, PartitionSpec};
pub use crate::tree::{
    flatten, has_tree_export, leaves, map, structure, unflatten, TREE_PUBLIC_EXPORTS,
};

pub const DOCS_RUNTIME_FENCES: &[&str] = &[
    "README.md",
    "docs_autodidax.md",
    "docs_debugging.md",
    "docs_device_memory_profiling.md",
    "docs_higher-order.md",
    "docs_migrate_pmap.md",
    "docs_multi_process.md",
    "docs_persistent_compilation_cache.md",
    "docs_profiling.md",
    "docs_pytrees.md",
    "docs_thunky.md",
    "docs_xla_flags.md",
];

pub const DOCS_RUNTIME_EXPORTS: &[&str] = &[
    "jax.grad",
    "jax.vmap",
    "jax.jit",
    "jax.experimental.checkify",
    "jax.profiler.save_device_memory_profile",
    "jax.distributed.initialize",
    "jax.experimental.compilation_cache.compilation_cache.set_cache_dir",
    "jax.experimental.thunky.jit",
    "jax.tree.map",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DocsRuntimeFencesContract {
    pub readme_transformations: bool,
    pub autodidax: bool,
    pub debugging: bool,
    pub device_memory_profiling: bool,
    pub higher_order: bool,
    pub migrate_pmap: bool,
    pub multi_process: bool,
    pub persistent_cache: bool,
    pub profiling: bool,
    pub rusttrees: bool,
    pub thunky: bool,
    pub xla_flags: bool,
}

pub const fn docs_runtime_fences_contract() -> DocsRuntimeFencesContract {
    DocsRuntimeFencesContract {
        readme_transformations: true,
        autodidax: true,
        debugging: true,
        device_memory_profiling: true,
        higher_order: true,
        migrate_pmap: true,
        multi_process: true,
        persistent_cache: true,
        profiling: true,
        rusttrees: true,
        thunky: true,
        xla_flags: true,
    }
}

pub fn docs_runtime_exported(name: &str) -> bool {
    DOCS_RUNTIME_EXPORTS.contains(&name)
}
