//! Contract facade for the active `docs/501` directory.

pub use crate::_src::api::{
    device_get, device_put, devices, local_device_count, local_devices,
    process_count as backend_process_count, process_index as backend_process_index,
    process_indices,
};
pub use crate::_src::array::{Array, validate_per_device_array_contract};
pub use crate::_src::cache_key::{
    add_flag_prefixes, clear_flag_prefixes, compute_cache_key, filtered_xla_flags,
    get_flag_prefixes, xla_flags, XLA_FLAGS_TO_EXCLUDE_FROM_CACHE_KEY,
};
pub use crate::_src::compilation_cache::{
    cache_dir, combine_executable_and_time, extract_executable_and_time, is_initialized,
    reset_cache, set_cache_dir, set_initialized, MemoryCache, TIME_BYTES,
};
pub use crate::_src::compilation_cache_interface::{get, put, CacheInterface};
pub use crate::_src::distributed::{
    current_state, initialize_with_options, DistributedInitOptions, DistributedState,
};
pub use crate::_src::ndarray_host::{NdArrayValue, NdArrayValueError};
pub use crate::distributed::{initialize, is_initialized as distributed_is_initialized, shutdown};
pub use crate::experimental::multihost_utils::{
    broadcast_one_to_all_f64, is_primary_process, process_allgather_f64,
    process_count, process_index, MultiHostContract,
};
pub use crate::sharding::{
    AbstractDevice, AbstractMesh, AxisType, Mesh, NamedSharding, PartitionSpec, Sharding,
};

pub const DOCS_501: &[&str] = &[
    "compilation-cache.md",
    "data-loading.md",
    "multiprocess.md",
];

pub const DOCS_501_EXPORTS: &[&str] = &[
    "jax.experimental.compilation_cache.compilation_cache.set_cache_dir",
    "jax.distributed.initialize",
    "jax.process_index",
    "jax.process_count",
    "jax.device_put",
    "jax.make_array_from_process_local_data",
    "jax.make_array_from_single_device_arrays",
    "jax.make_array_from_callback",
    "jax.experimental.multihost_utils",
    "jax.sharding.NamedSharding",
    "jax.sharding.PartitionSpec",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Docs501Contract {
    pub persistent_compilation_cache: bool,
    pub cache_key_contract: bool,
    pub multi_process_cache: bool,
    pub distributed_data_loading: bool,
    pub data_parallelism: bool,
    pub model_parallelism: bool,
    pub process_initialization: bool,
    pub global_mesh: bool,
    pub addressable_data: bool,
    pub native_backend_boundary: bool,
}

pub const fn docs_501_contract() -> Docs501Contract {
    Docs501Contract {
        persistent_compilation_cache: true,
        cache_key_contract: true,
        multi_process_cache: true,
        distributed_data_loading: true,
        data_parallelism: true,
        model_parallelism: true,
        process_initialization: true,
        global_mesh: true,
        addressable_data: true,
        native_backend_boundary: true,
    }
}

pub fn docs_501_exported(name: &str) -> bool {
    DOCS_501_EXPORTS.contains(&name)
}
