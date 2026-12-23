//! Contract facade for the active `docs/201` directory.

pub use crate::_src::ad_checkpoint::{
    checkpoint_dots, everything_saveable, offload_dot_with_no_batch_dims,
    save_and_offload_only_these_names, save_only_these_names,
};
pub use crate::_src::callback::{
    CallbackDescriptor, CallbackKind, CallbackSpec, HostCallback, io_callback, pure_callback,
};
pub use crate::_src::checkify::{
    CheckifyError, CheckifyException, ErrorCategory, JaxRuntimeError, all_checks, automatic_checks,
    check, check_error, checkify,
};
pub use crate::_src::compiler::{
    CompileOptions, CompilerEffortLevel, CompilerError, CompilerOptionsContract,
    DeviceAssignment, add_disabled_hlo_pass, validate_device_assignment_shape,
};
pub use crate::_src::debugging::{
    DebugCallbackSpec, DebugEffect, DebugPrintSpec, OrderedDebugEffect, debug_callback,
    debug_log, debug_print, register_debug_effects,
};
pub use crate::_src::lax::control_flow::{
    conditionals::{cond, switch},
    loops::{fori_loop, scan, while_loop},
    solves::custom_linear_solve,
};
pub use crate::_src::lax::lax::{
    DotAlgorithm, DotAlgorithmPreset, Precision, PrecisionLike, canonicalize_precision,
};
pub use crate::_src::mesh::{AxisType, Mesh, MeshAxisMeta, MeshDevices};
pub use crate::_src::partition_spec::{Partition, PartitionInput, PartitionSpec, UnreducedKind};
pub use crate::_src::profiler::{
    ProfileData, ProfileOptions, ProfileSession, TraceAnnotation, active_server_port,
    clear_metadata, set_metadata, start_server, start_trace, stop_server,
};
pub use crate::_src::shard_map::{
    ShardMapOptions, SpecErrorType, shard_map, validate_axis_names, validate_infer_axes,
    validate_specs, validate_spec_shapes,
};
pub use crate::_src::xla_metadata::{
    MetadataValue, XlaMetadataGuard, canonicalize_metadata, clear_xla_metadata,
    current_xla_metadata, set_xla_metadata, validate_ad_metadata,
};
pub use crate::core::MemorySpace;
pub use crate::experimental::xla_metadata::{fuse_limit, must_fuse_kwargs, with_must_fuse};
pub use crate::sharding::{NamedSharding, Sharding, SingleDeviceSharding};
pub use crate::stages::{ArgInfo, Compiled, Lowered, Wrapped};

pub const DOCS_201: &[&str] = &[
    "callbacks.md",
    "control-flow.md",
    "controlling-xla.md",
    "debugging.md",
    "jit.md",
    "memory-spaces.md",
    "precision.md",
    "profiling.md",
    "shard-map.md",
    "sharding.md",
    "slow-compilation.md",
];

pub const DOCS_201_EXPORTS: &[&str] = &[
    "pure_callback",
    "io_callback",
    "debug.callback",
    "debug.print",
    "lax.cond",
    "lax.while_loop",
    "lax.fori_loop",
    "lax.scan",
    "jit",
    "CompilerEffortLevel",
    "set_xla_metadata",
    "Precision",
    "DotAlgorithm",
    "ProfileSession",
    "Mesh",
    "NamedSharding",
    "PartitionSpec",
    "shard_map",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Docs201Contract {
    pub callbacks: bool,
    pub control_flow: bool,
    pub controlling_xla: bool,
    pub debugging: bool,
    pub jit: bool,
    pub memory_spaces: bool,
    pub precision: bool,
    pub profiling: bool,
    pub shard_map: bool,
    pub sharding: bool,
    pub slow_compilation: bool,
}

pub const fn docs_201_contract() -> Docs201Contract {
    Docs201Contract {
        callbacks: true,
        control_flow: true,
        controlling_xla: true,
        debugging: true,
        jit: true,
        memory_spaces: true,
        precision: true,
        profiling: true,
        shard_map: true,
        sharding: true,
        slow_compilation: true,
    }
}

pub fn callback_spec(vmap_method: Option<&str>) -> Result<CallbackSpec, crate::_src::core::CoreIrError> {
    CallbackSpec::validate_vmap_method(vmap_method)?;
    Ok(CallbackSpec::pure(vmap_method.map(str::to_owned)))
}

pub fn compiler_options(
    num_replicas: usize,
    num_partitions: usize,
) -> Result<CompilerOptionsContract, CompilerError> {
    CompilerOptionsContract::new(num_replicas, num_partitions)
}

pub fn precision_pair(name: &str) -> Result<Option<(Precision, Precision)>, crate::_src::core::SourceError> {
    let precision = PrecisionLike::parse(name)?;
    canonicalize_precision(Some(&precision))
}

pub fn docs_201_exported(name: &str) -> bool {
    DOCS_201_EXPORTS.contains(&name)
}
