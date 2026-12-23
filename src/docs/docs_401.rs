//! Contract facade for the active `docs/401` directory.

pub use crate::_src::cute_dsl_jax_kernels::{
    elementwise_add_kernel, fused_bias_relu_kernel, gemm_kernel, launch_elementwise_add,
    launch_fused_bias_relu, launch_gemm, launch_relu, launch_saxpy, launch_vector_add,
    relu_kernel, saxpy_kernel, split_keys, vector_add_kernel, CuteDslError, CuteTensor, ErrorKind,
    KernelDescriptor, KernelKind, KeyStream, LaunchDescriptor, ScalarArgument, SplitKey,
};
pub use crate::_src::ffi::{
    lookup_ffi_target, register_ffi_target, register_ffi_target_default, FfiCallDescriptor,
    FfiCallOptions, DEFAULT_FFI_PLATFORM,
};
pub use crate::_src::ffi_examples::{
    legacy_vmap_call, register_rms_norm_targets, rms_norm_bwd_call, rms_norm_call,
    rms_norm_fwd_call, rms_norm_fwd_outputs, rms_norm_transform_contract,
    sharded_rms_norm_call, target_for_platform, FfiArraySpec, RmsNormTransformContract,
};
pub use crate::docs::notebooks::cute_dsl_jax::{
    notebook_contract as cute_notebook_contract, NotebookContract as CuteNotebookContract,
    NOTEBOOK_EXPORTS as CUTE_NOTEBOOK_EXPORTS,
};
pub use crate::export::{
    symbolic_shape, DisabledSafetyCheck, Exported, ExportedEnvelope, SymbolicScope,
};
pub use crate::sharding::{AbstractDevice, AbstractMesh, AxisType, PartitionSpec};

pub const DOCS_401: &[&str] = &["cute-dsl.md", "ffi.md"];

pub const DOCS_401_EXPORTS: &[&str] = &[
    "jax.ffi.register_ffi_target",
    "jax.ffi.ffi_call",
    "jax.experimental.hijax.HiPrim",
    "cutlass.jax.cutlass_call",
    "cute.kernel",
    "cute.jit",
    "jax.shard_map",
    "jax.export",
    "vmap_method",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Docs401Contract {
    pub ffi_descriptors: bool,
    pub ffi_transform_rules: bool,
    pub platform_selection: bool,
    pub deprecated_vmap_method: bool,
    pub cute_launch_descriptors: bool,
    pub static_scalar_params: bool,
    pub sharding: bool,
    pub export: bool,
    pub native_kernel_boundary: bool,
}

pub const fn docs_401_contract() -> Docs401Contract {
    Docs401Contract {
        ffi_descriptors: true,
        ffi_transform_rules: true,
        platform_selection: true,
        deprecated_vmap_method: true,
        cute_launch_descriptors: true,
        static_scalar_params: true,
        sharding: true,
        export: true,
        native_kernel_boundary: true,
    }
}

pub fn docs_401_exported(name: &str) -> bool {
    DOCS_401_EXPORTS.contains(&name)
}
