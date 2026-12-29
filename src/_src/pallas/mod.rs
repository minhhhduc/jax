//! Port of `jax/_src/pallas/`.

pub mod core;
pub mod cost_estimate;
pub mod einshape;
pub mod fuser;
pub mod helpers;
pub mod hlo_interpreter;
pub mod mosaic;
pub mod mosaic_gpu;
pub mod mpmd;
pub mod pallas_call;
pub mod pallas_test_util;
pub mod primitives;
pub mod triton;
pub mod utils;

pub use helpers::{KernelBodyMode, validate_kernel_arguments};
pub use hlo_interpreter::initialize_output_values;
pub use mpmd::validate_mpmd_map_inputs;
pub use pallas_call::validate_mesh_grid_shape;
pub use primitives::validate_load_mask_shape;

/// Rust setter for the source configuration state `enable_debug_checks`.
pub fn enable_debug_checks(enabled: bool) {
    core::set_debug_checks(enabled);
}

/// Rust setter for the source configuration state `enable_poison_buffers`.
pub fn enable_poison_buffers(enabled: bool) {
    core::set_poison_buffers(enabled);
}

/// Run a body under the source `pallas_export_experimental` context boundary.
pub fn pallas_export_experimental<T>(dynamic_shapes: bool, body: impl FnOnce() -> T) -> T {
    let _ = dynamic_shapes;
    body()
}

/// Native lowering remains an explicit provider boundary; Pallas validation is
/// implemented in the Rust modules re-exported above.
pub fn native_boundary(operation: &'static str) -> crate::_src::core::CoreIrError {
    crate::_src::core::CoreIrError::UnsupportedProvider { operation }
}

/// Names exported by the pinned `jax.pallas.__init__` facade.
pub const PALLAS_PUBLIC_EXPORTS: &[&str] = &[
    "ANY",
    "HOST",
    "BlockDim",
    "Blocked",
    "BlockSpec",
    "BoundedSlice",
    "Buffered",
    "CompilerParams",
    "CostEstimate",
    "Element",
    "GridSpec",
    "Indirect",
    "MemoryRef",
    "MemorySpace",
    "RevisitMode",
    "Semaphore",
    "Squeezed",
    "align_to",
    "broadcast_to",
    "cdiv",
    "debug_check",
    "debug_print",
    "delay",
    "ds",
    "dslice",
    "empty",
    "empty_like",
    "empty_ref_like",
    "enable_debug_checks",
    "enable_poison_buffers",
    "estimate_cost",
    "get_global",
    "kernel",
    "loop",
    "lower_as_mlir",
    "multiple_of",
    "next_power_of_2",
    "no_block_spec",
    "num_programs",
    "pad_ref",
    "pallas_call",
    "pallas_call_p",
    "pallas_export_experimental",
    "program_id",
    "run_scoped",
    "run_state",
    "select_ref",
    "semaphore",
    "semaphore_read",
    "semaphore_signal",
    "semaphore_wait",
    "Slice",
    "squeezed",
    "strides_from_shape",
    "when",
    "with_scoped",
];

pub fn has_pallas_export(name: &str) -> bool {
    PALLAS_PUBLIC_EXPORTS.contains(&name)
}
