//! Public Pallas kernel namespace following `jax/pallas`.

use crate::_src::core::CoreIrError;

pub mod fuser;
pub mod mosaic_gpu;
pub mod tpu;
pub mod tpu_sc;

pub use crate::_src::indexing::{Slice, ds, dslice};
pub use crate::_src::pallas::core::{
    BlockDim, BlockSpec, Buffered, CompilerParams, CostEstimate, GridSpec, MemoryRef, MemorySpace,
    NO_BLOCK_SPEC, NoBlockSpec, RevisitMode, Semaphore, debug_check, debug_checks_enabled, pad_ref,
    poison_buffers_enabled,
};
pub use crate::_src::pallas::cost_estimate::estimate_cost;
pub use crate::_src::pallas::helpers::{
    empty, empty_like, empty_ref_like, kernel, select_ref, when, with_scoped,
};
pub use crate::_src::pallas::primitives::{
    debug_print, get_global_abstract_eval, multiple_of, num_programs, program_id,
    run_scoped_abstract_eval,
};
pub use crate::_src::pallas::utils::{align_to, cdiv, next_power_of_2, strides_from_shape};
pub use crate::_src::state::primitives::broadcast_to;

pub use BlockDim::{Blocked, BoundedSlice, Element, Indirect, Squeezed};

#[allow(non_upper_case_globals)]
pub const no_block_spec: NoBlockSpec = NO_BLOCK_SPEC;
#[allow(non_upper_case_globals)]
pub const squeezed: BlockDim = BlockDim::Squeezed;
#[allow(non_camel_case_types)]
pub type semaphore = Semaphore;

/// Public aliases from the source module.
pub const ANY: MemorySpace = MemorySpace::Any;
pub const HOST: crate::_src::core::MemorySpace = crate::_src::core::MemorySpace::Host;

/// Rust setter for the source configuration state `enable_debug_checks`.
pub fn enable_debug_checks(enabled: bool) {
    crate::_src::pallas::core::set_debug_checks(enabled);
}

/// Rust setter for the source configuration state `enable_poison_buffers`.
pub fn enable_poison_buffers(enabled: bool) {
    crate::_src::pallas::core::set_poison_buffers(enabled);
}

/// Run a body under the source `pallas_export_experimental` context boundary.
pub fn pallas_export_experimental<T>(dynamic_shapes: bool, body: impl FnOnce() -> T) -> T {
    let _ = dynamic_shapes;
    body()
}

/// Native lowering remains an explicit provider boundary; Pallas validation is
/// implemented in the Rust modules re-exported above.
pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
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
