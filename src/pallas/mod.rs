//! Public Pallas kernel namespace following `jax/pallas`.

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
pub use crate::_src::pallas::{
    PALLAS_PUBLIC_EXPORTS, enable_debug_checks, enable_poison_buffers, has_pallas_export,
    native_boundary, pallas_export_experimental,
};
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
