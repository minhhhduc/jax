//! Source translation of `jax/_src/pallas/mosaic/sc_lowering.py`
//! (SparseCore kernel type registration constants).

use crate::_src::pallas::mosaic::core::CoreType;

/// Kernel types registered for SparseCore lowering rules.
pub const SC_KERNEL_TYPES: [CoreType; 2] = [
    CoreType::ScScalarSubcore,
    CoreType::ScVectorSubcore,
];
