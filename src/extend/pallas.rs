//! Port of `jax/extend/pallas.py` (re-exporting `jax.pallas`).
pub use crate::_src::pallas::core::{GridMapping, register_lowering_rule};
pub use crate::pallas::*;

pub const PALLAS_PUBLIC_EXPORTS: &[&str] = &["GridMapping", "register_lowering_rule"];

pub fn has_pallas_export(name: &str) -> bool {
    PALLAS_PUBLIC_EXPORTS.contains(&name)
}
