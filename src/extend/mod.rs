//! Public extension APIs following `jax.extend`.

pub mod backend;
pub mod core;
pub mod ifrt_programs;
pub mod linear_util;
pub mod lowering;
pub mod mlir;
pub mod pallas;
pub mod random;
pub mod sharding;
pub mod source_info_util;
pub mod xla;

/// Names exported by the pinned `jax.extend` package.
pub const EXTEND_PUBLIC_EXPORTS: &[&str] = &[
    "backend",
    "core",
    "ifrt_programs",
    "linear_util",
    "lowering",
    "mlir",
    "pallas",
    "random",
    "sharding",
    "source_info_util",
    "xla",
];

pub fn has_extend_export(name: &str) -> bool {
    EXTEND_PUBLIC_EXPORTS.contains(&name)
}
