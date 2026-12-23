//! Contract manifest for the canonical embedded documentation fences.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OpaqueGroup {
    pub source_group: &'static str,
    pub files: usize,
    pub rust_boundary: &'static str,
}

pub const CANONICAL_OPAQUE_TOTAL_FILES: usize = 370;
pub const CANONICAL_OPAQUE_MAPPED_FILES: usize = 359;
pub const CANONICAL_OPAQUE_BLOCKED_FILES: usize = 11;

pub const CANONICAL_OPAQUE_GROUPS: &[OpaqueGroup] = &[
    OpaqueGroup { source_group: "docs_101/default_dtypes", files: 1, rust_boundary: "docs::docs_101" },
    OpaqueGroup { source_group: "docs_301/hijax", files: 7, rust_boundary: "docs::docs_301 + docs::hijax_*" },
    OpaqueGroup { source_group: "docs_401/ffi", files: 9, rust_boundary: "docs::docs_401 + docs::notebooks::cute_dsl_jax" },
    OpaqueGroup { source_group: "docs_601/autodidax", files: 6, rust_boundary: "docs::docs_runtime_fences + _src::autodidax" },
    OpaqueGroup { source_group: "docs_501/export", files: 68, rust_boundary: "docs::docs_501 + export" },
    OpaqueGroup { source_group: "jaxlib/mlir", files: 2, rust_boundary: "jaxlib::mlir::_mlir_libs" },
    OpaqueGroup { source_group: "docs/jep", files: 31, rust_boundary: "docs::jep" },
    OpaqueGroup { source_group: "embedded/notebooks", files: 92, rust_boundary: "docs::notebooks + docs::notebooks_remaining" },
    OpaqueGroup { source_group: "docs/pallas", files: 98, rust_boundary: "docs::pallas + pallas" },
    OpaqueGroup { source_group: "docs/runtime_frontend", files: 45, rust_boundary: "docs::docs_201 + docs::docs_debugging + docs::docs_fences_frontend + docs::docs_runtime_fences" },
];

pub const BLOCKED_SOURCE_GROUPS: &[(&str, usize, &str)] = &[
    ("jax_experimental/jax2tf", 11, "TensorFlow runtime remains required"),
];

pub const NATIVE_BOUNDARIES: &[&str] = &[
    "jax.jit.trace.lower.compile",
    "jax.export.export",
    "jax.ShapeDtypeStruct",
    "jax.debug.print",
    "jax.experimental.checkify",
    "jax.experimental.pallas.pallas_call",
    "jax.sharding.NamedSharding",
    "jax.random.key",
    "jax.ffi.register_ffi_target",
];

pub fn has_boundary(name: &str) -> bool {
    NATIVE_BOUNDARIES.contains(&name)
}
