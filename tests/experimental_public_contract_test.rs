use jax::{_src::core::CoreIrError, experimental};

#[test]
fn experimental_root_reexports_source_contracts() {
    assert!(experimental::has_experimental_export("io_callback"));
    assert!(experimental::has_experimental_export("primal_tangent_dtype"));
    assert!(experimental::has_experimental_export("EArray"));
    assert!(!experimental::has_experimental_export("jax2tf"));
}

#[test]
fn experimental_hijax_inventory_preserves_source_names() {
    assert!(experimental::hijax::has_hijax_export("HiPrim"));
    assert!(experimental::hijax::has_hijax_export("GradAccum"));
    assert!(experimental::hijax::has_hijax_export("vmap_rule"));
    assert!(experimental::hijax::has_hijax_export("TransformedRef"));
}

#[test]
fn experimental_unimplemented_hijax_frontier_is_explicit() {
    assert!(matches!(
        experimental::hijax::native_boundary("HiPrim"),
        CoreIrError::UnsupportedProvider { operation: "HiPrim" }
    ));
}
