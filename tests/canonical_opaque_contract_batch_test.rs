use jax::docs::canonical_opaque as opaque;

#[test]
fn canonical_opaque_inventory_has_explicit_mapped_and_blocked_counts() {
    assert_eq!(opaque::CANONICAL_OPAQUE_GROUPS.iter().map(|group| group.files).sum::<usize>(), opaque::CANONICAL_OPAQUE_MAPPED_FILES);
    assert_eq!(opaque::CANONICAL_OPAQUE_MAPPED_FILES + opaque::CANONICAL_OPAQUE_BLOCKED_FILES, opaque::CANONICAL_OPAQUE_TOTAL_FILES);
    assert_eq!(opaque::BLOCKED_SOURCE_GROUPS.iter().map(|group| group.1).sum::<usize>(), opaque::CANONICAL_OPAQUE_BLOCKED_FILES);
    assert_eq!(opaque::CANONICAL_OPAQUE_GROUPS.len(), 10);
}

#[test]
fn canonical_opaque_groups_reuse_existing_frontend_facades() {
    assert!(jax::docs::docs_101::docs_101_exported("DType"));
    assert!(jax::docs::docs_201::docs_201_exported("jit"));
    assert!(jax::docs::docs_301::docs_301_exported("custom_jvp"));
    assert!(jax::docs::docs_401::docs_401_exported("jax.export"));
    assert!(jax::docs::docs_501::docs_501_exported("jax.distributed.initialize"));
    assert!(jax::docs::docs_debugging::docs_debugging_exported("jax.debug.print"));
    assert!(jax::docs::docs_fences_frontend::docs_fences_frontend_exported("jax.jit.trace.lower.compile"));
    assert!(jax::docs::docs_runtime_fences::docs_runtime_exported("jax.jit"));
    assert!(jax::docs::jep::JEP_EXPORTS.contains(&"promote_types"));
    assert!(jax::_src::autodidax::primitive("add").is_some());
    assert!(jax::export::has_export_export("export"));
    assert!(jax::docs::pallas::NOTEBOOK_EXPORTS.contains(&"pallas_call"));
}

#[test]
fn canonical_opaque_native_boundary_names_are_not_kernel_rewrites() {
    for name in opaque::NATIVE_BOUNDARIES {
        assert!(opaque::has_boundary(name));
    }
    assert!(opaque::has_boundary("jax.experimental.pallas.pallas_call"));
    assert!(!opaque::has_boundary("jax2tf.convert"));
}
