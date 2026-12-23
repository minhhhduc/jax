use jax::docs::docs_fences_frontend as docs;

#[test]
fn docs_fences_frontend_contract_covers_all_selected_subtrees() {
    let contract = docs::docs_fences_frontend_contract();
    assert!(contract.aot && contract.buffer_donation && contract.control_flow);
    assert!(contract.external_callbacks && contract.ffi && contract.gpu_performance_tips);
    assert!(contract.internals_constants && contract.pallas_debugging);
    assert_eq!(docs::DOCS_FENCES_FRONTEND.len(), 8);
    assert!(docs::docs_fences_frontend_exported("donate_argnums"));
    assert!(docs::docs_fences_frontend_exported("jax.ffi.register_ffi_target"));
    assert!(docs::docs_fences_frontend_exported("pl.debug_check"));
}

#[test]
fn docs_fences_frontend_reuses_boundary_validation() {
    assert_eq!(docs::cond(false, |_| 3_u32, |_| 7_u32, 0), 7);
    assert_eq!(docs::fori_loop(0, 3, |i, value| value + i, 0), 3);
    assert_eq!(docs::rebase_donate_argnums(&[1], &[0]).unwrap(), vec![0]);
    assert!(docs::validate_device_put_options(false, None).is_ok());

    let mut ffi = docs::FfiCallOptions::new("rms_norm");
    ffi.set_vmap_method(Some("broadcast_all")).unwrap();
    let descriptor = ffi.descriptor(1, 1, None, None, vec![]).unwrap();
    assert_eq!(descriptor.options.target_name, "rms_norm");
    docs::register_ffi_target_default("docs-rms");
    assert_eq!(docs::lookup_ffi_target("docs-rms").as_deref(), Some("cpu"));
}

#[test]
fn docs_fences_frontend_keeps_callback_profiler_and_pallas_exports() {
    assert!(docs::CallbackSpec::validate_vmap_method(Some("broadcast_all")).is_ok());
    assert!(docs::CallbackSpec::validate_vmap_method(Some("invalid")).is_err());
    assert!(docs::has_ffi_export("ffi_call"));
    assert!(docs::has_pallas_export("debug_check"));
    assert!(docs::PALLAS_PUBLIC_EXPORTS.contains(&"pallas_call"));
    assert!(docs::FFI_PUBLIC_EXPORTS.contains(&"register_ffi_target"));
}
