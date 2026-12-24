use jax::docs::docs_runtime_fences as docs;

#[test]
fn docs_runtime_fences_contract_covers_all_selected_roots() {
    let contract = docs::docs_runtime_fences_contract();
    assert!(contract.readme_transformations && contract.autodidax && contract.debugging);
    assert!(contract.device_memory_profiling && contract.higher_order && contract.migrate_pmap);
    assert!(contract.multi_process && contract.persistent_cache && contract.profiling);
    assert!(contract.rusttrees && contract.thunky && contract.xla_flags);
    assert_eq!(docs::DOCS_RUNTIME_FENCES.len(), 12);
    assert!(docs::docs_runtime_exported("jax.experimental.thunky.jit"));
    assert!(docs::docs_runtime_exported("jax.distributed.initialize"));
}

#[test]
fn docs_runtime_fences_reuses_transform_tree_cache_and_thunky_contracts() {
    assert_eq!(docs::primitive("add").unwrap().name(), "add");
    assert!(docs::has_thunky_export("custom_call"));
    assert!(docs::has_profiler_export("save_device_memory_profile"));
    assert!(docs::has_tree_export("map"));
    assert!(docs::TREE_PUBLIC_EXPORTS.contains(&"structure"));

    docs::set_cache_dir("docs-runtime-cache");
    assert_eq!(
        docs::cache_dir().as_deref().and_then(|path| path.to_str()),
        Some("docs-runtime-cache")
    );
    docs::reset_cache();

    let slice = docs::SliceSpec::whole(vec![4], jax::_src::dtypes::DType::Float32).unwrap();
    assert!(docs::memzero(&slice).is_ok());
    assert!(docs::memset(&slice, 0).is_ok());
}

#[test]
fn docs_runtime_fences_keeps_process_and_debug_contracts() {
    assert_eq!(docs::process_index(), 0);
    assert_eq!(docs::process_count(), 1);
    assert!(docs::is_primary_process());
    assert!(docs::check(true, "ok").is_ok());
    assert!(docs::checkify(|| 5_u32)().0.get().is_none());
    assert_eq!(docs::TIME_BYTES, 4);
}
