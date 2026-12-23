use std::collections::BTreeMap;

use jax::docs::docs_debugging as docs;

#[test]
fn docs_debugging_directory_contract_covers_all_active_children() {
    let contract = docs::docs_debugging_contract();
    assert!(contract.checkify_guide && contract.flags && contract.index);
    assert!(contract.print_breakpoint && contract.slow_tracing_compilation);
    assert!(contract.xla_metadata);
    assert_eq!(docs::DOCS_DEBUGGING.len(), 6);
    assert_eq!(docs::DEBUGGING_FLAGS.len(), 6);
    assert!(docs::docs_debugging_exported("jax.debug.breakpoint"));
    assert!(docs::docs_debugging_exported("jax.experimental.checkify.checkify"));
}

#[test]
fn docs_debugging_reuses_checkify_debug_and_metadata_contracts() {
    assert!(docs::check(true, "ok").is_ok());
    assert!(docs::check(false, "must be positive").is_err());
    let (error, value) = docs::checkify(|| 7_u32)();
    assert!(!error.failed);
    assert_eq!(value, 7);

    let print = docs::debug_print("value={}", 1, false, false).unwrap();
    assert_eq!(print.placeholder_count, 1);
    assert!(docs::debug_print("value={}", 0, false, false).is_err());
    assert!(docs::has_debug_export("breakpoint"));

    let mut metadata = BTreeMap::new();
    metadata.insert("breakpoint".to_owned(), Some("true".to_owned()));
    {
        let _guard = docs::set_xla_metadata(metadata);
        assert_eq!(
            docs::current_xla_metadata()
                .unwrap()
                .val()
                .get("breakpoint")
                .map(String::as_str),
            Some("true")
        );
    }
    assert!(docs::current_xla_metadata().is_none());
    assert!(docs::validate_ad_metadata("same").is_ok());
}

#[test]
fn docs_debugging_exposes_breakpoint_frontend_validation() {
    assert!(docs::try_register_debugger("docs-test", std::sync::Arc::new(|_| {}), 1).is_ok());
    assert!(docs::current_debuggers().iter().any(|name| name == "docs-test"));
    assert!(docs::breakpoint("docs debugging"));
}
