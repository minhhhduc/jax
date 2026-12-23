use std::collections::{BTreeMap, BTreeSet};

use jax::docs::docs_201 as docs;

#[test]
fn docs_201_directory_contract_is_complete() {
    let contract = docs::docs_201_contract();
    assert!(contract.callbacks && contract.control_flow && contract.controlling_xla);
    assert!(contract.debugging && contract.jit && contract.memory_spaces);
    assert!(contract.precision && contract.profiling && contract.shard_map);
    assert!(contract.sharding && contract.slow_compilation);
    assert_eq!(docs::DOCS_201.len(), 11);
    assert!(docs::docs_201_exported("pure_callback"));
    assert!(docs::docs_201_exported("NamedSharding"));
}

#[test]
fn docs_201_reuses_callback_control_debug_and_checkify_contracts() {
    let callback = docs::callback_spec(Some("sequential")).unwrap();
    assert_eq!(callback.kind, docs::CallbackKind::Pure);
    assert_eq!(callback.vmap_method.as_deref(), Some("sequential"));
    assert!(docs::callback_spec(Some("invalid")).is_err());

    assert_eq!(docs::cond(true, |x| x + 1, |x| x - 1, 2), 3);
    assert_eq!(docs::fori_loop(0, 4, |i, x| x + i, 0), 6);
    assert_eq!(docs::while_loop(|x: &i32| *x < 4, |x| x + 1, 0), 4);
    assert_eq!(docs::scan(|carry, x| (carry + x, carry + x), 0, [1, 2, 3]), (6, vec![1, 3, 6]));

    let printed = docs::debug_print("value={}", 1, true, false).unwrap();
    assert_eq!(printed.placeholder_count, 1);
    assert!(docs::debug_print("value={}", 0, false, false).is_err());
    assert!(docs::check(true, "ok").is_ok());
    assert!(docs::check(false, "bad").is_err());
    assert_eq!(docs::all_checks.len(), 4);
}

#[test]
fn docs_201_reuses_compiler_precision_metadata_sharding_and_profiler() {
    let options = docs::compiler_options(2, 1).unwrap();
    assert_eq!(options.topology.num_replicas(), 2);
    assert_eq!(options.memory_fitting_level, docs::CompilerEffortLevel::O2);
    assert_eq!(docs::add_disabled_hlo_pass("foo", "bar"), "foo,bar");
    assert_eq!(docs::precision_pair("high").unwrap(), Some((docs::Precision::High, docs::Precision::High)));
    assert!(docs::precision_pair("not-a-precision").is_err());

    let metadata = docs::canonicalize_metadata(&[("step".into(), docs::MetadataValue::Int(3))]).unwrap();
    assert_eq!(metadata, vec![("step".to_owned(), "3".to_owned())]);
    let guard = docs::set_xla_metadata(BTreeMap::from([("phase".to_owned(), Some("train".to_owned()))]));
    assert!(docs::current_xla_metadata().is_some());
    drop(guard);
    assert!(docs::current_xla_metadata().is_none());

    let spec = docs::PartitionSpec::new(
        vec![docs::PartitionInput::Axis("x".to_owned()), docs::PartitionInput::None],
        BTreeSet::new(),
        BTreeSet::new(),
        None,
    )
    .unwrap();
    assert_eq!(spec.repr(), "P('x', None)");
    let selected = docs::validate_axis_names(
        &["x".to_owned(), "y".to_owned()],
        &BTreeSet::new(),
        &BTreeSet::from(["x".to_owned()]),
    )
    .unwrap();
    assert_eq!(selected, BTreeSet::from(["x".to_owned()]));
    assert_eq!(docs::MemorySpace::Host.to_string(), "MemorySpace.Host");

    let mut profile = docs::ProfileSession::new(Some("target/docs-201-profile"), Some(docs::ProfileOptions::default()));
    profile.start().unwrap();
    docs::set_metadata("batch", "docs-201");
    let data = profile.stop().unwrap();
    assert_eq!(data.metadata().get("batch").map(String::as_str), Some("docs-201"));
}
