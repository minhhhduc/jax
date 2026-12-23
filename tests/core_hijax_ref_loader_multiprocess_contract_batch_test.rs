use std::collections::BTreeMap;

use jax::_src::hijax::{HiPrim, HiType};
use jax::_src::hardware_utils::TpuVersion;
use jax::_src::test_loader::{TestLoaderConfig, thread_unsafe_test};
use jax::_src::test_multiprocess::{
    MultiprocessTestOptions, get_tpu_bounds, multiprocess_supported_on_current_platform,
    pick_unused_port,
};

#[test]
fn hijax_contract_preserves_required_attributes_and_hidden_params() {
    let mut params = BTreeMap::new();
    params.insert("visible".to_owned(), "1".to_owned());
    params.insert("_internal".to_owned(), "2".to_owned());
    let prim = HiPrim::from_contract(
        "custom_hi",
        Some(vec!["f32[2]".into()]),
        Some("f32[2]".into()),
        Some(params),
        false,
    )
    .unwrap();
    let pretty_params = prim.pp_params();
    assert_eq!(pretty_params.len(), 1);
    assert_eq!(pretty_params["visible"], "1");
    assert_eq!(HiType::new("Foo").require_override("lo_ty", "lowering").source_class(),
               Some(jax::_src::core::SourceErrorClass::NotImplementedError));
    assert!(HiPrim::from_contract("bad", None, Some("x".into()), Some(BTreeMap::new()), false).is_err());
}

#[test]
fn hijax_primitive_dce_and_registration_contracts_are_explicit() {
    let prim = HiPrim::from_contract(
        "effectful",
        Some(vec!["f32[2]".into()]),
        Some("f32[2]".into()),
        Some(BTreeMap::new()),
        true,
    )
    .unwrap();
    assert!(prim.dce(&[false]).is_some());
    assert_eq!(prim.repr(), "effectful");

    jax::_src::hijax::register_hitype::<u128>(std::sync::Arc::new(|_| {
        Err(jax::_src::core::SourceError::new(
            jax::_src::core::SourceErrorClass::TypeError,
            "test mapping",
        ))
    }));
    let value = std::sync::Arc::new(1_u128) as jax::_src::core::CoreIrValue;
    assert!(jax::_src::core::has_pytype_aval_mapping(&value));
}

#[test]
fn test_loader_matches_source_search_and_exclusion_contracts() {
    let config = TestLoaderConfig::new(Some("Foo.*slow"), Some("skip"), 3);
    assert_eq!(config.filter_case_names("Foo", &["slow_one", "fast", "skip_slow"]), vec!["slow_one"]);
    assert_eq!(config.num_threads, 3);
    assert!(thread_unsafe_test(true).is_thread_unsafe());
    assert!(!thread_unsafe_test(false).is_thread_unsafe());
}

#[test]
fn multiprocess_options_and_tpu_descriptors_match_source() {
    let options = MultiprocessTestOptions { num_processes: Some(2), worker_id: 1, ..Default::default() };
    options.validate().unwrap();
    assert_eq!(
        MultiprocessTestOptions { num_processes: Some(0), ..Default::default() }
            .validate()
            .unwrap_err()
            .message,
        "num_processes must be set and greater than 0"
    );
    assert_eq!(get_tpu_bounds(Some(TpuVersion::tpu8t), 2, 1).unwrap(), ("1,2,1".into(), "1,1,1".into()));
    assert_eq!(get_tpu_bounds(Some(TpuVersion::tpu8i), 4, 2).unwrap(), ("2,1,1".into(), "2,1,1".into()));
    assert!(get_tpu_bounds(None, 4, 3).is_err());
}

#[test]
fn multiprocess_frontend_allocates_a_port_without_running_workers() {
    if multiprocess_supported_on_current_platform() {
        assert!(pick_unused_port().unwrap() > 0);
    } else {
        assert!(cfg!(windows));
    }
}
