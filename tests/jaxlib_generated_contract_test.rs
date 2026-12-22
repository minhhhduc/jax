use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::Arc;

use jaxlib::{_ifrt_proxy, _pathways, _xla, backport_stubs};

#[test]
fn generated_stub_backport_matches_source_rules() {
    let capsule = "import types\nvalue: types.CapsuleType\n";
    assert_eq!(
        backport_stubs::backport(capsule),
        "from typing_extensions import CapsuleType\nvalue: CapsuleType\n"
    );
    assert_eq!(backport_stubs::backport("import types\nvalue: types.Foo\n"), "import types\nvalue: types.Foo\n");
    assert_eq!(backport_stubs::backport("from typing_extensions import CapsuleType\nimport types\n"), "from typing_extensions import CapsuleType\n");
}

#[test]
fn ifrt_proxy_options_preserve_typed_configuration() {
    let mut options = _ifrt_proxy::ClientConnectionOptions::new();
    options.set_connection_timeout_in_seconds(Some(30));
    options.set_initialization_data(Some(BTreeMap::from([
        ("enabled".into(), _ifrt_proxy::InitializationValue::Bool(true)),
        ("token".into(), _ifrt_proxy::InitializationValue::Bytes(vec![1, 2])),
    ])));
    options.set_on_disconnect(Some(Arc::new(|_| {})));
    let client = _ifrt_proxy::get_client("127.0.0.1:8476", &options).unwrap();
    assert_eq!(client.proxy_server_address(), "127.0.0.1:8476");
    assert_eq!(client.options().connection_timeout_in_seconds(), Some(30));
    assert!(client.options().on_disconnect().is_some());
    assert_eq!(
        _ifrt_proxy::get_client("", &options).unwrap_err(),
        _ifrt_proxy::ProxyClientError::EmptyProxyServerAddress
    );
}

#[test]
fn pathways_validate_native_boundary_descriptors() {
    let arrays = [1, 2];
    let shardings = ["a", "b"];
    assert_eq!(
        _pathways::_transfer_to_shardings(&arrays, &shardings, true)
            .unwrap()
            .array_count,
        2
    );
    assert!(matches!(
        _pathways::_transfer_to_shardings(&arrays, &["a"], false),
        Err(_pathways::PathwaysError::LengthMismatch { .. })
    ));
    let devices = BTreeSet::from([0, 1]);
    let process = BTreeMap::from([(0, 0), (1, 1)]);
    assert_eq!(
        _pathways::_create_cpu_client(&devices, &process)
            .unwrap()
            .addressable_devices,
        vec![0, 1]
    );
}

#[test]
fn xla_transform_registry_preserves_stages_and_c_api_namespace() {
    _xla::register_xla_transform("foo", 1, 7_u32);
    assert!(_xla::clear_xla_transform("foo", 1));
    assert!(!_xla::clear_xla_transform("foo", 1));
    let api = 0x1234_usize as *mut c_void;
    _xla::register_xla_transform_c_api(api, "foo", 2, "callback");
    assert!(_xla::clear_xla_transform_c_api(api, "foo", 2));
}

#[test]
fn xla_client_frontend_preserves_plugin_state_callbacks_and_stream_scope() {
    let plugin = format!("contract-{}", std::process::id());
    assert!(!jaxlib::xla_client::pjrt_plugin_loaded(&plugin));
    jaxlib::xla_client::load_pjrt_plugin_dynamically(&plugin, "/tmp/plugin.so").unwrap();
    assert!(jaxlib::xla_client::pjrt_plugin_loaded(&plugin));
    assert!(!jaxlib::xla_client::pjrt_plugin_initialized(&plugin));
    jaxlib::xla_client::initialize_pjrt_plugin(&plugin).unwrap();
    assert!(jaxlib::xla_client::pjrt_plugin_initialized(&plugin));

    jaxlib::_jax::set_execution_stream_id(4);
    {
        let _guard = jaxlib::xla_client::execution_stream_id(9);
        assert_eq!(jaxlib::_jax::get_execution_stream_id(), 9);
    }
    assert_eq!(jaxlib::_jax::get_execution_stream_id(), 4);

    jaxlib::xla_client::register_custom_call_target(
        "contract_call",
        17,
        "gpu",
        1,
        jaxlib::xla_client::CustomCallTargetTraits::DEFAULT,
    );
    assert_eq!(
        jaxlib::xla_client::custom_call_targets("CUDA").get("contract_call"),
        Some(&17)
    );
}
