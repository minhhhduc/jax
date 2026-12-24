use jax::experimental::array_serialization::rusttree_serialization::{
    build_save_plan, desc_to_leaf, leaf_to_desc, validate_destination,
    validate_remote_path_length,
};
use jax::experimental::array_serialization::rusttree_serialization_utils::{
    deserialize_rusttreedef, serialize_rusttreedef, RustTreeFuture,
};
use jax::experimental::array_serialization::serialization::{
    checkpoint_key, validate_distributed_state, AsyncManager, BarrierTimeoutError,
    GlobalAsyncCheckpointManager,
};
use jax::experimental::array_serialization::tensorstore_impl::{
    get_tensorstore_metadata, get_tensorstore_spec, spec_has_metadata,
    verify_tensorstore_spec, LimitInFlightBytes,
};
use serde_json::json;

#[test]
fn rusttree_descriptor_and_future_contract_round_trip() {
    let tree = json!({"kind": "tuple", "children": 2});
    let encoded = serialize_rusttreedef(&tree, 2).unwrap();
    assert_eq!(encoded["__jax_leaf_ids"], json!([0, 1]));
    assert_eq!(deserialize_rusttreedef(&encoded).unwrap(), tree);

    let future = RustTreeFuture::ready(Ok(7_u32), Some(json!({"shape": [2]})));
    assert!(future.done());
    assert_eq!(future.rusttree, Some(json!({"shape": [2]})));
    assert_eq!(future.result().unwrap(), 7);
}

#[test]
fn rusttree_save_contract_preserves_descriptions_and_safety_checks() {
    let array = json!({"dtype": "float32", "shape": [2, 3]});
    assert_eq!(leaf_to_desc(&array), "Array(float32[2, 3])");
    assert_eq!(desc_to_leaf("Array(float32[2, 3])").unwrap(), array);
    assert_eq!(desc_to_leaf("null").unwrap(), serde_json::Value::Null);
    assert!(build_save_plan(&[array, serde_json::Value::Null], "checkpoint", true)
        .unwrap()
        .array_leaf_ids
        == vec![0]);
    assert!(build_save_plan(&[json!("not-array")], "checkpoint", true).is_err());
    assert!(validate_destination("checkpoint", &["pytreedef.json"], false).is_err());
    assert!(validate_destination("checkpoint", &["foreign"], true).is_err());
    assert!(validate_remote_path_length("short", true).is_ok());
}

#[test]
fn tensorstore_contracts_validate_metadata_paths_and_memory_limits() {
    let spec = get_tensorstore_spec("/tmp/checkpoint/array", true, None, None, "zarr3").unwrap();
    let metadata = get_tensorstore_metadata(&[4, 8], &[4, 8], "float32", false, 64, "zarr3", 4)
        .unwrap();
    let mut spec_with_metadata = spec.clone();
    spec_with_metadata["metadata"] = metadata;
    assert!(spec_has_metadata(&spec_with_metadata));
    verify_tensorstore_spec(
        &spec_with_metadata,
        Some(&[4, 8]),
        Some("float32"),
        "/tmp/checkpoint",
        true,
        true,
    )
    .unwrap();
    assert!(verify_tensorstore_spec(
        &spec_with_metadata,
        Some(&[3, 8]),
        Some("float32"),
        "/tmp/checkpoint",
        true,
        true,
    )
    .is_err());

    let mut limiter = LimitInFlightBytes::new(8);
    limiter.acquire(12).unwrap();
    assert_eq!(limiter.available_bytes(), 0);
    limiter.release(12).unwrap();
    assert_eq!(limiter.available_bytes(), 12);
}

#[test]
fn async_checkpoint_frontend_preserves_keys_and_errors() {
    assert_eq!(checkpoint_key(4), "tensorstore_checkpoint_4");
    assert!(validate_distributed_state(1, false).is_ok());
    assert!(validate_distributed_state(2, false).is_err());

    let mut manager = AsyncManager::new(300);
    manager.start(1);
    assert!(manager.pending());
    manager.set_error("DEADLINE_EXCEEDED: Barrier timed out");
    let error: BarrierTimeoutError = manager.wait_until_finished().unwrap_err();
    assert!(error.message.contains("Suggestions for possible fixes"));

    let mut global = GlobalAsyncCheckpointManager::new(300, 1, false).unwrap();
    let specs = global.serialize_with_paths(&["/tmp/checkpoint/array"]).unwrap();
    assert_eq!(specs[0]["driver"], "zarr");
    assert!(GlobalAsyncCheckpointManager::validate_batch(1, 2).is_err());
}
