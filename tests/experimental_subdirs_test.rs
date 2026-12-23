use jax::experimental::array_serialization::serialization::is_remote_storage;
use jax::experimental::array_serialization::tensorstore_impl::{
    compute_chunk_shape, get_kvstore_for_gcs, get_tensorstore_metadata, get_tensorstore_spec,
    is_tensorstore_spec_leaf, merge_nested_ts_specs, prime_factors,
};
use jax::experimental::array_serialization::SerializationMetadata;
use jax::experimental::colocated_python::ColocatedSpec;
use jax::experimental::roofline::RooflineResult;
use jax::experimental::source_mapper::SourceMapEntry;

#[test]
fn experimental_subdirs_work() {
    let meta = SerializationMetadata {
        path: "/tmp/arr".into(),
        shape: vec![2, 3],
        dtype: "f32".into(),
    };
    assert_eq!(meta.shape.len(), 2);

    let spec = ColocatedSpec {
        name: "worker".into(),
        num_devices: 1,
    };
    assert_eq!(spec.num_devices, 1);

    let r = RooflineResult {
        flops: 100,
        unshared_hbm_bytes: 20,
        ..Default::default()
    };
    assert!((r.arithmetic_intensity() - 5.0).abs() < 1e-12);
    assert_eq!(RooflineResult::default().arithmetic_intensity(), 0.0);

    let entry = SourceMapEntry {
        file: "main.rs".into(),
        line: 10,
        column: 1,
    };
    assert_eq!(entry.line, 10);
}

#[test]
fn experimental_subdirs_roundtrips_serialization_metadata_safely() {
    let meta = SerializationMetadata {
        path: "/tmp/arr".into(),
        shape: vec![2, 3],
        dtype: "f32".into(),
    };
    let decoded =
        SerializationMetadata::decode_header(&meta.encode_header().unwrap(), &meta.path).unwrap();
    assert_eq!(decoded, meta);

    assert_eq!(
        SerializationMetadata::decode_header(b"JXS1\xff\xff\xff\xff", "bad").unwrap_err(),
        "truncated serialization header dtype"
    );
}

#[test]
fn tensorstore_frontend_contracts_validate_paths_and_chunks() {
    assert_eq!(prime_factors(750), vec![2, 3, 5, 5, 5]);
    assert_eq!(compute_chunk_shape(&[4, 8], 4, 64).unwrap(), vec![2, 8]);
    assert_eq!(compute_chunk_shape(&[0, 8], 4, 1).unwrap(), vec![1, 8]);

    let metadata =
        get_tensorstore_metadata(&[4, 8], &[4, 8], "float32", true, 64, "zarr3", 4).unwrap();
    assert_eq!(metadata["data_type"], "float32");
    assert_eq!(metadata["codecs"][0]["name"], "zstd");

    let merged = merge_nested_ts_specs(
        &serde_json::json!({"driver":"zarr3", "kvstore":{"path":"old", "a":1}}),
        Some(&serde_json::json!({"kvstore":{"path":"new", "b":2}})),
    )
    .unwrap();
    assert_eq!(merged["kvstore"]["path"], "new");
    assert_eq!(merged["kvstore"]["a"], 1);
    assert_eq!(merged["kvstore"]["b"], 2);

    let gcs = get_kvstore_for_gcs("gs://bucket/checkpoint").unwrap();
    assert_eq!(gcs["driver"], "gcs");
    assert_eq!(gcs["bucket"], "bucket");
    assert!(is_remote_storage(&serde_json::json!({"kvstore": gcs})));
    assert!(is_tensorstore_spec_leaf(
        &serde_json::json!({"driver":"zarr3"})
    ));
    assert!(!is_tensorstore_spec_leaf(&serde_json::json!({"shape":[4]})));

    let spec = get_tensorstore_spec(
        "/tmp/checkpoint/array",
        true,
        Some(3),
        Some(metadata),
        "zarr3",
    )
    .unwrap();
    assert_eq!(spec["kvstore"]["driver"], "ocdbt");
    assert_eq!(spec["kvstore"]["base"]["path"], "/tmp/checkpoint/process_3");
    assert_eq!(spec["kvstore"]["path"], "array");
}
