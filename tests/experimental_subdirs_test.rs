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
    let decoded = SerializationMetadata::decode_header(&meta.encode_header().unwrap(), &meta.path)
        .unwrap();
    assert_eq!(decoded, meta);

    assert_eq!(
        SerializationMetadata::decode_header(b"JXS1\xff\xff\xff\xff", "bad").unwrap_err(),
        "truncated serialization header dtype"
    );
}
