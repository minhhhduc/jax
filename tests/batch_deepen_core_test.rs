use jax::_src::ops::scatter::{
    scatter_add_1d, scatter_max_1d, scatter_min_1d, scatter_mul_1d, scatter_sub_1d,
    scatter_update_1d, segment_max_1d, segment_min_1d, segment_prod_1d, segment_sum_1d,
    segment_update_1d_with_options, GatherScatterMode, ScatterContract, ScatterOp,
};
use jax::_src::ops::special::{log_softmax, softmax};
use jax::_src::pallas::cost_estimate::CostEstimate;
use jax::experimental::array_serialization::SerializationMetadata;
use jax::experimental::jet::{jet_add, jet_exp, jet_mul};
use jax::experimental::multihost_utils::{is_primary_process, process_count, process_index};
use jax::experimental::rnn::{gru_cell, lstm_cell};
use jax::experimental::serialize_executable::SerializedExecutable;
use jax::experimental::source_mapper::{SourceMap, SourceMapEntry};

#[test]
fn deepened_core_batch_works() {
    assert_eq!(scatter_update_1d(&[1.0, 2.0, 3.0], &[1], &[9.0]).unwrap(), vec![1.0, 9.0, 3.0]);
    assert_eq!(scatter_add_1d(&[1.0, 2.0], &[0], &[3.0]).unwrap(), vec![4.0, 2.0]);
    assert_eq!(scatter_sub_1d(&[5.0, 2.0], &[0], &[3.0]).unwrap(), vec![2.0, 2.0]);
    assert_eq!(scatter_mul_1d(&[2.0, 3.0], &[1], &[4.0]).unwrap(), vec![2.0, 12.0]);
    assert_eq!(scatter_max_1d(&[1.0, 5.0], &[0, 1], &[3.0, 2.0]).unwrap(), vec![3.0, 5.0]);
    assert_eq!(scatter_min_1d(&[1.0, 5.0], &[0, 1], &[3.0, 2.0]).unwrap(), vec![1.0, 2.0]);

    let sm = softmax(&[0.0, 0.0]);
    assert!((sm[0] - 0.5).abs() < 1e-12);
    assert!((log_softmax(&[0.0, 0.0])[0] + 2.0_f64.ln()).abs() < 1e-12);

    let c = CostEstimate { flops: 100, transcendentals: 0, bytes_accessed: 20 }
        + CostEstimate { flops: 50, transcendentals: 5, bytes_accessed: 10 };
    assert!((c.arithmetic_intensity() - 5.0).abs() < 1e-12);

    let (h, cn) = lstm_cell(&[0.0], &[0.0], &[1.0], &[0.0], &[2.0]);
    assert_eq!(h.len(), 1);
    assert!(cn[0] > 1.0);
    assert_eq!(gru_cell(&[0.0], &[1.0], &[2.0]).len(), 1);

    // d/dx (x^2) at x=3 -> 6, d^2/dx^2 -> 2
    assert_eq!(jet_add((1.0, &[2.0]), (3.0, &[4.0])), (4.0, vec![6.0]));
    let (p, s) = jet_mul((3.0, &[1.0, 0.0]), (3.0, &[1.0, 0.0]));
    assert_eq!(p, 9.0);
    assert_eq!(s, vec![6.0, 2.0]);
    // exp(x) at x=0 with dx=1 -> (1, [1, 1])
    let (ep, es) = jet_exp((0.0, &[1.0, 0.0]));
    assert!((ep - 1.0).abs() < 1e-12);
    assert!((es[0] - 1.0).abs() < 1e-12);
    assert!((es[1] - 1.0).abs() < 1e-12);

    let meta = SerializationMetadata { path: "p".into(), shape: vec![4, 8], dtype: "f32".into() };
    let decoded = SerializationMetadata::decode_header(&meta.encode_header().unwrap(), "p").unwrap();
    assert_eq!(decoded, meta);

    let mut smap = SourceMap::new();
    smap.insert("f", SourceMapEntry { file: "a.rs".into(), line: 1, column: 2 });
    assert_eq!(smap.len(), 1);
    assert_eq!(smap.get("f").unwrap().line, 1);

    let env = SerializedExecutable::wrap(b"hello");
    assert_eq!(env.unwrap_verified().unwrap(), b"hello");

    assert!(is_primary_process());
    assert_eq!(process_index(), 0);
    assert_eq!(process_count(), 1);
}

#[test]
fn scatter_segment_contracts_cover_identities_and_dropped_ids() {
    let data = [2.0, 3.0, 4.0];
    let ids = [0, 0, 2];
    assert_eq!(segment_sum_1d(&data, &ids, Some(4)).unwrap(), vec![5.0, 0.0, 4.0, 0.0]);
    assert_eq!(segment_prod_1d(&data, &ids, Some(4)).unwrap(), vec![6.0, 1.0, 4.0, 1.0]);
    assert_eq!(segment_max_1d(&data, &ids, Some(4)).unwrap(), vec![3.0, f64::NEG_INFINITY, 4.0, f64::NEG_INFINITY]);
    assert_eq!(segment_min_1d(&data, &ids, Some(4)).unwrap(), vec![2.0, f64::INFINITY, 4.0, f64::INFINITY]);
    assert_eq!(segment_sum_1d(&data, &[0, 3, 1], Some(2)).unwrap(), vec![2.0, 4.0]);
    assert!(segment_sum_1d(&data, &[0], Some(2)).is_err());
    assert!(segment_sum_1d(&[], &[], None).is_err());
}

#[test]
fn scatter_frontend_contracts_validate_modes_and_segment_options() {
    let descriptor = ScatterContract::new(ScatterOp::Add, true, false, Some("fill-or-drop"))
        .unwrap();
    assert_eq!(descriptor.mode, GatherScatterMode::FillOrDrop);
    assert!(ScatterContract::new(ScatterOp::Add, false, false, Some("invalid")).is_err());

    let clipped = segment_update_1d_with_options(
        &[2.0, 3.0, 4.0],
        &[-1, 0, 9],
        Some(2),
        ScatterOp::Add,
        Some("clip"),
        None,
    )
    .unwrap();
    assert_eq!(clipped, vec![5.0, 4.0]);
    assert!(segment_update_1d_with_options(
        &[1.0],
        &[3],
        Some(2),
        ScatterOp::Add,
        Some("promise-in-bounds"),
        None,
    )
    .is_err());
    assert!(segment_update_1d_with_options(
        &[1.0],
        &[0],
        Some(1),
        ScatterOp::Add,
        None,
        Some(0),
    )
    .is_err());
}
