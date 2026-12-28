use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::scipy::cluster::vq;

fn arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|d| *d as isize).collect();
    Arc::new(NdArrayValue::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

#[test]
fn vq_matches_upstream_example() {
    let obs = arr(&[2, 3], vec![1.1, 2.1, 3.1, 5.9, 4.8, 6.2]);
    let cb = arr(
        &[4, 3],
        vec![
            1.0, 2.0, 3.0, // 0
            2.0, 3.0, 4.0, // 1
            3.0, 4.0, 5.0, // 2
            4.0, 5.0, 6.0, // 3
        ],
    );
    let (codes, dists) = vq::vq(&obs, &cb).unwrap();
    let codes_h = (&*codes as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    let dists_h = (&*dists as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    assert_eq!(codes_h.storage(), &NdArrayStorage::I32(vec![0, 3]));
    if let NdArrayStorage::F32(d) = dists_h.storage() {
        assert!((d[0] - 0.173_205).abs() < 1e-4, "{d:?}");
        assert!((d[1] - 1.920_937).abs() < 1e-4, "{d:?}");
    } else {
        panic!("expected f32 distances");
    }

    assert!(vq::vq(&arr(&[2], vec![1.0, 2.0]), &cb).is_err());

    let (unchecked_codes, unchecked_distances) = vq::vq_with_options(&obs, &cb, false).unwrap();
    let unchecked_codes_h = (&*unchecked_codes as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .unwrap();
    let unchecked_distances_h = (&*unchecked_distances as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .unwrap();
    assert_eq!(unchecked_codes_h.storage(), &NdArrayStorage::I32(vec![0, 3]));
    assert_eq!(unchecked_distances_h.shape(), &[2]);
}

#[test]
fn whiten_and_kmeans_lloyd_work() {
    let data = vec![0.0, 0.0, 1.0, 0.0, 10.0, 0.0, 11.0, 0.0];
    let w = vq::whiten(&data, 4, 2).unwrap();
    assert_eq!(w.len(), 8);
    assert_eq!(w[1], 0.0); // zero-variance column preserved

    let (centroids, dist) = vq::kmeans_lloyd(&data, 4, 2, &[0.0, 0.0, 10.0, 0.0], 2, 20).unwrap();
    assert!((centroids[0] - 0.5).abs() < 1e-12);
    assert!((centroids[2] - 10.5).abs() < 1e-12);
    assert!((dist - 0.5).abs() < 1e-12);
}
