use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::host_array::{HostArray, HostStorage};
use jax::scipy::cluster::vq;

fn arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|d| *d as isize).collect();
    Arc::new(HostArray::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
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
    let codes_h = (&*codes as &dyn Any).downcast_ref::<HostArray>().unwrap();
    let dists_h = (&*dists as &dyn Any).downcast_ref::<HostArray>().unwrap();
    assert_eq!(codes_h.storage(), &HostStorage::I32(vec![0, 3]));
    if let HostStorage::F32(d) = dists_h.storage() {
        assert!((d[0] - 0.173_205).abs() < 1e-4, "{d:?}");
        assert!((d[1] - 1.920_937).abs() < 1e-4, "{d:?}");
    } else {
        panic!("expected f32 distances");
    }

    assert!(vq::vq(&arr(&[2], vec![1.0, 2.0]), &cb).is_err());
}
