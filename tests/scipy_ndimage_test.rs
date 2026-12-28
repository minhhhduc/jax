use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::scipy::ndimage;

fn arr(data: Vec<f32>) -> CoreIrValue {
    Arc::new(NdArrayValue::from_vec_f32(data)) as CoreIrValue
}

fn shaped(shape: &[isize], data: Vec<f32>) -> CoreIrValue {
    Arc::new(NdArrayValue::from_vec_f32(data).reshape(shape).unwrap()) as CoreIrValue
}

fn data(value: &CoreIrValue) -> Vec<f32> {
    let h = (&**value as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match h.storage() {
        NdArrayStorage::F32(v) => v.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

#[test]
fn map_coordinates_order_0_and_1_with_boundary_modes() {
    let input = arr(vec![10.0, 20.0, 30.0]);
    let coords = arr(vec![-0.5, 0.0, 0.5, 1.5, 2.5]);

    let lin_const = data(&ndimage::map_coordinates(&input, &coords, 1, "constant", 0.0).unwrap());
    assert_eq!(lin_const, vec![5.0, 10.0, 15.0, 25.0, 15.0]);

    let lin_near = data(&ndimage::map_coordinates(&input, &coords, 1, "nearest", 0.0).unwrap());
    assert_eq!(lin_near, vec![10.0, 10.0, 15.0, 25.0, 30.0]);

    let ord0 = data(
        &ndimage::map_coordinates(&input, &arr(vec![0.4, 0.6, 2.9]), 0, "nearest", 0.0).unwrap(),
    );
    assert_eq!(ord0, vec![10.0, 20.0, 30.0]);

    let grid = shaped(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let y = arr(vec![0.5, 1.0]);
    let x = arr(vec![0.5, 0.0]);
    let bilinear = data(&ndimage::map_coordinates_nd(&grid, &[y, x], 1, "reflect", 0.0).unwrap());
    assert_eq!(bilinear, vec![2.5, 3.0]);
    let mirrored = data(
        &ndimage::map_coordinates_nd(&grid, &[arr(vec![-1.0]), arr(vec![0.0])], 0, "mirror", 0.0)
            .unwrap(),
    );
    assert_eq!(mirrored, vec![3.0]);

    assert!(ndimage::map_coordinates(&input, &coords, 3, "constant", 0.0).is_err());
}

#[test]
fn gaussian_filter1d_preserves_constant() {
    let input = vec![5.0; 10];
    let out = ndimage::gaussian_filter1d(&input, 1.5, "nearest", 0.0).unwrap();
    assert_eq!(out.len(), 10);
    assert!(out.iter().all(|&v| (v - 5.0).abs() < 1e-12));
    assert_eq!(
        ndimage::gaussian_filter1d(&input, 0.0, "nearest", 0.0).unwrap(),
        input
    );
    assert!(ndimage::gaussian_filter1d(&input, -1.0, "nearest", 0.0).is_err());
}
