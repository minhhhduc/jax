use jax::example_libraries::optimizers::{AdamState, RmsPropState, SgdState, sgd_update};
use jax::image::{ResizeMethod, resize_1d};
use jax::ops::{segment_max, segment_min, segment_prod, segment_sum};

#[test]
fn ops_segment_reductions_and_image_resize_and_optimizers() {
    let data = [1.0, 2.0, 3.0, 4.0, 5.0];
    let ids = [0, 1, 0, 1, 2];
    assert_eq!(segment_sum(&data, &ids, 3).unwrap(), vec![4.0, 6.0, 5.0]);
    assert_eq!(segment_prod(&data, &ids, 3).unwrap(), vec![3.0, 8.0, 5.0]);
    assert_eq!(segment_max(&data, &ids, 3).unwrap(), vec![3.0, 4.0, 5.0]);
    assert_eq!(segment_min(&data, &ids, 3).unwrap(), vec![1.0, 2.0, 5.0]);
    assert!(segment_sum(&data, &[0, 1], 2).is_err());

    let lin = resize_1d(&[0.0, 10.0], 4, ResizeMethod::Linear).unwrap();
    assert_eq!(lin.len(), 4);
    assert_eq!(lin[0], 0.0);
    assert_eq!(lin[3], 10.0);
    assert!((lin[1] - 2.5).abs() < 1e-12);
    assert!((lin[2] - 7.5).abs() < 1e-12);
    let near = resize_1d(&[0.0, 10.0], 4, ResizeMethod::Nearest).unwrap();
    assert_eq!(near, vec![0.0, 0.0, 10.0, 10.0]);

    let mut sgd = SgdState { params: vec![1.0, 2.0] };
    sgd_update(&mut sgd, &[2.0, -4.0], 0.5);
    assert_eq!(sgd.params, vec![0.0, 4.0]);

    let mut adam = AdamState::init(vec![1.0]);
    adam.update(&[2.0], 0.1, 0.9, 0.999, 1e-8);
    assert!(adam.params[0] < 1.0);

    let mut rms = RmsPropState::init(vec![1.0]);
    rms.update(&[2.0], 0.1, 0.9, 1e-8);
    assert!(rms.params[0] < 1.0);
}
