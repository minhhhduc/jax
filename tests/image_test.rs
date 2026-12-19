//! Port of core cases from `jax/tests/image_test.py`.
use jax::_src::image::scale::resize_linear_1d;

#[test]
fn resize_linear_1d_endpoints() {
    let out = resize_linear_1d(&[0.0, 10.0], 4);
    assert_eq!(out.len(), 4);
    assert!((out[0]).abs() < 1e-12);
    assert!((out[3] - 10.0).abs() < 1e-12);
}
