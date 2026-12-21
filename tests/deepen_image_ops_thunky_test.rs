//! Tests for deepened `image::scale`, `ops::special`, and `thunky`.

use jax::_src::image::scale::{resize_bilinear_2d, resize_nearest_1d};
use jax::_src::ops::special::{log1pexp, sigmoid};
use jax::_src::thunky::thunky::LazyThunk;

#[test]
fn image_resize_nearest_and_bilinear() {
    assert_eq!(resize_nearest_1d(&[10.0, 20.0], 4), vec![10.0, 10.0, 20.0, 20.0]);
    let img = vec![0.0, 1.0, 2.0, 3.0];
    let out = resize_bilinear_2d(&img, 2, 2, 2, 2);
    assert_eq!(out, img);
    let up = resize_bilinear_2d(&img, 2, 2, 4, 4);
    assert_eq!(up.len(), 16);
    assert!((up[0] - 0.0).abs() < 1e-12);
    assert!((up[15] - 3.0).abs() < 1e-12);
}

#[test]
fn ops_special_log1pexp_and_sigmoid_are_stable() {
    assert!((log1pexp(0.0) - 2.0_f64.ln()).abs() < 1e-12);
    assert!((log1pexp(100.0) - 100.0).abs() < 1e-12);
    assert!((sigmoid(0.0) - 0.5).abs() < 1e-12);
    assert!((sigmoid(1000.0) - 1.0).abs() < 1e-12);
    assert!(sigmoid(-1000.0).abs() < 1e-12);
}

#[test]
fn ops_special_logsumexp_preserves_positive_infinity_nan_contract() {
    let value = jax::_src::ops::special::logsumexp(&[f64::INFINITY, 1.0]);
    assert!(value.is_nan());
    assert!(jax::_src::ops::special::softmax(&[f64::INFINITY, 1.0])
        .into_iter()
        .all(f64::is_nan));
}

#[test]
fn lazy_thunk_initializes_once() {
    let thunk = LazyThunk::new();
    assert!(!thunk.is_initialized());
    assert_eq!(thunk.get_cloned(), None);
    let v = *thunk.get_or_init(|| 42);
    assert_eq!(v, 42);
    assert!(thunk.is_initialized());
    assert_eq!(thunk.get_cloned(), Some(42));
}
