//! Port of core cases from `jax/tests/image_test.py`.
use jax::_src::image::scale::{
    resize_1d_contract, resize_linear_1d, scale_and_translate_1d_contract, ResizeMethod,
};

#[test]
fn resize_linear_1d_endpoints() {
    let out = resize_linear_1d(&[0.0, 10.0], 4);
    assert_eq!(out.len(), 4);
    assert!((out[0]).abs() < 1e-12);
    assert!((out[3] - 10.0).abs() < 1e-12);
}

#[test]
fn resize_contract_parses_source_aliases_and_methods() {
    assert_eq!(ResizeMethod::from_str("bilinear").unwrap(), ResizeMethod::Linear);
    assert_eq!(ResizeMethod::from_str("bicubic-pytorch").unwrap(), ResizeMethod::CubicPytorch);
    assert_eq!(ResizeMethod::from_str("lanczos5").unwrap(), ResizeMethod::Lanczos5);
    assert!(ResizeMethod::from_str("unknown").is_err());

    let cubic = resize_1d_contract(&[0.0, 1.0, 4.0, 9.0], 7, "cubic", true).unwrap();
    assert_eq!(cubic.len(), 7);
    assert!(cubic.iter().all(|value| value.is_finite()));
    let area = resize_1d_contract(&[0.0, 2.0, 4.0, 6.0], 2, "area", true).unwrap();
    assert_eq!(area, vec![1.0, 5.0]);
}

#[test]
fn scale_and_translate_contract_keeps_source_validation() {
    let error = scale_and_translate_1d_contract(
        &[0.0, 1.0],
        2,
        1.0,
        0.0,
        "nearest",
        true,
    )
    .unwrap_err();
    assert!(error.to_string().contains("not currently supported"));
    let output = scale_and_translate_1d_contract(
        &[0.0, 10.0],
        4,
        2.0,
        0.0,
        "linear",
        true,
    )
    .unwrap();
    assert_eq!(output.len(), 4);
}
