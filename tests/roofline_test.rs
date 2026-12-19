//! Port of core cases from `jax/tests/roofline_test.py`.
use jax::experimental::roofline::RooflineResult;

#[test]
fn roofline_arithmetic_intensity() {
    let r = RooflineResult {
        flops: 200,
        unshared_hbm_bytes: 50,
    };
    assert!((r.arithmetic_intensity() - 4.0).abs() < 1e-12);
    assert_eq!(RooflineResult::default().arithmetic_intensity(), 0.0);
}
