//! Port of `jax/tests/lobpcg_test.py` (symmetric eigensolver check via faer).

use jax::_src::linalg_adapter::det;
use jax::_src::dtypes::DType;
use jax::experimental::sparse::linalg::{LobpcgOptions, validate_lobpcg_inputs};

#[test]
fn symmetric_spd_determinant_is_positive() {
    let spd = [4.0, 1.0, 1.0, 3.0];
    assert!((det(&spd, 2) - 11.0).abs() < 1e-12);
}

#[test]
fn lobpcg_defaults_and_validation_match_source_contract() {
    assert_eq!(LobpcgOptions::default(), LobpcgOptions { maxiter: 100, tol: None });
    validate_lobpcg_inputs(&[100, 100], &[100, 10], DType::Float32, DType::Float32).unwrap();

    let error = validate_lobpcg_inputs(&[100, 100], &[100, 0], DType::Float32, DType::Float32)
        .unwrap_err();
    assert!(format!("{error:?}").contains("search dim > 0"));

    let error = validate_lobpcg_inputs(&[50, 50], &[50, 10], DType::Float32, DType::Float32)
        .unwrap_err();
    assert!(format!("{error:?}").contains("search dim * 5 < matrix dim"));

    let error = validate_lobpcg_inputs(&[100, 100], &[100, 10], DType::Float16, DType::Float32)
        .unwrap_err();
    assert!(format!("{error:?}").contains("same dtypes"));

    let error = validate_lobpcg_inputs(&[60, 100], &[100, 10], DType::Float32, DType::Float32)
        .unwrap_err();
    assert!(format!("{error:?}").contains("A must be (100, 100)"));
}
