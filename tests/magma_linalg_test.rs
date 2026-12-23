//! Port of `jax/tests/magma_linalg_test.py` (faer-backed LU solve).

use jax::_src::linalg_adapter::{cholesky_lower, matmul, solve_lu};

#[test]
fn lu_solve_matches_expected_solution() {
    let a = [2.0, 1.0, 1.0, 3.0];
    let b = [5.0, 5.0];
    let x = solve_lu(&a, 2, &b, 1);
    assert!((x[0] - 2.0).abs() < 1e-12);
    assert!((x[1] - 1.0).abs() < 1e-12);
}

#[test]
fn faer_linalg_contracts_cover_frontend_shapes() {
    assert_eq!(
        matmul(&[1.0, 2.0, 3.0, 4.0], 2, 2, &[2.0, 0.0, 1.0, 2.0], 2),
        [4.0, 4.0, 10.0, 8.0]
    );
    let lower = cholesky_lower(&[4.0, 2.0, 2.0, 2.0], 2).unwrap();
    assert!((lower[0] - 2.0).abs() < 1e-12);
    assert!((lower[2] - 1.0).abs() < 1e-12);
}
