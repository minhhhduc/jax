//! Port of `jax/tests/custom_linear_solve_test.py` (iterative sparse solvers).

use jax::scipy::sparse::linalg::{gauss_seidel_solve, jacobi_solve};

#[test]
fn jacobi_and_gauss_seidel_solve_diagonally_dominant_system() {
    let a = [4.0, 1.0, 1.0, 3.0];
    let b = [1.0, 2.0];
    let (xj, conv_j) = jacobi_solve(&a, &b, 1e-10, 200).unwrap();
    let (xg, conv_g) = gauss_seidel_solve(&a, &b, 1e-10, 200).unwrap();
    assert!(conv_j);
    assert!(conv_g);
    assert!((xj[0] - 1.0 / 11.0).abs() < 1e-8);
    assert!((xj[1] - 7.0 / 11.0).abs() < 1e-8);
    assert!((xg[0] - 1.0 / 11.0).abs() < 1e-8);
    assert!((xg[1] - 7.0 / 11.0).abs() < 1e-8);
}
