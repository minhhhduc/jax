//! Port of `jax/tests/cholesky_update_test.py` (Cholesky factorization and SPD solve via faer).

use jax::_src::linalg_adapter::cholesky_lower;
use jax::scipy::linalg::cholesky_solve;

#[test]
fn cholesky_lower_and_solve_match_known_spd_system() {
    // A = [[4, 2], [2, 3]]
    let a = [4.0, 2.0, 2.0, 3.0];
    let l = cholesky_lower(&a, 2).expect("SPD matrix must factor");
    assert!((l[0] - 2.0).abs() < 1e-12);
    assert!((l[2] - 1.0).abs() < 1e-12);
    assert!((l[3] - 2.0_f64.sqrt()).abs() < 1e-12);

    // Solve A x = [8, 7] -> x = [1.25, 1.5]
    let x = cholesky_solve(&a, &[8.0, 7.0]).unwrap();
    assert!((x[0] - 1.25).abs() < 1e-10);
    assert!((x[1] - 1.5).abs() < 1e-10);
}
