//! Port of `jax/tests/linalg_test.py` (faer-backed linalg_adapter core ops).

use jax::_src::linalg_adapter::{det, inverse_lu, matmul, solve_lu};

#[test]
fn matmul_inverse_det_and_solve_lu_roundtrip() {
    let a = [3.0, 1.0, 2.0, 4.0];
    assert!((det(&a, 2) - 10.0).abs() < 1e-12);

    let inv = inverse_lu(&a, 2);
    let prod = matmul(&a, 2, 2, &inv, 2);
    let eye = [1.0, 0.0, 0.0, 1.0];
    for (p, e) in prod.iter().zip(eye.iter()) {
        assert!((p - e).abs() < 1e-12);
    }

    let b = [5.0, 10.0];
    let x = solve_lu(&a, 2, &b, 1);
    assert!((x[0] - 1.0).abs() < 1e-12);
    assert!((x[1] - 2.0).abs() < 1e-12);
}
