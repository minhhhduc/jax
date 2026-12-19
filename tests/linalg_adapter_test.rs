use jax::_src::linalg_adapter::{cholesky_lower, det, inverse_lu, matmul, solve_lu};

#[test]
fn linalg_adapter_round_trips() {
    let a = [4.0, 2.0, 2.0, 3.0];
    let l = cholesky_lower(&a, 2).unwrap();
    let lt = [l[0], l[2], l[1], l[3]];
    let recon = matmul(&l, 2, 2, &lt, 2);
    for (x, y) in recon.iter().zip(a.iter()) {
        assert!((x - y).abs() < 1e-12);
    }

    assert!(cholesky_lower(&[-1.0, 0.0, 0.0, 1.0], 2).is_none());
    assert!((det(&a, 2) - 8.0).abs() < 1e-12);

    let x = solve_lu(&a, 2, &[6.0, 5.0], 1);
    assert!((x[0] - 1.0).abs() < 1e-12);
    assert!((x[1] - 1.0).abs() < 1e-12);

    let inv = inverse_lu(&a, 2);
    let id = matmul(&a, 2, 2, &inv, 2);
    assert!((id[0] - 1.0).abs() < 1e-12);
    assert!((id[3] - 1.0).abs() < 1e-12);
    assert!(id[1].abs() < 1e-12);
}
