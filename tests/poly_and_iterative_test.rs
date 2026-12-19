use jax::_src::numpy::polynomial::{polyfit, polyval_slice};
use jax::scipy::sparse::linalg::{gauss_seidel_solve, jacobi_solve};

#[test]
fn polyfit_and_iterative_solvers_work() {
    // y = 2x^2 - 3x + 1
    let xs = vec![-2.0, -1.0, 0.0, 1.0, 2.0, 3.0];
    let ys: Vec<f64> = xs.iter().map(|&x| 2.0 * x * x - 3.0 * x + 1.0).collect();
    let coeffs = polyfit(&xs, &ys, 2).unwrap();
    assert!((coeffs[0] - 2.0).abs() < 1e-10);
    assert!((coeffs[1] + 3.0).abs() < 1e-10);
    assert!((coeffs[2] - 1.0).abs() < 1e-10);
    let fitted = polyval_slice(&coeffs, &xs);
    for (a, b) in fitted.iter().zip(ys.iter()) {
        assert!((a - b).abs() < 1e-10);
    }

    // [4, 1; 1, 3] x = [1, 2] -> x = [1/11, 7/11]
    let a = vec![4.0, 1.0, 1.0, 3.0];
    let b = vec![1.0, 2.0];
    let (xj, okj) = jacobi_solve(&a, &b, 1e-10, 200).unwrap();
    assert!(okj);
    assert!((xj[0] - 1.0 / 11.0).abs() < 1e-9);
    assert!((xj[1] - 7.0 / 11.0).abs() < 1e-9);

    let (xgs, okgs) = gauss_seidel_solve(&a, &b, 1e-10, 200).unwrap();
    assert!(okgs);
    assert!((xgs[0] - 1.0 / 11.0).abs() < 1e-9);
    assert!((xgs[1] - 7.0 / 11.0).abs() < 1e-9);
}
