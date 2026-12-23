use jax::_src::numpy::polynomial::chebval;
use jax::experimental::ode::odeint_rk2;
use jax::scipy::linalg::cholesky_solve;

#[test]
fn cholesky_solve_chebval_rk2_work() {
    // [4, 2; 2, 3] x = [6, 5] -> x = [1, 1]
    let x = cholesky_solve(&[4.0, 2.0, 2.0, 3.0], &[6.0, 5.0]).unwrap();
    assert!((x[0] - 1.0).abs() < 1e-12);
    assert!((x[1] - 1.0).abs() < 1e-12);
    assert!(cholesky_solve(&[-1.0, 0.0, 0.0, 1.0], &[1.0, 1.0]).is_err());

    // T_0(x)=1, T_1(x)=x, T_2(x)=2x^2-1 -> 1*1 + 2*0.5 + 3*(2*0.25-1) = 0.5
    assert!((chebval(0.5, &[1.0, 2.0, 3.0]) - 0.5).abs() < 1e-12);

    let ts: Vec<f64> = (0..=100).map(|i| i as f64 / 100.0).collect();
    let sol = odeint_rk2(|y, _t| vec![y[0]], &[1.0], &ts);
    assert!((sol.last().unwrap()[0] - std::f64::consts::E).abs() < 1e-4);
}
