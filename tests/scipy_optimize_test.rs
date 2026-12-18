use jax::scipy::optimize::minimize::{BfgsOptions, minimize_bfgs};

#[test]
fn bfgs_minimizes_rosenbrock_and_quadratic() {
    let quad = |x: &[f64]| (x[0] - 3.0).powi(2) + (x[1] + 2.0).powi(2);
    let res = minimize_bfgs(quad, &[0.0, 0.0], BfgsOptions::default()).unwrap();
    assert!(res.success, "{res:?}");
    assert!((res.x[0] - 3.0).abs() < 1e-4, "{res:?}");
    assert!((res.x[1] + 2.0).abs() < 1e-4, "{res:?}");

    let rosen = |x: &[f64]| (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2);
    let res_r = minimize_bfgs(rosen, &[-1.2, 1.0], BfgsOptions::default()).unwrap();
    assert!(res_r.success, "{res_r:?}");
    assert!((res_r.x[0] - 1.0).abs() < 1e-3, "{res_r:?}");
    assert!((res_r.x[1] - 1.0).abs() < 1e-3, "{res_r:?}");

    assert!(minimize_bfgs(quad, &[], BfgsOptions::default()).is_err());
}
