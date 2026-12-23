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

#[test]
fn armijo_line_search_finds_descent_step() {
    use jax::scipy::optimize::line_search::line_search_armijo;
    let f = |x: &[f64]| x[0] * x[0];
    let g = |x: &[f64]| vec![2.0 * x[0]];
    let res = line_search_armijo(f, g, &[2.0], &[-4.0], 4.0, &[4.0], 1e-4, 20);
    assert!(!res.failed);
    assert!(res.f_k < 4.0);
    assert!(res.a_k > 0.0);

    let bad = line_search_armijo(f, g, &[2.0], &[1.0], 4.0, &[4.0], 1e-4, 20);
    assert!(bad.failed);
}

#[test]
fn golden_section_finds_1d_minimum() {
    use jax::scipy::optimize::line_search::golden_section_minimize;
    let x_min = golden_section_minimize(|x| (x - 2.7).powi(2), 0.0, 5.0, 1e-8, 200);
    assert!((x_min - 2.7).abs() < 1e-7);
}
