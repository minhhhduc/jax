use jax::_src::scipy::optimize::_lbfgs::{minimize_lbfgs, LbfgsOptions};
use jax::_src::scipy::optimize::minimize::{minimize, BfgsOptions, MinimizeOptions};
use jax::scipy::optimize::line_search::LineSearchOptions;

#[test]
fn minimize_dispatches_methods_and_preserves_source_errors() {
    let f = |x: &[f64]| (x[0] - 2.0).powi(2);
    let mut options = MinimizeOptions::default();
    options.bfgs = BfgsOptions {
        maxiter: 20,
        ..BfgsOptions::default()
    };
    let result = minimize(f, &[0.0], "BFGS", None, Some(options)).unwrap();
    assert!(result.success, "{result:?}");
    assert!((result.x[0] - 2.0).abs() < 1e-4, "{result:?}");

    let error = minimize(f, &[0.0], "CG", None, None).unwrap_err();
    assert_eq!(error.to_string(), "Method CG not recognized");
}

#[test]
fn lbfgs_contract_and_line_search_defaults_are_source_shaped() {
    let options = LbfgsOptions::default();
    assert_eq!(options.maxcor, 10);
    assert_eq!(options.maxls, 20);
    assert_eq!(LineSearchOptions::default().c2, 0.9);

    let result = minimize_lbfgs(|x: &[f64]| (x[0] + 1.0).powi(2), &[3.0], options).unwrap();
    assert!(result.success, "{result:?}");
    assert!((result.x[0] + 1.0).abs() < 1e-4, "{result:?}");
}
