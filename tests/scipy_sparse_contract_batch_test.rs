use jax::scipy::sparse::linalg::{GmresSolveMethod, IterativeSolveOptions};

#[test]
fn iterative_solver_defaults_and_gmres_method_contract() {
    let options = IterativeSolveOptions::default();
    assert_eq!(options.tol, 1e-5);
    assert_eq!(options.atol, 0.0);
    assert_eq!(options.restart, 20);
    assert_eq!(options.solve_method.as_str(), "batched");
    assert_eq!(options.restart_for(3).unwrap(), 3);

    assert_eq!(GmresSolveMethod::parse("incremental").unwrap(), GmresSolveMethod::Incremental);
    let error = GmresSolveMethod::parse("other").unwrap_err();
    assert_eq!(
        error.to_string(),
        "invalid solve_method other, must be either 'incremental' or 'batched'"
    );
    assert!(IterativeSolveOptions { restart: 0, ..options }.restart_for(3).is_err());
}
