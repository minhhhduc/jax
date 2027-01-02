#[path = "common/numeric.rs"]
mod numeric;

use jax::scipy::sparse::linalg::{GmresSolveMethod, IterativeSolveOptions};
use numeric::{case, check_error, mode};
use serde_json::json;

#[test]
fn iterative_solver_defaults_and_gmres_method_contract() {
    let s = case(&format!("gmres_defaults_{}", mode()));
    let p = &s["params"];
    let options = IterativeSolveOptions::default();
    assert_eq!(options.tol, p["tol"].as_f64().unwrap());
    assert_eq!(options.atol, p["atol"].as_f64().unwrap());
    assert_eq!(json!(options.maxiter), p["maxiter"]);
    assert_eq!(json!(options.restart), p["restart"]);
    assert_eq!(options.solve_method.as_str(), p["solve_method"]);
    let size = serde_json::from_value(s["size"].clone()).unwrap();
    assert_eq!(
        json!([options.restart_for(size).unwrap()]),
        s["output"]["values"]
    );

    assert_eq!(
        GmresSolveMethod::parse("incremental").unwrap(),
        GmresSolveMethod::Incremental
    );
    let bad = case(&format!("sparse_{}_gmres_method", mode()));
    check_error(
        bad,
        GmresSolveMethod::parse(bad["params"]["solve_method"].as_str().unwrap()).unwrap_err(),
    );
    let zero = case(&format!("sparse_{}_gmres_restart", mode()));
    let restart = serde_json::from_value(zero["params"]["restart"].clone()).unwrap();
    check_error(
        zero,
        IterativeSolveOptions { restart, ..options }
            .restart_for(size)
            .unwrap_err(),
    );
}
