#[path = "common/numeric.rs"]
mod numeric;

use jax::scipy::sparse::linalg;
use numeric::{check_result, mode, operand, run_group};
use serde_json::from_value;

#[test]
fn sparse_solvers_match_jax() {
    run_group(&format!("sparse_{}_", mode()), |a, s| {
        let b = operand(s, "b");
        let p = &s["params"];
        if let Some(method) = p["solve_method"].as_str() {
            linalg::GmresSolveMethod::parse(method)?;
        }
        let tol = p["tol"].as_f64().unwrap();
        let atol = p["atol"].as_f64().unwrap();
        let limit = from_value(p["maxiter"].clone()).unwrap();
        let (x, info) = match s["op"].as_str().unwrap() {
            "cg" => linalg::cg(a, &b, tol, atol, limit),
            "bicgstab" => linalg::bicgstab(a, &b, tol, atol, limit),
            "gmres" => linalg::gmres(
                a,
                &b,
                tol,
                atol,
                from_value(p["restart"].clone()).unwrap(),
                limit,
            ),
            op => panic!("unknown solver {op}"),
        }?;
        if let Some(name) = s["info"].as_str() {
            check_result(name, info.expect(name));
        } else {
            assert!(info.is_none());
        }
        if s["residual"] == true {
            use jax::_src::lax::lax;
            let r = lax::sub(&lax::dot(a, &x, None)?, &b)?;
            let r = jax::Array::from_core(r)?.to_host::<f32>().unwrap();
            let bound: f32 = from_value(s["atol"].clone()).unwrap();
            assert!(r.iter().all(|v| v.abs() < bound), "{r:?}");
        }
        Ok(x)
    });
}
