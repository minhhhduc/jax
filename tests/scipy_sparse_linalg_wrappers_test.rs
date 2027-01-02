#[path = "common/numeric.rs"]
mod numeric;

use jax::_src::core::{CoreIrError, CoreIrValue};
use jax::numpy::NumpyOperand;
use jax::scipy::sparse::linalg::{
    bicgstab, bicgstab_with_options, cg, cg_with_options, gmres, gmres_with_options,
    IterativeSolveOptions,
};
use numeric::{case, check_result, mode, operand};

#[test]
fn sparse_linalg_array_api_and_core_compat() {
    for op in ["cg", "bicgstab", "gmres"] {
        for tag in ["array", "default"] {
            let name = format!("sparse_{}_{op}_{tag}", mode());
            let s = case(&name);
            let a = jax::Array::from_core(operand(s, "x")).unwrap();
            let b = jax::Array::from_core(operand(s, "b")).unwrap();
            let p = &s["params"];
            let tol = p["tol"].as_f64().unwrap();
            let atol = p["atol"].as_f64().unwrap();
            let maxiter = serde_json::from_value(p["maxiter"].clone()).unwrap();
            let opts = IterativeSolveOptions::default();
            let (x, info) = match (op, tag) {
                ("cg", "array") => cg(&a, &b, tol, atol, maxiter),
                ("bicgstab", "array") => bicgstab(&a, &b, tol, atol, maxiter),
                ("gmres", "array") => gmres(
                    &a,
                    &b,
                    tol,
                    atol,
                    serde_json::from_value(p["restart"].clone()).unwrap(),
                    maxiter,
                ),
                ("cg", _) => cg_with_options(&a, &b, opts),
                ("bicgstab", _) => bicgstab_with_options(&a, &b, opts),
                ("gmres", _) => gmres_with_options(&a, &b, opts),
                _ => unreachable!(),
            };
            check_result(&name, x.core_value().unwrap());
            if let Some(key) = s["info"].as_str() {
                check_result(key, info.unwrap().core_value().unwrap());
            } else {
                assert!(info.is_none());
            }
        }
    }

    // Higher-ranked fn-pointer backwards compatibility for &CoreIrValue.
    let _f_cg: for<'a, 'b> fn(
        &'a CoreIrValue,
        &'b CoreIrValue,
        f64,
        f64,
        Option<usize>,
    ) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> = cg;
    let _f_bi: for<'a, 'b> fn(
        &'a CoreIrValue,
        &'b CoreIrValue,
        IterativeSolveOptions,
    ) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> = bicgstab_with_options;
    let _f_gm: for<'a, 'b> fn(
        &'a CoreIrValue,
        &'b CoreIrValue,
        f64,
        f64,
        Option<usize>,
        Option<usize>,
    ) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> = gmres;
}
