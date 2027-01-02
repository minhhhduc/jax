//! JAX 0.12.1 tensor contraction and `numpy.linalg` parity contracts.
//!
//! Goldens come from `tools/generate_jax_goldens.py::_tensor_contractions_cases`.
//! The six `einsum` cases live in the shared `numpy_extras_einsum_{mode}_`
//! fixture group exercised by `tests/numpy_extras_test.rs`.
#[path = "common/numeric.rs"]
mod numeric;

use jax::_src::{
    core::{CoreIrError, CoreIrValue},
    numpy::{linalg, tensor_contractions as t},
};
use numeric::{case, check_result, dims, names, operand, run_group, run_result};

type BinaryOp = fn(&CoreIrValue, &CoreIrValue) -> Result<CoreIrValue, CoreIrError>;
type UnaryOp = fn(&CoreIrValue) -> Result<CoreIrValue, CoreIrError>;

#[test]
fn binary_contractions() {
    let ops: &[(&str, BinaryOp)] = &[
        ("tc_dot_", t::dot),
        ("tc_matmul_", t::matmul),
        ("tc_outer_", t::outer),
        ("tc_inner_", t::inner),
        ("tc_vdot_", t::vdot),
        ("tc_vecdot_", t::vecdot),
        ("tc_linalg_vecdot_", linalg::vecdot),
        ("tc_kron_", t::kron),
    ];
    for &(prefix, op) in ops {
        run_group(prefix, |x, s| op(x, &operand(s, "y")));
    }
}

#[test]
fn tensordot_contractions() {
    run_group("tc_tensordot_", |x, s| {
        t::tensordot(x, &operand(s, "y"), &dims(s, "axes_a"), &dims(s, "axes_b"))
    });
}

mod numpy_linalg {
    use super::*;
    use linalg as la;

    #[test]
    fn unary_ops() {
        let ops: &[(&str, UnaryOp)] = &[
            ("nl_trace_", la::trace),
            ("nl_matrix_transpose_", la::matrix_transpose),
            ("nl_cholesky_", la::cholesky),
            ("nl_eigvalsh_", la::eigvalsh),
            ("nl_inv_", la::inv),
            ("nl_eigh_", |x| la::eigh(x).map(|p| p.0)),
        ];
        for &(prefix, op) in ops {
            run_group(prefix, |x, _| op(x));
        }
    }

    #[test]
    fn binary_ops() {
        let ops: &[(&str, BinaryOp)] = &[
            ("nl_outer_", la::outer),
            ("nl_solve_", la::solve),
        ];
        for &(prefix, op) in ops {
            run_group(prefix, |x, s| op(x, &operand(s, "y")));
        }
    }

    #[test]
    fn diagonal() {
        run_group("nl_diagonal_", |x, s| {
            let offset: isize = serde_json::from_value(s["offset"].clone()).unwrap();
            la::diagonal(x, offset)
        });
    }

    #[test]
    fn matrix_power() {
        run_group("nl_matrix_power_", |x, s| {
            la::matrix_power(x, s["n"].as_i64().unwrap())
        });
    }

    #[test]
    fn norm() {
        run_group("nl_norm_", |x, s| {
            let axis: Option<Vec<isize>> = serde_json::from_value(s["axis"].clone()).unwrap();
            la::norm(
                x,
                s["ord"].as_str(),
                axis.as_deref(),
                s["keepdims"].as_bool().unwrap(),
            )
        });
    }

    #[test]
    fn slogdet() {
        for name in names("nl_slogdet_").filter(|n| case(n)["inputs"].get("x").is_some()) {
            run_result(name, |x, s| {
                let (sign, log) = la::slogdet(x)?;
                check_result(s["second"].as_str().unwrap(), log);
                Ok(sign)
            });
        }
    }

    #[test]
    fn qr() {
        for name in names("nl_qr_").filter(|n| case(n)["inputs"].get("x").is_some()) {
            run_result(name, |x, s| {
                let (first, second) = la::qr(x, s["mode"].as_str().unwrap())?;
                check_result(s["second"].as_str().unwrap(), second);
                Ok(first.unwrap())
            });
        }
    }

    #[test]
    fn svd_values_only() {
        run_result("nl_svd_values_only", |x, s| {
            let (u, values, v) = la::svd(
                x,
                s["full_matrices"].as_bool().unwrap(),
                s["compute_uv"].as_bool().unwrap(),
            )?;
            assert!(u.is_none() && v.is_none());
            Ok(values)
        });
    }
}
