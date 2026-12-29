//! Source-derived JVP coverage for the `lax.linalg` decompositions.
//!
//! Python assigns a differentiation rule to every decomposition primitive
//! (`jax/_src/lax/linalg.py`: `_lu_jvp_rule`, `qr_jvp_rule`, `_eigh_jvp_rule`,
//! `_svd_jvp_rule`). The Rust port registers the same four rules on
//! `lu_p`/`qr_p`/`eigh_p`/`svd_p`, so this test drives the public
//! `jax::api::jvp_array` facade over the public `jax::scipy::linalg` entry
//! points and compares every primal and tangent against Python JAX 0.12.1.
//!
//! Expectations live in `tests/fixtures/linalg_jvp_v12.json`, generated from
//! Python JAX 0.12.1 with float64 enabled (see the fixture's `generator`
//! field). Decompositions are only defined up to a per-column sign/phase in
//! their vector outputs (`v` for `eigh`, `u`/`vt` for `svd`, `q`/`r` for `qr`),
//! which differs between LAPACK and the host solver; the comparison derives
//! those phases from the Python primals and applies the same phases to the
//! Python tangents, so the tangent itself is still checked value by value.
//!
//! `jax.scipy.linalg.qr` and `jax.lax.linalg.qr` both lower through `qr_p`;
//! this test drives `jax::lax::linalg::qr_prim`, the public binding of that
//! primitive, so every source decomposition rule is exercised through its
//! registered primitive. Everything else goes through the `Array`-facing
//! facade.

use std::sync::LazyLock;

use jax::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use jax::_src::ndarray_host::{NdArrayStorage, NdArrayValue};
use jax::api::jvp_array;
use jax::lax::linalg::{eigh_with_options, qr_prim};
use jax::scipy::linalg as scipy_linalg;
use jax::{Array, jvp};
use num_complex::Complex64;
use serde_json::Value;

const FIXTURE: &str = include_str!("fixtures/linalg_jvp_v12.json");

/// Relative tolerance for float64 primals/tangents: Python differentiates the
/// LAPACK decomposition, the host backend uses its own solver, so the tangents
/// agree to solver round-off rather than bit-for-bit.
const TOL: f64 = 1e-8;

static FIXTURE_JSON: LazyLock<Value> =
    LazyLock::new(|| serde_json::from_str(FIXTURE).expect("linalg jvp fixture json"));

fn fixture() -> &'static Value {
    &FIXTURE_JSON
}

fn case(name: &str) -> &'static Value {
    fixture()["cases"]
        .as_array()
        .expect("cases array")
        .iter()
        .find(|case| case["name"].as_str() == Some(name))
        .unwrap_or_else(|| panic!("fixture case {name}"))
}

/// The Python error message recorded for a source-rejected differentiation.
fn fixture_error_message(name: &str) -> &'static str {
    let recorded = fixture()["source_errors"][name]
        .as_str()
        .expect("recorded source error");
    let (class, message) = recorded
        .split_once(": ")
        .unwrap_or_else(|| panic!("unclassed source error {recorded}"));
    assert_eq!(class, "NotImplementedError", "unexpected recorded class");
    message
}

/// One encoded array from the fixture (`kind` is `real` or `complex`).
#[derive(Clone, Debug)]
enum Tensor {
    Real {
        shape: Vec<usize>,
        values: Vec<f64>,
    },
    Complex {
        shape: Vec<usize>,
        values: Vec<Complex64>,
    },
}

impl Tensor {
    fn shape(&self) -> &[usize] {
        match self {
            Self::Real { shape, .. } | Self::Complex { shape, .. } => shape,
        }
    }

    fn decode(value: &Value) -> Self {
        let shape: Vec<usize> = value["shape"]
            .as_array()
            .expect("shape array")
            .iter()
            .map(|dim| dim.as_u64().expect("dimension") as usize)
            .collect();
        match value["kind"].as_str().expect("tensor kind") {
            "real" => Self::Real {
                shape,
                values: value["values"]
                    .as_array()
                    .expect("values array")
                    .iter()
                    .map(|value| value.as_f64().expect("real value"))
                    .collect(),
            },
            "complex" => {
                let re = value["re"].as_array().expect("re array");
                let im = value["im"].as_array().expect("im array");
                Self::Complex {
                    shape,
                    values: re
                        .iter()
                        .zip(im.iter())
                        .map(|(re, im)| {
                            Complex64::new(re.as_f64().expect("re"), im.as_f64().expect("im"))
                        })
                        .collect(),
                }
            }
            other => panic!("unknown tensor kind {other}"),
        }
    }

    fn array(&self) -> Array {
        let dims: Vec<isize> = self.shape().iter().map(|&dim| dim as isize).collect();
        let host = match self {
            Self::Real { values, .. } => NdArrayValue::from_vec_f64(values.clone()),
            Self::Complex { values, .. } => NdArrayValue::from_vec_c128(values.clone()),
        };
        Array::from_host(host.reshape(&dims).expect("reshape fixture tensor"))
    }

    fn core_value(&self) -> CoreIrValue {
        let dims: Vec<isize> = self.shape().iter().map(|&dim| dim as isize).collect();
        let host = match self {
            Self::Real { values, .. } => NdArrayValue::from_vec_f64(values.clone()),
            Self::Complex { values, .. } => NdArrayValue::from_vec_c128(values.clone()),
        };
        std::sync::Arc::new(host.reshape(&dims).expect("reshape fixture tensor")) as CoreIrValue
    }

    fn complex_values(&self) -> Vec<Complex64> {
        match self {
            Self::Real { values, .. } => values.iter().map(|&v| Complex64::new(v, 0.0)).collect(),
            Self::Complex { values, .. } => values.clone(),
        }
    }
}

fn host_tensor(value: &CoreIrValue) -> Tensor {
    let any = &**value as &dyn std::any::Any;
    let host = if let Some(host) = any.downcast_ref::<NdArrayValue>() {
        host.clone()
    } else if let Some(array) = any.downcast_ref::<Array>() {
        array.to_host().expect("device array to host")
    } else {
        panic!("expected a host or device array");
    };
    tensor_from_host(host)
}

fn tensor_from_host(host: NdArrayValue) -> Tensor {
    let shape = host.shape().to_vec();
    match host.storage() {
        NdArrayStorage::F64(values) => Tensor::Real {
            shape,
            values: values.clone(),
        },
        NdArrayStorage::I32(values) => Tensor::Real {
            shape,
            values: values.iter().map(|&value| value as f64).collect(),
        },
        NdArrayStorage::C128(values) => Tensor::Complex {
            shape,
            values: values.clone(),
        },
        other => panic!("expected f64/complex128 storage, got {other:?}"),
    }
}

fn array_tensor(array: &Array) -> Tensor {
    tensor_from_host(array.to_host().expect("array to host"))
}

fn case_input(case: &Value) -> Tensor {
    Tensor::decode(&case["input"])
}

fn case_tangent(case: &Value) -> Tensor {
    Tensor::decode(&case["tangent"])
}

fn case_primal(case: &Value, index: usize) -> Tensor {
    Tensor::decode(&case["primals"][index])
}

fn case_tangent_output(case: &Value, index: usize) -> Tensor {
    Tensor::decode(&case["tangent_outputs"][index])
}

fn assert_close(actual: &[Complex64], expected: &[Complex64], context: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{context}: length mismatch ({} vs {})",
        actual.len(),
        expected.len()
    );
    for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
        let tolerance = TOL * (1.0 + expected.norm());
        let error = (actual - expected).norm();
        assert!(
            error <= tolerance,
            "{context}: index {index}: {actual:?} != {expected:?} (error {error:e} > {tolerance:e})"
        );
    }
}

fn assert_shape(actual: &Tensor, expected: &Tensor, context: &str) {
    assert_eq!(
        actual.shape(),
        expected.shape(),
        "{context}: shape mismatch (actual {:?}, expected {:?})",
        actual.shape(),
        expected.shape()
    );
}

/// Phases aligning each column of `actual` with `expected`.
fn column_phases(expected: &[Complex64], actual: &[Complex64], rows: usize, cols: usize) -> Vec<Complex64> {
    (0..cols)
        .map(|col| {
            let mut dot = Complex64::new(0.0, 0.0);
            let mut norm = 0.0;
            for row in 0..rows {
                let index = row * cols + col;
                dot += expected[index].conj() * actual[index];
                norm += expected[index].norm_sqr();
            }
            assert!(norm > 1e-12, "expected column {col} is degenerate");
            dot / norm
        })
        .collect()
}

fn scale_columns(values: &[Complex64], phases: &[Complex64], rows: usize, cols: usize) -> Vec<Complex64> {
    let mut scaled = values.to_vec();
    for row in 0..rows {
        for col in 0..cols {
            scaled[row * cols + col] *= phases[col];
        }
    }
    scaled
}

fn scale_rows(values: &[Complex64], phases: &[Complex64], rows: usize, cols: usize) -> Vec<Complex64> {
    let mut scaled = values.to_vec();
    for row in 0..rows {
        for col in 0..cols {
            scaled[row * cols + col] *= phases[row];
        }
    }
    scaled
}

/// Row/column count of a tensor treated as a matrix.
fn matrix_dims(tensor: &Tensor, context: &str) -> (usize, usize) {
    match tensor.shape() {
        [rows, cols] => (*rows, *cols),
        other => panic!("{context}: expected a rank-2 tensor, got {other:?}"),
    }
}

/// Assert `actual` matches `expected` after applying `phases` to every column
/// (`columns = true`) or every row (`columns = false`) of the expectation.
fn assert_matrix(
    actual: &Tensor,
    expected: &Tensor,
    phases: &[Complex64],
    columns: bool,
    context: &str,
) {
    assert_shape(actual, expected, context);
    let (rows, cols) = matrix_dims(expected, context);
    let expected_values = expected.complex_values();
    let expected_values = if columns {
        scale_columns(&expected_values, phases, rows, cols)
    } else {
        scale_rows(&expected_values, phases, rows, cols)
    };
    assert_close(&actual.complex_values(), &expected_values, context);
}

/// `q`/`r` and `u`/`vt` shapes where one side is rank-2.
fn assert_tangent_shapes(actual: &[Tensor], expected: &[Tensor], context: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{context}: output count mismatch ({} vs {})",
        actual.len(),
        expected.len()
    );
    for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_shape(actual, expected, &format!("{context}: tangent {index}"));
    }
}

/// Assert a host array is an all-zero tangent.
fn assert_zero_host(host: &NdArrayValue, context: &str) {
    let zeros = match host.storage() {
        NdArrayStorage::Bool(values) => values.iter().all(|&value| !value),
        NdArrayStorage::I32(values) => values.iter().all(|&value| value == 0),
        NdArrayStorage::I64(values) => values.iter().all(|&value| value == 0),
        NdArrayStorage::F32(values) => values.iter().all(|&value| value == 0.0),
        NdArrayStorage::F64(values) => values.iter().all(|&value| value == 0.0),
        other => panic!("{context}: expected a zero tangent, got {other:?}"),
    };
    assert!(zeros, "{context}: expected an all-zero tangent");
}

/// Assert a non-differentiable output carries an all-zero tangent (source
/// `p2tz`: integer/boolean results have no derivative).
fn assert_zero_tangent(array: &Array, context: &str) {
    assert_zero_host(&array.to_host().expect("array to host"), context);
}

/// [`assert_zero_tangent`] for a `CoreIrValue` result of [`jvp`].
fn assert_zero_core_tangent(value: &CoreIrValue, context: &str) {
    let any = &**value as &dyn std::any::Any;
    let host = any
        .downcast_ref::<NdArrayValue>()
        .unwrap_or_else(|| panic!("{context}: expected a host array"));
    assert_zero_host(host, context);
}

fn identity_phases(count: usize) -> Vec<Complex64> {
    vec![Complex64::new(1.0, 0.0); count]
}

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

#[test]
fn lu_jvp_matches_python() {
    for name in ["lu_square_3x3", "lu_tall_4x3"] {
        let case = case(name);
        let a = case_input(case).array();
        let da = case_tangent(case).array();
        let (primals, tangents) = jvp_array(
            |args: &[Array]| scipy_linalg::lu(&args[0]),
            &[&a],
            &[&da],
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));

        // Primals: permutation matrix, unit-lower-triangular `l`, `u`.
        let (p, l, u) = (
            array_tensor(&primals.0),
            array_tensor(&primals.1),
            array_tensor(&primals.2),
        );
        for (index, actual) in [&p, &l, &u].into_iter().enumerate() {
            let cols = match actual.shape() {
                [_, cols] => *cols,
                _ => 1,
            };
            assert_matrix(
                actual,
                &case_primal(case, index),
                &identity_phases(cols),
                true,
                &format!("{name}: primal {index}"),
            );
        }

        // Tangents: row swaps carry no tangent, `l`/`u` differentiate.
        assert_zero_tangent(&tangents.0, &format!("{name}: d(p)"));
        let (dl, du) = (array_tensor(&tangents.1), array_tensor(&tangents.2));
        let expected_tangents = [
            case_tangent_output(case, 1),
            case_tangent_output(case, 2),
        ];
        assert_tangent_shapes(
            &[dl.clone(), du.clone()],
            &expected_tangents,
            &format!("{name}: tangents"),
        );
        for (index, actual) in [&dl, &du].into_iter().enumerate() {
            let cols = match actual.shape() {
                [_, cols] => *cols,
                _ => 1,
            };
            assert_matrix(
                actual,
                &expected_tangents[index],
                &identity_phases(cols),
                true,
                &format!("{name}: tangent {}", index + 1),
            );
        }
    }
}

#[test]
fn qr_jvp_matches_python() {
    // `jax::lax::linalg::qr_prim` binds `qr_p`; the source's `qr` rule is
    // registered on that primitive.
    let run = |tensor: &Tensor, tangent: &Tensor, pivoting: bool, full_matrices: bool| {
        jvp(
            |args: &[CoreIrValue]| qr_prim(&args[0], pivoting, full_matrices, false),
            &[tensor.core_value()],
            &[tangent.core_value()],
        )
        .expect("qr jvp")
    };

    for name in [
        "qr_tall_5x3_reduced",
        "qr_tall_5x3_full",
        "qr_wide_3x4_reduced",
        "qr_pivoted_5x3_reduced",
    ] {
        let case = case(name);
        let pivoting = case["params"]["pivoting"].as_bool().expect("pivoting");
        let full_matrices = case["params"]["full_matrices"]
            .as_bool()
            .expect("full_matrices");
        let (primals, tangents) = run(
            &case_input(case),
            &case_tangent(case),
            pivoting,
            full_matrices,
        );

        let q = host_tensor(&primals[0]);
        let r = host_tensor(&primals[1]);
        let dq = host_tensor(&tangents[0]);
        let dr = host_tensor(&tangents[1]);
        let expected_q = case_primal(case, 0);
        let expected_r = case_primal(case, 1);
        let expected_dq = case_tangent_output(case, 0);
        let expected_dr = case_tangent_output(case, 1);

        // `q` columns and `r` rows flip together, so one phase per `q` column.
        let (q_rows, q_cols) = matrix_dims(&expected_q, name);
        let phases = column_phases(
            &expected_q.complex_values(),
            &q.complex_values(),
            q_rows,
            q_cols,
        );
        assert_matrix(&q, &expected_q, &phases, true, &format!("{name}: q"));
        assert_matrix(&r, &expected_r, &phases, false, &format!("{name}: r"));
        assert_matrix(&dq, &expected_dq, &phases, true, &format!("{name}: dq"));
        assert_matrix(&dr, &expected_dr, &phases, false, &format!("{name}: dr"));

        if pivoting {
            assert_eq!(primals.len(), 3, "{name}: pivoted qr returns the permutation");
            let permutation = host_tensor(&primals[2]);
            let expected: Vec<f64> = case["permutation"]
                .as_array()
                .expect("permutation array")
                .iter()
                .map(|value| value.as_u64().expect("permutation entry") as f64)
                .collect();
            assert_shape(
                &permutation,
                &Tensor::Real {
                    shape: vec![expected.len()],
                    values: expected.clone(),
                },
                &format!("{name}: permutation shape"),
            );
            assert_close(
                &permutation.complex_values(),
                &expected
                    .iter()
                    .map(|&value| Complex64::new(value, 0.0))
                    .collect::<Vec<_>>(),
                &format!("{name}: permutation"),
            );
            // Column selection is piecewise constant, so its tangent is zero.
            assert_zero_core_tangent(&tangents[2], &format!("{name}: dp"));
        }
    }
}

#[test]
fn eigh_jvp_matches_python_for_real_and_complex_inputs() {
    for name in ["eigh_real_3x3", "eigh_complex_3x3"] {
        let case = case(name);
        let a = case_input(case).array();
        let da = case_tangent(case).array();
        let lower = case["params"]["lower"].as_bool().expect("lower");
        let (primals, tangents) = jvp_array(
            |args: &[Array]| {
                let (w, v) = scipy_linalg::eigh(&args[0], None, lower, false);
                (w, v.expect("eigh returns eigenvectors"))
            },
            &[&a],
            &[&da],
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));

        let w = array_tensor(&primals.0);
        let v = array_tensor(&primals.1);
        let dw = array_tensor(&tangents.0);
        let dv = array_tensor(&tangents.1);
        let expected_w = case_primal(case, 0);
        let expected_v = case_primal(case, 1);

        // Eigenvalues are ordered and unique, so they compare directly.
        assert_shape(&w, &expected_w, &format!("{name}: w"));
        assert_close(
            &w.complex_values(),
            &expected_w.complex_values(),
            &format!("{name}: w"),
        );

        // Eigenvectors carry one phase per column; `dw` is phase independent
        // (real) and `dv` follows the same phases.
        let (v_rows, v_cols) = matrix_dims(&expected_v, name);
        let phases = column_phases(
            &expected_v.complex_values(),
            &v.complex_values(),
            v_rows,
            v_cols,
        );
        assert_matrix(&v, &expected_v, &phases, true, &format!("{name}: v"));
        assert_shape(&dw, &case_tangent_output(case, 0), &format!("{name}: dw"));
        assert_close(
            &dw.complex_values(),
            &case_tangent_output(case, 0).complex_values(),
            &format!("{name}: dw"),
        );
        assert_matrix(
            &dv,
            &case_tangent_output(case, 1),
            &phases,
            true,
            &format!("{name}: dv"),
        );
    }
}

#[test]
fn svd_jvp_matches_python() {
    for name in ["svd_tall_4x3", "svd_wide_3x4"] {
        let case = case(name);
        let a = case_input(case).array();
        let da = case_tangent(case).array();
        let (primals, tangents) = jvp_array(
            |args: &[Array]| {
                let (u, s, vt) = scipy_linalg::svd(&args[0], false, true);
                (
                    u.expect("svd returns u"),
                    s,
                    vt.expect("svd returns vt"),
                )
            },
            &[&a],
            &[&da],
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));

        let u = array_tensor(&primals.0);
        let s = array_tensor(&primals.1);
        let vt = array_tensor(&primals.2);
        let du = array_tensor(&tangents.0);
        let ds = array_tensor(&tangents.1);
        let dvt = array_tensor(&tangents.2);

        // Singular values are ordered and unique.
        assert_shape(&s, &case_primal(case, 1), &format!("{name}: s"));
        assert_close(
            &s.complex_values(),
            &case_primal(case, 1).complex_values(),
            &format!("{name}: s"),
        );

        // Flipping the i-th singular pair flips `u[:, i]` and `vt[i, :]`
        // together, so one phase per singular value covers both.
        let expected_u = case_primal(case, 0);
        let expected_vt = case_primal(case, 2);
        let (u_rows, u_cols) = matrix_dims(&expected_u, name);
        let phases = column_phases(
            &expected_u.complex_values(),
            &u.complex_values(),
            u_rows,
            u_cols,
        );
        assert_matrix(&u, &expected_u, &phases, true, &format!("{name}: u"));
        assert_matrix(&vt, &expected_vt, &phases, false, &format!("{name}: vt"));

        assert_tangent_shapes(
            &[du.clone(), ds.clone(), dvt.clone()],
            &[
                case_tangent_output(case, 0),
                case_tangent_output(case, 1),
                case_tangent_output(case, 2),
            ],
            &format!("{name}: tangents"),
        );
        assert_matrix(
            &du,
            &case_tangent_output(case, 0),
            &phases,
            true,
            &format!("{name}: du"),
        );
        assert_close(
            &ds.complex_values(),
            &case_tangent_output(case, 1).complex_values(),
            &format!("{name}: ds"),
        );
        assert_matrix(
            &dvt,
            &case_tangent_output(case, 2),
            &phases,
            false,
            &format!("{name}: dvt"),
        );
    }
}

#[test]
fn svd_values_only_jvp_matches_python() {
    let case = case("svd_values_only_4x3");
    let a = case_input(case).array();
    let da = case_tangent(case).array();
    let (primals, tangents) = jvp_array(
        |args: &[Array]| scipy_linalg::svd(&args[0], false, false).1,
        &[&a],
        &[&da],
    )
    .expect("svd values-only jvp");

    assert_close(
        &array_tensor(&primals).complex_values(),
        &case_primal(case, 0).complex_values(),
        "svd_values_only_4x3: s",
    );
    assert_shape(
        &array_tensor(&tangents),
        &case_tangent_output(case, 0),
        "svd_values_only_4x3: ds",
    );
    assert_close(
        &array_tensor(&tangents).complex_values(),
        &case_tangent_output(case, 0).complex_values(),
        "svd_values_only_4x3: ds",
    );
}

#[test]
fn svd_jvp_rejects_full_matrices() {
    let case = case("svd_tall_4x3");
    let error = source_error(
        jvp(
            |args: &[CoreIrValue]| {
                let (u, s, vt) = scipy_linalg::svd(&args[0], true, true)?;
                Ok(vec![u.expect("u"), s, vt.expect("vt")])
            },
            &[case_input(case).core_value()],
            &[case_tangent(case).core_value()],
        )
        .expect_err("differentiating a full-matrices svd must fail"),
    );
    // `jax.jvp` reaches the rule through its jaxpr evaluation bridge, which
    // re-wraps rule failures as `RuntimeError` while keeping the source text;
    // the recorded Python message pins the source class (`NotImplementedError`).
    assert_eq!(error.class(), SourceErrorClass::RuntimeError);
    assert_eq!(
        error.message(),
        "Singular value decomposition JVP not implemented for full matrices"
    );
    assert_eq!(error.message(), fixture_error_message("svd_full_matrices"));
}

#[test]
fn eigh_jvp_rejects_partial_subset() {
    let case = case("eigh_real_3x3");
    let error = source_error(
        jvp(
            |args: &[CoreIrValue]| {
                let (v, w) = eigh_with_options(&args[0], true, true, true, Some((0, 1)))?;
                Ok(vec![v, w])
            },
            &[case_input(case).core_value()],
            &[case_tangent(case).core_value()],
        )
        .expect_err("differentiating a partial eigh must fail"),
    );
    assert_eq!(error.class(), SourceErrorClass::RuntimeError);
    assert_eq!(
        error.message(),
        "Derivatives not defined for partial eigen decomposition."
    );
    assert_eq!(error.message(), fixture_error_message("eigh_partial_subset"));
}
