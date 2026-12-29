//! Integration coverage for the keyword-only `subset_by_index` options of
//! `lax.linalg.eigh` and `lax.linalg.svd`.
//!
//! Python accepts `subset_by_index` for both decompositions and only supports
//! the full range on CPU/GPU: a partial range is rejected by the LAPACK
//! lowering, and `svd` additionally rejects a partial subset combined with
//! `full_matrices=True` during abstract evaluation.
//!
//! Tracing and lowering run without a PJRT plugin, so the option plumbing and
//! rejection paths are always exercised. Live numeric comparison against the
//! default decompositions additionally requires `JAX_PJRT_PLUGIN_PATH` (or the
//! frontend `PJRT_CPU_PLUGIN_PATH`).

use std::any::Any;
use std::sync::Arc;

use jax::_src::api::make_jaxpr;
use jax::_src::core::{CoreIrError, CoreIrValue, Jaxpr, ShapedArray, SourceError, SourceErrorClass};
use jax::_src::dtypes::DType;
use jax::_src::interpreters::mlir::{
    LoweringPlatform, lower_jaxpr_to_stablehlo_with_consts_for_platform,
};
use jax::_src::lax::linalg::{eigh_with_options, svd_with_options};
use jax::_src::ndarray_host::{NdArrayStorage, NdArrayValue};
use num_bigint::BigInt;

fn shaped_f32(dims: &[usize]) -> ShapedArray {
    ShapedArray::new(
        dims.iter().map(|&dim| BigInt::from(dim)).collect(),
        DType::Float32,
        false,
    )
}

fn f32_arr(dims: &[usize], data: Vec<f32>) -> CoreIrValue {
    let dims: Vec<isize> = dims.iter().map(|&dim| dim as isize).collect();
    Arc::new(NdArrayValue::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn host_value(value: &CoreIrValue) -> NdArrayValue {
    let any = &**value as &dyn Any;
    if let Some(host) = any.downcast_ref::<NdArrayValue>() {
        host.clone()
    } else if let Some(array) = any.downcast_ref::<jax::_src::array::Array>() {
        array.to_host().unwrap()
    } else {
        panic!("expected host or device array");
    }
}

fn shape_of(value: &CoreIrValue) -> Vec<usize> {
    host_value(value).shape().to_vec()
}

fn f32_values(value: &CoreIrValue) -> Vec<f32> {
    match host_value(value).storage() {
        NdArrayStorage::F32(values) => values.clone(),
        other => panic!("expected float32 storage, got {other:?}"),
    }
}

fn f32_to_f64(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&value| value as f64).collect()
}

fn assert_close(actual: &[f64], expected: &[f64], tolerance: f64, context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: {actual:?} != {expected:?}");
    for (index, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - b).abs() <= tolerance,
            "{context}: index {index}: {a} != {b} (actual {actual:?}, expected {expected:?})"
        );
    }
}

/// Row-major `[rows, inner] @ [inner, cols]`.
fn matmul(a: &[f64], b: &[f64], rows: usize, inner: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    for row in 0..rows {
        for column in 0..cols {
            let mut sum = 0.0;
            for k in 0..inner {
                sum += a[row * inner + k] * b[k * cols + column];
            }
            out[row * cols + column] = sum;
        }
    }
    out
}

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

/// Lower a jaxpr for the CPU platform (the LAPACK custom-call path).
fn lower_cpu(module: &str, jaxpr: &Jaxpr) -> Result<String, CoreIrError> {
    lower_jaxpr_to_stablehlo_with_consts_for_platform(
        module,
        jaxpr,
        &[],
        LoweringPlatform::Cpu,
    )
    .map(|(mlir, _remaining)| mlir)
}

fn out_shapes(jaxpr: &Jaxpr) -> Vec<(Vec<BigInt>, DType)> {
    jaxpr
        .out_avals()
        .iter()
        .map(|aval| {
            let comparison = aval
                .comparison()
                .expect("decomposition outputs are shaped arrays");
            (comparison.shape.clone(), comparison.dtype)
        })
        .collect()
}

/// The `subset_by_index` parameter recorded on the traced `eigh`/`svd` equation.
fn subset_param(jaxpr: &Jaxpr, primitive: &str) -> Vec<i64> {
    let eqns = jaxpr.eqns().read().unwrap().clone();
    let eqn = eqns
        .iter()
        .find(|eqn| {
            eqn.primitive()
                .name()
                .map(|name| name == primitive)
                .unwrap_or(false)
        })
        .unwrap_or_else(|| panic!("expected a {primitive} equation"));
    let params = eqn.params();
    let stored = params
        .read()
        .unwrap()
        .get("subset_by_index")
        .cloned()
        .unwrap_or_else(|| panic!("expected subset_by_index on the {primitive} equation"));
    (&*stored as &dyn Any)
        .downcast_ref::<Vec<i64>>()
        .cloned()
        .unwrap_or_else(|| panic!("subset_by_index must be stored as [start, stop]"))
}

const EIGH_MATRIX: [f32; 9] = [4.0, 1.0, 2.0, 1.0, 3.0, 0.0, 2.0, 0.0, 5.0];
const SVD_MATRIX: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

#[test]
fn eigh_full_range_subset_matches_default_shapes_and_lowering() {
    let in_avals = [shaped_f32(&[3, 3])];
    let default_jaxpr = make_jaxpr(
        |args| {
            let (v, w) = eigh_with_options(&args[0], true, true, true, None)?;
            Ok(vec![v, w])
        },
        &in_avals,
    )
    .unwrap();
    let subset_jaxpr = make_jaxpr(
        |args| {
            let (v, w) = eigh_with_options(&args[0], true, true, true, Some((0, 3)))?;
            Ok(vec![v, w])
        },
        &in_avals,
    )
    .unwrap();

    assert_eq!(subset_param(&subset_jaxpr, "eigh"), vec![0, 3]);
    assert_eq!(out_shapes(&subset_jaxpr), out_shapes(&default_jaxpr));
    assert_eq!(
        out_shapes(&subset_jaxpr),
        vec![
            (vec![BigInt::from(3), BigInt::from(3)], DType::Float32),
            (vec![BigInt::from(3)], DType::Float32),
        ]
    );

    let default_mlir = lower_cpu("eigh", &default_jaxpr).unwrap();
    let subset_mlir = lower_cpu("eigh", &subset_jaxpr).unwrap();
    assert!(subset_mlir.contains("@lapack_ssyevd_ffi"), "{subset_mlir}");
    assert_eq!(
        subset_mlir, default_mlir,
        "a full-range subset must lower exactly like the default eigh"
    );
}

#[test]
fn eigh_sort_false_matches_default_on_cpu() {
    let in_avals = [shaped_f32(&[3, 3])];
    let default_jaxpr = make_jaxpr(
        |args| {
            let (v, w) = eigh_with_options(&args[0], true, true, true, None)?;
            Ok(vec![v, w])
        },
        &in_avals,
    )
    .unwrap();
    let unsorted_jaxpr = make_jaxpr(
        |args| {
            let (v, w) = eigh_with_options(&args[0], true, true, false, None)?;
            Ok(vec![v, w])
        },
        &in_avals,
    )
    .unwrap();

    let eqns = unsorted_jaxpr.eqns().read().unwrap().clone();
    let eqn = eqns
        .iter()
        .find(|eqn| eqn.primitive().name().map(|name| name == "eigh").unwrap_or(false))
        .expect("expected an eigh equation");
    let sort = eqn
        .params()
        .read()
        .unwrap()
        .get("sort_eigenvalues")
        .cloned()
        .expect("expected sort_eigenvalues on the eigh equation");
    assert_eq!(*((&*sort as &dyn Any).downcast_ref::<bool>().unwrap()), false);

    assert_eq!(out_shapes(&unsorted_jaxpr), out_shapes(&default_jaxpr));
    assert_eq!(
        lower_cpu("eigh", &unsorted_jaxpr).unwrap(),
        lower_cpu("eigh", &default_jaxpr).unwrap(),
        "the CPU LAPACK path ignores sort_eigenvalues, as in Python"
    );
}

#[test]
fn svd_full_range_subset_matches_default_shapes_and_lowering() {
    let in_avals = [shaped_f32(&[3, 2])];
    let default_jaxpr = make_jaxpr(
        |args| {
            let (u, s, vt) = svd_with_options(&args[0], false, true, None)?;
            Ok(vec![u.unwrap(), s, vt.unwrap()])
        },
        &in_avals,
    )
    .unwrap();
    let subset_jaxpr = make_jaxpr(
        |args| {
            let (u, s, vt) = svd_with_options(&args[0], false, true, Some((0, 2)))?;
            Ok(vec![u.unwrap(), s, vt.unwrap()])
        },
        &in_avals,
    )
    .unwrap();

    assert_eq!(subset_param(&subset_jaxpr, "svd"), vec![0, 2]);
    assert_eq!(out_shapes(&subset_jaxpr), out_shapes(&default_jaxpr));
    // Reduced SVD of a 3x2 matrix: `u` is 3x2, `s` has 2 entries, `vt` is 2x2.
    assert_eq!(
        out_shapes(&subset_jaxpr),
        vec![
            (vec![BigInt::from(3), BigInt::from(2)], DType::Float32),
            (vec![BigInt::from(2)], DType::Float32),
            (vec![BigInt::from(2), BigInt::from(2)], DType::Float32),
        ]
    );

    let default_mlir = lower_cpu("svd", &default_jaxpr).unwrap();
    let subset_mlir = lower_cpu("svd", &subset_jaxpr).unwrap();
    assert!(subset_mlir.contains("@lapack_sgesdd_ffi"), "{subset_mlir}");
    assert_eq!(
        subset_mlir, default_mlir,
        "a full-range subset must lower exactly like the default svd"
    );
}

#[test]
fn eigh_partial_subset_reports_not_implemented_on_cpu() {
    let jaxpr = make_jaxpr(
        |args| {
            let (v, w) = eigh_with_options(&args[0], true, true, true, Some((0, 1)))?;
            Ok(vec![v, w])
        },
        &[shaped_f32(&[3, 3])],
    )
    .unwrap();

    // Abstract evaluation honours the subset: a single eigenvalue is retained.
    assert_eq!(
        out_shapes(&jaxpr),
        vec![
            (vec![BigInt::from(3), BigInt::from(3)], DType::Float32),
            (vec![BigInt::from(1)], DType::Float32),
        ]
    );

    let error = source_error(lower_cpu("eigh_partial", &jaxpr).unwrap_err());
    assert_eq!(error.class(), SourceErrorClass::NotImplementedError);
    assert_eq!(
        error.message(),
        "subset_by_index not supported on CPU and GPU"
    );
}

#[test]
fn svd_partial_subset_reports_not_implemented_on_cpu() {
    let jaxpr = make_jaxpr(
        |args| {
            let (u, s, vt) = svd_with_options(&args[0], false, true, Some((0, 1)))?;
            Ok(vec![u.unwrap(), s, vt.unwrap()])
        },
        &[shaped_f32(&[3, 2])],
    )
    .unwrap();

    // Abstract evaluation truncates the reduced SVD to the requested subset.
    assert_eq!(
        out_shapes(&jaxpr),
        vec![
            (vec![BigInt::from(3), BigInt::from(1)], DType::Float32),
            (vec![BigInt::from(1)], DType::Float32),
            (vec![BigInt::from(1), BigInt::from(2)], DType::Float32),
        ]
    );

    let error = source_error(lower_cpu("svd_partial", &jaxpr).unwrap_err());
    assert_eq!(error.class(), SourceErrorClass::NotImplementedError);
    assert_eq!(
        error.message(),
        "subset_by_index not implemented for CPU and GPU"
    );
}

#[test]
fn svd_full_matrices_with_partial_subset_is_a_value_error() {
    let error = source_error(
        make_jaxpr(
            |args| {
                let (u, s, vt) = svd_with_options(&args[0], true, true, Some((0, 1)))?;
                Ok(vec![u.unwrap(), s, vt.unwrap()])
            },
            &[shaped_f32(&[3, 2])],
        )
        .unwrap_err(),
    );
    assert_eq!(
        error.message(),
        "full_matrices and subset_by_index cannot both be set"
    );
    assert_eq!(error.class(), SourceErrorClass::ValueError);
}

/// Full-range subsets must produce the same values as the default decompositions.
///
/// Numeric execution needs a live PJRT CPU backend; without one the traced
/// StableHLO is identical (asserted above), so this check is skipped like the
/// repository's other plugin-dependent tests.
#[test]
fn full_range_subsets_execute_like_default_when_pjrt_cpu_is_available() {
    if jax::_src::api::default_cpu_backend().is_err() {
        println!("SKIP: no PJRT CPU backend is available (set JAX_PJRT_PLUGIN_PATH)");
        return;
    }

    // eigh: the full-range subset keeps every eigenpair.
    let a = f32_arr(&[3, 3], EIGH_MATRIX.to_vec());
    let (default_v, default_w) = eigh_with_options(&a, true, true, true, None).unwrap();
    let (subset_v, subset_w) = eigh_with_options(&a, true, true, true, Some((0, 3))).unwrap();
    assert_eq!(shape_of(&subset_v), shape_of(&default_v));
    assert_eq!(shape_of(&subset_w), shape_of(&default_w));
    let default_values = f32_to_f64(&f32_values(&default_w));
    let subset_values = f32_to_f64(&f32_values(&subset_w));
    assert_close(
        &subset_values,
        &default_values,
        1e-4,
        "full-range eigh subset must match the default eigenvalues",
    );
    assert!(subset_values[0] <= subset_values[1] && subset_values[1] <= subset_values[2]);

    // `v @ diag(w) @ v^T` reconstructs the input, independent of eigenvector signs.
    let v = f32_to_f64(&f32_values(&subset_v));
    let mut scaled = vec![0.0; 9];
    let mut vt = vec![0.0; 9];
    for row in 0..3 {
        for column in 0..3 {
            scaled[row * 3 + column] = v[row * 3 + column] * subset_values[column];
            vt[row * 3 + column] = v[column * 3 + row];
        }
    }
    assert_close(
        &matmul(&scaled, &vt, 3, 3, 3),
        &f32_to_f64(&EIGH_MATRIX),
        1e-3,
        "full-range eigh subset output must still diagonalize the input",
    );

    // svd: the full-range subset keeps every singular triplet.
    let b = f32_arr(&[3, 2], SVD_MATRIX.to_vec());
    let (default_u, default_s, default_vt) = svd_with_options(&b, false, true, None).unwrap();
    let (subset_u, subset_s, subset_vt) =
        svd_with_options(&b, false, true, Some((0, 2))).unwrap();
    let (default_u, default_vt) = (default_u.unwrap(), default_vt.unwrap());
    let (subset_u, subset_vt) = (subset_u.unwrap(), subset_vt.unwrap());
    assert_eq!(shape_of(&subset_u), shape_of(&default_u));
    assert_eq!(shape_of(&subset_s), shape_of(&default_s));
    assert_eq!(shape_of(&subset_vt), shape_of(&default_vt));
    let default_values = f32_to_f64(&f32_values(&default_s));
    let subset_values = f32_to_f64(&f32_values(&subset_s));
    assert_close(
        &subset_values,
        &default_values,
        1e-4,
        "full-range svd subset must match the default singular values",
    );
    assert!(subset_values.iter().all(|value| *value >= 0.0));
    assert!(subset_values[0] >= subset_values[1]);

    let u = f32_to_f64(&f32_values(&subset_u));
    let vt = f32_to_f64(&f32_values(&subset_vt));
    let mut scaled = vec![0.0; 6];
    for row in 0..3 {
        for column in 0..2 {
            scaled[row * 2 + column] = u[row * 2 + column] * subset_values[column];
        }
    }
    assert_close(
        &matmul(&scaled, &vt, 3, 2, 2),
        &f32_to_f64(&SVD_MATRIX),
        1e-3,
        "full-range svd subset output must still reconstruct the input",
    );
}
