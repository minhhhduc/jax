//! Integration coverage for the keyword-only `subset_by_index` and
//! `sort_eigenvalues` options of `lax.linalg.eigh` and `lax.linalg.svd`.
//!
//! Goldens come from `tools/generate_jax_goldens.py::_linalg_options_cases`.
//! Numeric execution requires a live PJRT CPU backend and fails when none is
//! available.

#[path = "common/numeric.rs"]
mod numeric;

use std::any::Any;

use jax::Array;
use jax::_src::api::make_jaxpr;
use jax::_src::core::{CoreIrError, CoreIrValue, Jaxpr, ShapedArray};
use jax::_src::dtypes::DType;
use jax::_src::interpreters::mlir::{
    LoweringPlatform, lower_jaxpr_to_stablehlo_with_consts_for_platform,
};
use jax::_src::lax::linalg::{eigh_with_options, svd_with_options};
use jax::numpy::lax_numpy as jnp;
use num_bigint::BigInt;
use numeric::{case, check_error, check_result, dims, operand};
use serde_json::{Value, from_value};

fn dtype(name: &str) -> DType {
    DType::parse(name).unwrap_or_else(|| panic!("unknown dtype {name}"))
}

fn input_aval(spec: &Value) -> ShapedArray {
    let x = &spec["inputs"]["x"];
    ShapedArray::new(
        dims(x, "shape").into_iter().map(BigInt::from).collect(),
        dtype(x["dtype"].as_str().unwrap()),
        false,
    )
}

fn expected_avals(spec: &Value) -> Vec<(Vec<BigInt>, DType)> {
    spec["out_avals"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| {
            let [shape, dt] = entry.as_array().unwrap().as_slice() else {
                panic!("invalid aval entry {entry}");
            };
            let shape = from_value::<Vec<usize>>(shape.clone())
                .unwrap()
                .into_iter()
                .map(BigInt::from)
                .collect();
            (shape, dtype(dt.as_str().unwrap()))
        })
        .collect()
}

fn subset_opt(spec: &Value) -> Option<(i64, i64)> {
    from_value::<Option<[i64; 2]>>(spec["subset_by_index"].clone())
        .unwrap()
        .map(|[start, stop]| (start, stop))
}

fn lower_cpu(module: &str, jaxpr: &Jaxpr) -> Result<String, CoreIrError> {
    lower_jaxpr_to_stablehlo_with_consts_for_platform(module, jaxpr, &[], LoweringPlatform::Cpu)
        .map(|(mlir, _)| mlir)
}

fn out_shapes(jaxpr: &Jaxpr) -> Vec<(Vec<BigInt>, DType)> {
    jaxpr
        .out_avals()
        .iter()
        .map(|aval| {
            let cmp = aval.comparison().expect("shaped decomposition output");
            (cmp.shape.clone(), cmp.dtype)
        })
        .collect()
}

fn eqn_param<T: Clone + 'static>(jaxpr: &Jaxpr, primitive: &str, key: &str) -> T {
    let eqns = jaxpr.eqns();
    let eqns = eqns.read().unwrap();
    let eqn = eqns
        .iter()
        .find(|eqn| eqn.primitive().name().is_ok_and(|name| name == primitive))
        .unwrap_or_else(|| panic!("expected a {primitive} equation"));
    let stored = eqn
        .params()
        .read()
        .unwrap()
        .get(key)
        .cloned()
        .unwrap_or_else(|| panic!("expected {key} on the {primitive} equation"));
    (&*stored as &dyn Any)
        .downcast_ref::<T>()
        .cloned()
        .unwrap_or_else(|| panic!("unexpected type for {primitive}.{key}"))
}

fn check_aval(value: &CoreIrValue, expected: &(Vec<BigInt>, DType)) {
    let array = Array::from_core(value.clone()).unwrap();
    let shape: Vec<BigInt> = array.shape().iter().map(|&d| BigInt::from(d)).collect();
    assert_eq!((shape, array.dtype()), *expected);
}

fn trace_eigh(spec: &Value, sort: bool, subset: Option<(i64, i64)>) -> Result<Jaxpr, CoreIrError> {
    let lower = spec["lower"].as_bool().unwrap();
    let sym = spec["symmetrize_input"].as_bool().unwrap();
    make_jaxpr(
        |args| {
            let (v, w) = eigh_with_options(&args[0], lower, sym, sort, subset)?;
            Ok(vec![v, w])
        },
        &[input_aval(spec)],
    )
}

fn trace_svd(spec: &Value, subset: Option<(i64, i64)>) -> Result<Jaxpr, CoreIrError> {
    let full = spec["full_matrices"].as_bool().unwrap();
    let uv = spec["compute_uv"].as_bool().unwrap();
    make_jaxpr(
        |args| {
            let (u, s, vt) = svd_with_options(&args[0], full, uv, subset)?;
            Ok(vec![u.unwrap(), s, vt.unwrap()])
        },
        &[input_aval(spec)],
    )
}

#[test]
fn eigh_full_range_subset_matches_default_shapes_and_lowering() {
    let s = case("linalg_opt_eigh_full");
    let sort = s["sort_eigenvalues"].as_bool().unwrap();
    let subset = subset_opt(s).unwrap();
    let default_jaxpr = trace_eigh(s, sort, None).unwrap();
    let subset_jaxpr = trace_eigh(s, sort, Some(subset)).unwrap();

    assert_eq!(
        eqn_param::<Vec<i64>>(&subset_jaxpr, "eigh", "subset_by_index"),
        vec![subset.0, subset.1]
    );
    assert_eq!(out_shapes(&subset_jaxpr), out_shapes(&default_jaxpr));
    assert_eq!(out_shapes(&subset_jaxpr), expected_avals(s));

    let default_mlir = lower_cpu("eigh", &default_jaxpr).unwrap();
    let subset_mlir = lower_cpu("eigh", &subset_jaxpr).unwrap();
    assert!(
        subset_mlir.contains(s["target"].as_str().unwrap()),
        "{subset_mlir}"
    );
    assert_eq!(subset_mlir, default_mlir);
}

#[test]
fn eigh_sort_false_matches_default_on_cpu() {
    let s = case("linalg_opt_eigh_sort_false");
    let sort = s["sort_eigenvalues"].as_bool().unwrap();
    let default_jaxpr = trace_eigh(s, true, None).unwrap();
    let unsorted_jaxpr = trace_eigh(s, sort, None).unwrap();

    assert_eq!(
        eqn_param::<bool>(&unsorted_jaxpr, "eigh", "sort_eigenvalues"),
        sort
    );
    assert_eq!(out_shapes(&unsorted_jaxpr), out_shapes(&default_jaxpr));
    assert_eq!(out_shapes(&unsorted_jaxpr), expected_avals(s));
    assert_eq!(
        lower_cpu("eigh", &unsorted_jaxpr).unwrap(),
        lower_cpu("eigh", &default_jaxpr).unwrap(),
    );
}

#[test]
fn svd_full_range_subset_matches_default_shapes_and_lowering() {
    let s = case("linalg_opt_svd_full");
    let subset = subset_opt(s).unwrap();
    let default_jaxpr = trace_svd(s, None).unwrap();
    let subset_jaxpr = trace_svd(s, Some(subset)).unwrap();

    assert_eq!(
        eqn_param::<Vec<i64>>(&subset_jaxpr, "svd", "subset_by_index"),
        vec![subset.0, subset.1]
    );
    assert_eq!(out_shapes(&subset_jaxpr), out_shapes(&default_jaxpr));
    assert_eq!(out_shapes(&subset_jaxpr), expected_avals(s));

    let default_mlir = lower_cpu("svd", &default_jaxpr).unwrap();
    let subset_mlir = lower_cpu("svd", &subset_jaxpr).unwrap();
    assert!(
        subset_mlir.contains(s["target"].as_str().unwrap()),
        "{subset_mlir}"
    );
    assert_eq!(subset_mlir, default_mlir);
}

#[test]
fn eigh_partial_subset_reports_not_implemented_on_cpu() {
    let s = case("linalg_opt_eigh_partial");
    let jaxpr = trace_eigh(s, s["sort_eigenvalues"].as_bool().unwrap(), subset_opt(s)).unwrap();
    check_error(s, lower_cpu("eigh_partial", &jaxpr).unwrap_err());
    assert_eq!(out_shapes(&jaxpr), expected_avals(s));
}

#[test]
fn svd_partial_subset_reports_not_implemented_on_cpu() {
    let s = case("linalg_opt_svd_partial");
    let jaxpr = trace_svd(s, subset_opt(s)).unwrap();
    check_error(s, lower_cpu("svd_partial", &jaxpr).unwrap_err());
    assert_eq!(out_shapes(&jaxpr), expected_avals(s));
}

#[test]
fn svd_full_matrices_with_partial_subset_is_a_value_error() {
    let s = case("linalg_opt_svd_full_matrices_partial");
    check_error(s, trace_svd(s, subset_opt(s)).unwrap_err());
}

#[test]
fn full_range_subsets_execute_like_default() {
    let eigh = case("linalg_opt_eigh_full");
    let a = operand(eigh, "x");
    let lower = eigh["lower"].as_bool().unwrap();
    let sym = eigh["symmetrize_input"].as_bool().unwrap();
    let sort = eigh["sort_eigenvalues"].as_bool().unwrap();
    let (default_v, default_w) = eigh_with_options(&a, lower, sym, sort, None).unwrap();
    let (subset_v, subset_w) = eigh_with_options(&a, lower, sym, sort, subset_opt(eigh)).unwrap();
    let eigh_avals = expected_avals(eigh);
    check_aval(&default_v, &eigh_avals[0]);
    check_aval(&subset_v, &eigh_avals[0]);
    check_result("linalg_opt_eigh_full", default_w.clone());
    check_result("linalg_opt_eigh_full", subset_w.clone());
    check_result(
        eigh["delta"].as_str().unwrap(),
        jnp::subtract(&subset_w, &default_w).unwrap(),
    );
    let w = Array::from_core(subset_w.clone())
        .unwrap()
        .to_host::<f32>()
        .unwrap();
    assert!(w.as_slice().unwrap().windows(2).all(|p| p[0] <= p[1]));
    let eigh_recon = jnp::matmul(
        &jnp::multiply(&subset_v, &subset_w).unwrap(),
        &jnp::transpose(&subset_v, None).unwrap(),
    )
    .unwrap();
    check_result(eigh["recon"].as_str().unwrap(), eigh_recon);

    let svd = case("linalg_opt_svd_full");
    let b = operand(svd, "x");
    let full = svd["full_matrices"].as_bool().unwrap();
    let uv = svd["compute_uv"].as_bool().unwrap();
    let (default_u, default_s, default_vt) = svd_with_options(&b, full, uv, None).unwrap();
    let (subset_u, subset_s, subset_vt) = svd_with_options(&b, full, uv, subset_opt(svd)).unwrap();
    let (default_u, default_vt) = (default_u.unwrap(), default_vt.unwrap());
    let (subset_u, subset_vt) = (subset_u.unwrap(), subset_vt.unwrap());
    let svd_avals = expected_avals(svd);
    check_aval(&default_u, &svd_avals[0]);
    check_aval(&subset_u, &svd_avals[0]);
    check_aval(&default_vt, &svd_avals[2]);
    check_aval(&subset_vt, &svd_avals[2]);
    check_result("linalg_opt_svd_full", default_s.clone());
    check_result("linalg_opt_svd_full", subset_s.clone());
    check_result(
        svd["delta"].as_str().unwrap(),
        jnp::subtract(&subset_s, &default_s).unwrap(),
    );
    let s_host = Array::from_core(subset_s.clone())
        .unwrap()
        .to_host::<f32>()
        .unwrap();
    let s_vals = s_host.as_slice().unwrap();
    assert!(s_vals.iter().all(|&v| v >= 0.0));
    assert!(s_vals.windows(2).all(|p| p[0] >= p[1]));
    let svd_recon =
        jnp::matmul(&jnp::multiply(&subset_u, &subset_s).unwrap(), &subset_vt).unwrap();
    check_result(svd["recon"].as_str().unwrap(), svd_recon);
}
