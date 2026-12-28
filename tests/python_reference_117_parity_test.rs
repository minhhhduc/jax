//! Full random-input parity reference recorded ONCE from Python JAX 0.12.1 (`jaxlib 0.12.1`, x64 disabled).
//! Fixture: `tests/fixtures/python_reference_117_v12.json` (1 fixed seeded dataset, seed=20261225, 117 outputs).

use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::lax::eval::value_as_ndarray_host;
use jax::_src::nn::functions as nn;
use jax::_src::numpy::{linalg as nla, reductions as red, setops, sorting};
use jax::numpy::fft;
use jax::scipy::{linalg as sla, special as sp, stats};
use num_complex::Complex32;
use serde_json::Value;

fn fixture() -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/python_reference_117_v12.json");
    let text = std::fs::read_to_string(&path).expect("read python_reference_117_v12.json");
    serde_json::from_str(&text).expect("parse python_reference_117_v12.json")
}

fn decode(v: &Value) -> NdArrayValue {
    let shape: Vec<usize> = v["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d.as_u64().unwrap() as usize)
        .collect();
    let data = v["data"].as_array().unwrap();
    let storage = match v["dtype"].as_str().unwrap() {
        "f32" => NdArrayStorage::F32(
            data.iter()
                .map(|x| match x {
                    Value::Null => f32::NAN,
                    Value::String(s) if s == "inf" => f32::INFINITY,
                    Value::String(s) if s == "-inf" => f32::NEG_INFINITY,
                    other => other.as_f64().unwrap() as f32,
                })
                .collect(),
        ),
        "c64" => NdArrayStorage::C64(
            data.iter()
                .map(|p| {
                    let arr = p.as_array().unwrap();
                    Complex32::new(arr[0].as_f64().unwrap() as f32, arr[1].as_f64().unwrap() as f32)
                })
                .collect(),
        ),
        "i32" => NdArrayStorage::I32(data.iter().map(|x| x.as_i64().unwrap() as i32).collect()),
        "bool" => NdArrayStorage::Bool(data.iter().map(|x| x.as_bool().unwrap()).collect()),
        other => panic!("unexpected dtype: {other}"),
    };
    NdArrayValue::from_storage(shape, storage).unwrap()
}

fn val(fx: &Value, key: &str) -> CoreIrValue {
    Arc::new(decode(&fx["inputs"][key])) as CoreIrValue
}

fn exp(fx: &Value, key: &str) -> NdArrayValue {
    decode(&fx["outputs"][key])
}

fn check(
    errors: &mut Vec<String>,
    label: &str,
    actual_res: Result<CoreIrValue, String>,
    expected: &NdArrayValue,
    tol: f32,
) {
    let actual_val = match actual_res {
        Ok(v) => v,
        Err(e) => {
            errors.push(format!("{label}: ERR {e}"));
            return;
        }
    };
    let actual = match value_as_ndarray_host(&actual_val) {
        Ok(h) => h,
        Err(e) => {
            errors.push(format!("{label}: not NdArrayValue ({e})"));
            return;
        }
    };
    if actual.shape() != expected.shape() {
        errors.push(format!(
            "{label}: shape {:?} != {:?}",
            actual.shape(),
            expected.shape()
        ));
        return;
    }
    match (actual.storage(), expected.storage()) {
        (NdArrayStorage::F32(a), NdArrayStorage::F32(e)) => {
            for (i, (&av, &ev)) in a.iter().zip(e.iter()).enumerate() {
                if ev.is_nan() {
                    if !av.is_nan() {
                        errors.push(format!("{label}[{i}]: {av} != NaN"));
                        return;
                    }
                } else if ev.is_infinite() {
                    if av != ev {
                        errors.push(format!("{label}[{i}]: {av} != {ev}"));
                        return;
                    }
                } else {
                    let diff = (av - ev).abs();
                    if diff > tol + tol * ev.abs() {
                        errors.push(format!("{label}[{i}]: {av} != {ev} (diff={diff:.3e})"));
                        return;
                    }
                }
            }
        }
        (NdArrayStorage::C64(a), NdArrayStorage::C64(e)) => {
            for (i, (&av, &ev)) in a.iter().zip(e.iter()).enumerate() {
                let diff = (av - ev).norm();
                if diff > tol + tol * ev.norm() {
                    errors.push(format!("{label}[{i}]: {av} != {ev} (diff={diff:.3e})"));
                    return;
                }
            }
        }
        (NdArrayStorage::I32(a), NdArrayStorage::I32(e)) => {
            if a != e {
                let pos = a.iter().zip(e.iter()).position(|(x, y)| x != y).unwrap_or(0);
                errors.push(format!("{label}[{pos}]: {} != {}", a[pos], e[pos]));
            }
        }
        (NdArrayStorage::Bool(a), NdArrayStorage::Bool(e)) => {
            if a != e {
                let pos = a.iter().zip(e.iter()).position(|(x, y)| x != y).unwrap_or(0);
                errors.push(format!("{label}[{pos}]: {} != {}", a[pos], e[pos]));
            }
        }
        (a, e) => errors.push(format!("{label}: dtype mismatch {a:?} vs {e:?}")),
    }
}

fn finish(errors: Vec<String>) {
    assert!(
        errors.is_empty(),
        "{} reference mismatch(es):\n  - {}",
        errors.len(),
        errors.join("\n  - ")
    );
}

#[test]
fn python_reference_117_nn_27_functions() {
    let fx = fixture();
    let x = val(&fx, "x2d");
    let labels = val(&fx, "labels");
    let mut e = Vec::new();
    let s = |r: Result<CoreIrValue, _>| r.map_err(|err| format!("{err}"));

    check(&mut e, "nn_relu", s(nn::relu(&x)), &exp(&fx, "nn_relu"), 1e-5);
    check(&mut e, "nn_leaky_relu", s(nn::leaky_relu(&x, 0.2)), &exp(&fx, "nn_leaky_relu"), 1e-5);
    check(&mut e, "nn_elu", s(nn::elu(&x, 1.3)), &exp(&fx, "nn_elu"), 1e-5);
    check(&mut e, "nn_sigmoid", s(nn::sigmoid(&x)), &exp(&fx, "nn_sigmoid"), 1e-5);
    check(&mut e, "nn_log_sigmoid", s(nn::log_sigmoid(&x)), &exp(&fx, "nn_log_sigmoid"), 1e-5);
    check(&mut e, "nn_softplus", s(nn::softplus(&x)), &exp(&fx, "nn_softplus"), 1e-5);
    check(&mut e, "nn_silu", s(nn::silu(&x)), &exp(&fx, "nn_silu"), 1e-5);
    check(&mut e, "nn_gelu_exact", s(nn::gelu(&x, false)), &exp(&fx, "nn_gelu_exact"), 1e-4);
    check(&mut e, "nn_gelu_approx", s(nn::gelu(&x, true)), &exp(&fx, "nn_gelu_approx"), 1e-4);
    check(&mut e, "nn_log_softmax", s(nn::log_softmax(&x)), &exp(&fx, "nn_log_softmax"), 1e-4);
    check(&mut e, "nn_softmax", s(nn::softmax(&x)), &exp(&fx, "nn_softmax"), 1e-5);
    check(&mut e, "nn_celu", s(nn::celu(&x, 0.8)), &exp(&fx, "nn_celu"), 1e-5);
    check(&mut e, "nn_selu", s(nn::selu(&x)), &exp(&fx, "nn_selu"), 1e-5);
    check(&mut e, "nn_mish", s(nn::mish(&x)), &exp(&fx, "nn_mish"), 1e-4);
    check(&mut e, "nn_logsumexp", s(nn::logsumexp(&x)), &exp(&fx, "nn_logsumexp"), 1e-4);
    check(&mut e, "nn_logmeanexp", s(nn::logmeanexp(&x)), &exp(&fx, "nn_logmeanexp"), 1e-4);
    check(&mut e, "nn_standardize", s(nn::standardize(&x, 1e-5)), &exp(&fx, "nn_standardize"), 1e-4);
    check(&mut e, "nn_squareplus", s(nn::squareplus(&x, 4.0)), &exp(&fx, "nn_squareplus"), 1e-5);
    check(&mut e, "nn_soft_sign", s(nn::soft_sign(&x)), &exp(&fx, "nn_soft_sign"), 1e-5);
    check(&mut e, "nn_hard_tanh", s(nn::hard_tanh(&x)), &exp(&fx, "nn_hard_tanh"), 1e-5);
    check(&mut e, "nn_relu6", s(nn::relu6(&x)), &exp(&fx, "nn_relu6"), 1e-5);
    check(&mut e, "nn_hard_sigmoid", s(nn::hard_sigmoid(&x)), &exp(&fx, "nn_hard_sigmoid"), 1e-5);
    check(&mut e, "nn_hard_silu", s(nn::hard_silu(&x)), &exp(&fx, "nn_hard_silu"), 1e-5);
    check(&mut e, "nn_sparse_plus", s(nn::sparse_plus(&x)), &exp(&fx, "nn_sparse_plus"), 1e-5);
    check(&mut e, "nn_sparse_sigmoid", s(nn::sparse_sigmoid(&x)), &exp(&fx, "nn_sparse_sigmoid"), 1e-5);
    check(&mut e, "nn_glu", s(nn::glu(&x)), &exp(&fx, "nn_glu"), 1e-5);
    check(&mut e, "nn_one_hot", s(nn::one_hot(&labels, 6)), &exp(&fx, "nn_one_hot"), 1e-5);
    finish(e);
}

#[test]
fn python_reference_117_fft_8_functions() {
    let fx = fixture();
    let v1d = val(&fx, "v1d");
    let c1d = val(&fx, "c1d");
    let c2d = val(&fx, "c2d");
    let mut e = Vec::new();
    let s = |r: Result<CoreIrValue, _>| r.map_err(|err| format!("{err}"));

    check(&mut e, "fft_1d", s(fft::fft(&c1d, None, "backward")), &exp(&fx, "fft_1d"), 1e-4);
    check(&mut e, "ifft_1d", s(fft::ifft(&c1d, None, "backward")), &exp(&fx, "ifft_1d"), 1e-4);
    check(&mut e, "fft_2d", s(fft::fft(&c2d, None, "backward")), &exp(&fx, "fft_2d"), 1e-4);
    check(&mut e, "ifft_2d", s(fft::ifft(&c2d, None, "backward")), &exp(&fx, "ifft_2d"), 1e-4);
    match fft::rfft(&v1d, None, "backward") {
        Ok(rf) => {
            check(&mut e, "rfft_1d", Ok(rf.clone()), &exp(&fx, "rfft_1d"), 1e-4);
            check(&mut e, "irfft_1d", s(fft::irfft(&rf, Some(32), "backward")), &exp(&fx, "irfft_1d"), 1e-4);
        }
        Err(err) => e.push(format!("rfft_1d: ERR {err}")),
    }
    check(&mut e, "fftshift_1d", s(fft::fftshift(&v1d)), &exp(&fx, "fftshift_1d"), 1e-5);
    check(&mut e, "ifftshift_1d", s(fft::ifftshift(&v1d)), &exp(&fx, "ifftshift_1d"), 1e-5);
    finish(e);
}

#[test]
fn python_reference_117_numpy_linalg_19_functions() {
    let fx = fixture();
    let mat = val(&fx, "mat");
    let sym = val(&fx, "sym");
    let spd = val(&fx, "spd");
    let rhs_v = val(&fx, "rhs_v");
    let rhs_m = val(&fx, "rhs_m");
    let rect = val(&fx, "rect");
    let v3a = val(&fx, "v3a");
    let v3b = val(&fx, "v3b");
    let va = val(&fx, "vec_a");
    let vb = val(&fx, "vec_b");
    let mut e = Vec::new();
    let s = |r: Result<CoreIrValue, _>| r.map_err(|err| format!("{err}"));

    check(&mut e, "la_norm_fro", s(nla::norm(&mat, Some("fro"), None, false)), &exp(&fx, "la_norm_fro"), 1e-4);
    check(&mut e, "la_norm_1", s(nla::norm(&mat, Some("1"), None, false)), &exp(&fx, "la_norm_1"), 1e-4);
    check(&mut e, "la_norm_inf", s(nla::norm(&mat, Some("inf"), None, false)), &exp(&fx, "la_norm_inf"), 1e-4);
    check(&mut e, "la_norm_2", s(nla::norm(&mat, Some("2"), None, false)), &exp(&fx, "la_norm_2"), 1e-4);
    check(&mut e, "la_det", s(nla::det(&mat)), &exp(&fx, "la_det"), 1e-3);
    check(&mut e, "la_inv", s(nla::inv(&mat)), &exp(&fx, "la_inv"), 1e-4);
    check(&mut e, "la_solve_v", s(nla::solve(&mat, &rhs_v)), &exp(&fx, "la_solve_v"), 1e-4);
    check(&mut e, "la_solve_m", s(nla::solve(&mat, &rhs_m)), &exp(&fx, "la_solve_m"), 1e-4);
    check(&mut e, "la_mpow_3", s(nla::matrix_power(&mat, 3)), &exp(&fx, "la_mpow_3"), 1e-3);
    check(&mut e, "la_cholesky", s(nla::cholesky(&spd)), &exp(&fx, "la_cholesky"), 1e-4);
    check(
        &mut e,
        "la_svd_vals",
        nla::svd(&rect, false, false).map(|(_, sv, _)| sv).map_err(|err| format!("{err}")),
        &exp(&fx, "la_svd_vals"),
        1e-4,
    );
    check(&mut e, "la_eigvalsh", s(nla::eigvalsh(&sym)), &exp(&fx, "la_eigvalsh"), 1e-4);
    match nla::slogdet(&mat) {
        Ok((sgn, ld)) => {
            check(&mut e, "la_slogdet_sign", Ok(sgn), &exp(&fx, "la_slogdet_sign"), 1e-4);
            check(&mut e, "la_slogdet_logabs", Ok(ld), &exp(&fx, "la_slogdet_logabs"), 1e-4);
        }
        Err(err) => e.push(format!("la_slogdet: ERR {err}")),
    }
    check(&mut e, "la_trace", s(nla::trace(&mat)), &exp(&fx, "la_trace"), 1e-4);
    check(&mut e, "la_diagonal", s(nla::diagonal(&mat, 1)), &exp(&fx, "la_diagonal"), 1e-5);
    check(&mut e, "la_outer", s(nla::outer(&va, &vb)), &exp(&fx, "la_outer"), 1e-5);
    check(&mut e, "la_vecdot", s(nla::vecdot(&v3a, &v3b)), &exp(&fx, "la_vecdot"), 1e-4);
    check(&mut e, "la_cross", s(nla::cross(&v3a, &v3b)), &exp(&fx, "la_cross"), 1e-4);
    finish(e);
}

#[test]
fn python_reference_117_scipy_special_21_functions() {
    let fx = fixture();
    let x = val(&fx, "x2d");
    let pos = val(&fx, "x_pos");
    let prob = val(&fx, "x_prob");
    let sm = val(&fx, "x_small");
    let unit = val(&fx, "x_unit");
    let xz = val(&fx, "x_zero");
    let mut e = Vec::new();
    let s = |r: Result<CoreIrValue, _>| r.map_err(|err| format!("{err}"));

    check(&mut e, "sp_gammaln", s(sp::gammaln(&pos)), &exp(&fx, "sp_gammaln"), 1e-4);
    check(&mut e, "sp_digamma", s(sp::digamma(&pos)), &exp(&fx, "sp_digamma"), 1e-4);
    check(&mut e, "sp_expit", s(sp::expit(&x)), &exp(&fx, "sp_expit"), 1e-5);
    check(&mut e, "sp_logit", s(sp::logit(&prob)), &exp(&fx, "sp_logit"), 1e-4);
    check(&mut e, "sp_ndtr", s(sp::ndtr(&x)), &exp(&fx, "sp_ndtr"), 1e-5);
    check(&mut e, "sp_log_ndtr", s(sp::log_ndtr(&x)), &exp(&fx, "sp_log_ndtr"), 1e-4);
    check(&mut e, "sp_ndtri", s(sp::ndtri(&prob)), &exp(&fx, "sp_ndtri"), 1e-4);
    check(&mut e, "sp_erf", s(sp::erf(&x)), &exp(&fx, "sp_erf"), 1e-5);
    check(&mut e, "sp_erfc", s(sp::erfc(&x)), &exp(&fx, "sp_erfc"), 1e-5);
    check(&mut e, "sp_erfinv", s(sp::erfinv(&unit)), &exp(&fx, "sp_erfinv"), 1e-4);
    check(&mut e, "sp_betainc", s(sp::betainc(&pos, &sm, &prob)), &exp(&fx, "sp_betainc"), 1e-4);
    check(&mut e, "sp_gammainc", s(sp::gammainc(&pos, &sm)), &exp(&fx, "sp_gammainc"), 1e-4);
    check(&mut e, "sp_gammaincc", s(sp::gammaincc(&pos, &sm)), &exp(&fx, "sp_gammaincc"), 1e-4);
    check(&mut e, "sp_gamma", s(sp::gamma(&pos)), &exp(&fx, "sp_gamma"), 1e-4);
    check(&mut e, "sp_betaln", s(sp::betaln(&pos, &sm)), &exp(&fx, "sp_betaln"), 1e-4);
    check(&mut e, "sp_beta", s(sp::beta(&pos, &sm)), &exp(&fx, "sp_beta"), 1e-4);
    check(&mut e, "sp_bessel_i0e", s(sp::bessel_i0e(&x)), &exp(&fx, "sp_bessel_i0e"), 1e-4);
    check(&mut e, "sp_bessel_i1e", s(sp::bessel_i1e(&x)), &exp(&fx, "sp_bessel_i1e"), 1e-4);
    check(&mut e, "sp_xlogy", s(sp::xlogy(&xz, &pos)), &exp(&fx, "sp_xlogy"), 1e-5);
    check(&mut e, "sp_xlog1py", s(sp::xlog1py(&xz, &pos)), &exp(&fx, "sp_xlog1py"), 1e-5);
    check(&mut e, "sp_entr", s(sp::entr(&pos)), &exp(&fx, "sp_entr"), 1e-4);
    finish(e);
}

#[test]
fn python_reference_117_scipy_linalg_and_stats_12_functions() {
    let fx = fixture();
    let mat = val(&fx, "mat");
    let spd = val(&fx, "spd");
    let tri_l = val(&fx, "tri_l");
    let tri_u = val(&fx, "tri_u");
    let rhs_v = val(&fx, "rhs_v");
    let expm_m = val(&fx, "expm_m");
    let xnan = val(&fx, "x_nan");
    let rank_in = val(&fx, "rank_in");
    let mode_in = val(&fx, "mode_in");
    let perm = val(&fx, "perm");
    let mut e = Vec::new();
    let s = |r: Result<CoreIrValue, _>| r.map_err(|err| format!("{err}"));

    check(&mut e, "sla_cholesky_l", s(sla::cholesky(&spd, true)), &exp(&fx, "sla_cholesky_l"), 1e-4);
    check(&mut e, "sla_cholesky_u", s(sla::cholesky(&spd, false)), &exp(&fx, "sla_cholesky_u"), 1e-4);
    check(&mut e, "sla_solve_tri_l", s(sla::solve_triangular(&tri_l, &rhs_v, true, false, false)), &exp(&fx, "sla_solve_tri_l"), 1e-4);
    check(&mut e, "sla_solve_tri_u", s(sla::solve_triangular(&tri_u, &rhs_v, false, false, false)), &exp(&fx, "sla_solve_tri_u"), 1e-4);
    check(&mut e, "sla_solve", s(sla::solve(&mat, &rhs_v, false)), &exp(&fx, "sla_solve"), 1e-4);
    check(&mut e, "sla_inv", s(sla::inv(&mat)), &exp(&fx, "sla_inv"), 1e-4);
    check(&mut e, "sla_det", s(sla::det(&mat)), &exp(&fx, "sla_det"), 1e-3);
    check(&mut e, "sla_expm", s(sla::expm(&expm_m)), &exp(&fx, "sla_expm"), 1e-4);

    check(&mut e, "st_rankdata", s(stats::core::rankdata(&rank_in, "average", Some(-1))), &exp(&fx, "st_rankdata"), 1e-5);
    check(&mut e, "st_sem", s(stats::core::sem(&xnan, Some(-1), 1.0, "omit", false)), &exp(&fx, "st_sem"), 1e-4);
    check(
        &mut e,
        "st_mode",
        stats::core::mode(&mode_in, Some(-1), "propagate", false)
            .map(|r| r.mode)
            .map_err(|err| format!("{err}")),
        &exp(&fx, "st_mode"),
        0.0,
    );
    check(&mut e, "st_inv_perm", s(stats::core::invert_permutation(&perm)), &exp(&fx, "st_inv_perm"), 0.0);
    finish(e);
}

#[test]
fn python_reference_117_reductions_19_functions() {
    let fx = fixture();
    let x = val(&fx, "x2d");
    let sm = val(&fx, "x_small");
    let xnan = val(&fx, "x_nan");
    let mode_in = val(&fx, "mode_in");
    let mut e = Vec::new();
    let s = |r: Result<CoreIrValue, _>| r.map_err(|err| format!("{err}"));

    check(&mut e, "red_sum_1", s(red::sum(&x, Some(&[1]), false)), &exp(&fx, "red_sum_1"), 1e-4);
    check(&mut e, "red_prod_0", s(red::prod(&sm, Some(&[0]), false)), &exp(&fx, "red_prod_0"), 1e-4);
    check(&mut e, "red_max_1", s(red::max(&x, Some(&[1]), false)), &exp(&fx, "red_max_1"), 1e-5);
    check(&mut e, "red_min_0", s(red::min(&x, Some(&[0]), false)), &exp(&fx, "red_min_0"), 1e-5);
    check(&mut e, "red_mean_1", s(red::mean(&x, Some(&[1]), false)), &exp(&fx, "red_mean_1"), 1e-5);
    check(&mut e, "red_cumsum_1", s(red::cumsum(&x, Some(1), None)), &exp(&fx, "red_cumsum_1"), 1e-4);
    check(&mut e, "red_cumprod_0", s(red::cumprod(&sm, Some(0), None)), &exp(&fx, "red_cumprod_0"), 1e-4);
    check(&mut e, "red_var_1", s(red::var(&x, Some(&[1]), 1.0, false)), &exp(&fx, "red_var_1"), 1e-4);
    check(&mut e, "red_std_1", s(red::std(&x, Some(&[1]), 1.0, false)), &exp(&fx, "red_std_1"), 1e-4);
    check(&mut e, "red_ptp_1", s(red::ptp(&x, Some(&[1]), false)), &exp(&fx, "red_ptp_1"), 1e-5);
    check(&mut e, "red_nansum_1", s(red::nansum(&xnan, Some(&[1]), false)), &exp(&fx, "red_nansum_1"), 1e-4);
    check(&mut e, "red_nanmax_1", s(red::nanmax(&xnan, Some(&[1]), false)), &exp(&fx, "red_nanmax_1"), 1e-5);
    check(&mut e, "red_nanmin_1", s(red::nanmin(&xnan, Some(&[1]), false)), &exp(&fx, "red_nanmin_1"), 1e-5);
    check(&mut e, "red_nanmean_1", s(red::nanmean(&xnan, Some(&[1]), false)), &exp(&fx, "red_nanmean_1"), 1e-4);
    check(&mut e, "red_nanvar_1", s(red::nanvar(&xnan, Some(&[1]), 1.0, false)), &exp(&fx, "red_nanvar_1"), 1e-4);
    check(&mut e, "red_nanstd_1", s(red::nanstd(&xnan, Some(&[1]), 1.0, false)), &exp(&fx, "red_nanstd_1"), 1e-4);
    check(&mut e, "red_median", s(red::median(&x)), &exp(&fx, "red_median"), 1e-5);
    check(&mut e, "red_nanmedian", s(red::nanmedian(&xnan)), &exp(&fx, "red_nanmedian"), 1e-5);
    check(&mut e, "red_count_nz", s(red::count_nonzero(&mode_in, Some(&[1]), false)), &exp(&fx, "red_count_nz"), 0.0);
    finish(e);
}

#[test]
fn python_reference_117_sorting_and_setops_11_functions() {
    let fx = fixture();
    let sort_in = val(&fx, "sort_in");
    let sorted_1d = val(&fx, "sorted_1d");
    let query_1d = val(&fx, "query_1d");
    let set_a = val(&fx, "set_a");
    let set_b = val(&fx, "set_b");
    let mut e = Vec::new();
    let s = |r: Result<CoreIrValue, _>| r.map_err(|err| format!("{err}"));

    check(&mut e, "sort_1", s(sorting::sort(&sort_in, Some(1), true, false)), &exp(&fx, "sort_1"), 0.0);
    check(&mut e, "sort_desc", s(sorting::sort(&sort_in, Some(1), true, true)), &exp(&fx, "sort_desc"), 0.0);
    check(&mut e, "argsort_1", s(sorting::argsort(&sort_in, Some(1), true, false)), &exp(&fx, "argsort_1"), 0.0);
    check(&mut e, "searchsorted_l", s(sorting::searchsorted(&sorted_1d, &query_1d, "left", None)), &exp(&fx, "searchsorted_l"), 0.0);
    check(&mut e, "searchsorted_r", s(sorting::searchsorted(&sorted_1d, &query_1d, "right", None)), &exp(&fx, "searchsorted_r"), 0.0);
    check(
        &mut e,
        "unique_vals",
        setops::unique(&set_a, false, false, false, None, false, None, None)
            .map(|r| r.values)
            .map_err(|err| format!("{err}")),
        &exp(&fx, "unique_vals"),
        0.0,
    );
    check(&mut e, "union1d", s(setops::union1d(&set_a, &set_b)), &exp(&fx, "union1d"), 0.0);
    check(&mut e, "intersect1d", s(setops::intersect1d(&set_a, &set_b)), &exp(&fx, "intersect1d"), 0.0);
    check(&mut e, "setdiff1d", s(setops::setdiff1d(&set_a, &set_b)), &exp(&fx, "setdiff1d"), 0.0);
    check(&mut e, "setxor1d", s(setops::setxor1d(&set_a, &set_b)), &exp(&fx, "setxor1d"), 0.0);
    check(&mut e, "isin", s(setops::isin(&set_a, &set_b, false)), &exp(&fx, "isin"), 0.0);
    finish(e);
}
