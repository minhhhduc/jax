//! Second batch of Python JAX 0.12.1 parity tests (`>= 10` random-shape/rank/length cases per op).
//! Fixture: `tests/fixtures/python_parity_suite_v12_part2.json` (124 ops, 1,242 cases, `threefry2x32` included).

use std::collections::BTreeSet;
use std::sync::{Arc, OnceLock};

use jax::_src::core::{CoreIrError, CoreIrValue};
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::lax::eval::value_as_ndarray_host;
use jax::_src::numpy::{einsum, tensor_contractions as tc, ufuncs, window_functions as win};
use jax::_src::random::threefry2x32::threefry_2x32;
use jax::numpy::lax_numpy as jnp;
use jax::scipy::stats;
use serde_json::Value;

const GROUP_UFUNCS: &[&str] = &[
    "uf_logaddexp", "uf_logaddexp2", "uf_hypot", "uf_square", "uf_deg2rad", "uf_rad2deg",
    "uf_log10", "uf_fmax", "uf_fmin", "uf_floor_divide", "uf_remainder", "uf_fmod", "uf_rint",
    "uf_nan_to_num", "uf_isfinite", "uf_isnan", "uf_isinf", "uf_isposinf", "uf_isneginf",
    "uf_logical_not", "uf_logical_xor", "uf_sinc", "uf_heaviside", "uf_copysign", "uf_trunc",
    "uf_ldexp", "uf_bitwise_not",
];

const GROUP_TC_WIN_EIN: &[&str] = &[
    "tc_vdot", "tc_inner", "tc_kron", "tc_tensordot_mat", "tc_tensordot_3d",
    "win_blackman", "win_bartlett", "win_hamming", "win_hanning", "win_kaiser",
    "ein_matmul", "ein_transpose", "ein_diag", "ein_bmm", "ein_outer",
];

const GROUP_STATS_CONT: &[&str] = &[
    "st_norm_logpdf", "st_norm_pdf", "st_norm_cdf", "st_norm_logcdf", "st_norm_sf", "st_norm_logsf",
    "st_norm_ppf", "st_norm_isf",
    "st_expon_logpdf", "st_expon_pdf", "st_expon_cdf", "st_expon_logcdf", "st_expon_sf",
    "st_expon_logsf", "st_expon_ppf",
    "st_gamma_logpdf", "st_gamma_pdf", "st_gamma_cdf", "st_gamma_logcdf", "st_gamma_sf",
    "st_gamma_logsf",
    "st_beta_logpdf", "st_beta_pdf", "st_beta_cdf", "st_beta_logcdf", "st_beta_sf", "st_beta_logsf",
    "st_chi2_logpdf", "st_chi2_pdf", "st_chi2_cdf", "st_chi2_logcdf", "st_chi2_sf", "st_chi2_logsf",
    "st_t_logpdf", "st_t_pdf",
    "st_cauchy_logpdf", "st_cauchy_pdf", "st_cauchy_cdf", "st_cauchy_logcdf", "st_cauchy_sf",
    "st_cauchy_logsf", "st_cauchy_ppf", "st_cauchy_isf",
    "st_laplace_logpdf", "st_laplace_pdf", "st_laplace_cdf",
    "st_logistic_logpdf", "st_logistic_pdf", "st_logistic_cdf", "st_logistic_sf",
    "st_logistic_ppf", "st_logistic_isf",
    "st_uniform_logpdf", "st_uniform_pdf", "st_uniform_cdf", "st_uniform_ppf",
    "st_gumbel_r_logpdf", "st_gumbel_r_pdf", "st_gumbel_r_cdf", "st_gumbel_r_logcdf",
    "st_gumbel_r_sf", "st_gumbel_r_logsf", "st_gumbel_r_ppf",
    "st_gumbel_l_logpdf", "st_gumbel_l_pdf", "st_gumbel_l_cdf", "st_gumbel_l_logcdf",
    "st_gumbel_l_sf", "st_gumbel_l_logsf", "st_gumbel_l_ppf",
];

const GROUP_STATS_DISC_PRNG: &[&str] = &[
    "st_bernoulli_logpmf", "st_bernoulli_pmf", "st_bernoulli_cdf", "st_bernoulli_ppf",
    "st_binom_logpmf", "st_binom_pmf",
    "st_poisson_logpmf", "st_poisson_pmf", "st_poisson_cdf",
    "st_geom_logpmf", "st_geom_pmf",
    "prng_threefry2x32",
];

fn fixture() -> &'static Value {
    static FX: OnceLock<Value> = OnceLock::new();
    FX.get_or_init(|| {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/python_parity_suite_v12_part2.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        serde_json::from_str(&text).expect("valid python_parity_suite_v12_part2.json")
    })
}

fn dec_f64(v: &Value) -> f64 {
    match v {
        Value::Null => f64::NAN,
        Value::String(s) if s == "inf" => f64::INFINITY,
        Value::String(s) if s == "-inf" => f64::NEG_INFINITY,
        Value::String(s) => s.parse().unwrap(),
        other => other.as_f64().unwrap(),
    }
}

fn decode_host(v: &Value) -> NdArrayValue {
    let shape: Vec<usize> = v["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d.as_u64().unwrap() as usize)
        .collect();
    let data = v["data"].as_array().unwrap();
    let storage = match v["dtype"].as_str().unwrap() {
        "bool" => NdArrayStorage::Bool(data.iter().map(|x| x.as_bool().unwrap()).collect()),
        "i32" => NdArrayStorage::I32(data.iter().map(|x| x.as_i64().unwrap() as i32).collect()),
        "u32" => NdArrayStorage::U32(data.iter().map(|x| x.as_u64().unwrap() as u32).collect()),
        "f32" => NdArrayStorage::F32(data.iter().map(|x| dec_f64(x) as f32).collect()),
        "f64" => NdArrayStorage::F64(data.iter().map(dec_f64).collect()),
        other => panic!("unexpected dtype: {other}"),
    };
    NdArrayValue::from_storage(shape, storage).unwrap()
}

fn val(v: &Value) -> CoreIrValue {
    Arc::new(decode_host(v)) as CoreIrValue
}

fn as_f64_vec(h: &NdArrayValue) -> Vec<f64> {
    match h.storage() {
        NdArrayStorage::F64(v) => v.clone(),
        NdArrayStorage::F32(v) => v.iter().map(|&x| x as f64).collect(),
        other => panic!("expected float array, got {other:?}"),
    }
}

fn as_u32_vec(h: &NdArrayValue) -> Vec<u32> {
    match h.storage() {
        NdArrayStorage::U32(v) => v.clone(),
        other => panic!("expected u32 array, got {other:?}"),
    }
}

fn eval_op(op: &str, inputs: &[Value], params: Option<&Value>) -> Result<NdArrayValue, CoreIrError> {
    let v = |i: usize| val(&inputs[i]);
    let res: CoreIrValue = match op {
        // Ufuncs
        "uf_logaddexp" => ufuncs::logaddexp(&v(0), &v(1))?,
        "uf_logaddexp2" => ufuncs::logaddexp2(&v(0), &v(1))?,
        "uf_hypot" => ufuncs::hypot(&v(0), &v(1))?,
        "uf_square" => ufuncs::square(&v(0))?,
        "uf_deg2rad" => ufuncs::deg2rad(&v(0))?,
        "uf_rad2deg" => ufuncs::rad2deg(&v(0))?,
        "uf_log10" => ufuncs::log10(&v(0))?,
        "uf_fmax" => ufuncs::fmax(&v(0), &v(1))?,
        "uf_fmin" => ufuncs::fmin(&v(0), &v(1))?,
        "uf_floor_divide" => ufuncs::floor_divide(&v(0), &v(1))?,
        "uf_remainder" => ufuncs::remainder(&v(0), &v(1))?,
        "uf_fmod" => ufuncs::fmod(&v(0), &v(1))?,
        "uf_rint" => ufuncs::rint(&v(0))?,
        "uf_nan_to_num" => {
            let p = params.unwrap();
            ufuncs::nan_to_num(
                &v(0),
                p["nan"].as_f64().unwrap() as f32,
                p["posinf"].as_f64().unwrap() as f32,
                p["neginf"].as_f64().unwrap() as f32,
            )?
        }
        "uf_isfinite" => ufuncs::isfinite(&v(0))?,
        "uf_isnan" => ufuncs::isnan(&v(0))?,
        "uf_isinf" => ufuncs::isinf(&v(0))?,
        "uf_isposinf" => ufuncs::isposinf(&v(0))?,
        "uf_isneginf" => ufuncs::isneginf(&v(0))?,
        "uf_logical_not" => ufuncs::logical_not(&v(0))?,
        "uf_logical_xor" => ufuncs::logical_xor(&v(0), &v(1))?,
        "uf_sinc" => jnp::sinc(&v(0))?,
        "uf_heaviside" => jnp::heaviside(&v(0), &v(1))?,
        "uf_copysign" => jnp::copysign(&v(0), &v(1))?,
        "uf_trunc" => jnp::trunc(&v(0))?,
        "uf_ldexp" => ufuncs::ldexp(&v(0), &v(1))?,
        "uf_bitwise_not" => ufuncs::bitwise_not(&v(0))?,

        // Contractions & windows
        "tc_vdot" => tc::vdot(&v(0), &v(1))?,
        "tc_inner" => tc::inner(&v(0), &v(1))?,
        "tc_kron" => tc::kron(&v(0), &v(1))?,
        "tc_tensordot_mat" => tc::tensordot(&v(0), &v(1), &[1], &[0])?,
        "tc_tensordot_3d" => tc::tensordot(&v(0), &v(1), &[1, 2], &[0, 1])?,
        "win_blackman" => win::blackman(params.unwrap()["m"].as_i64().unwrap() as isize)?,
        "win_bartlett" => win::bartlett(params.unwrap()["m"].as_i64().unwrap() as isize)?,
        "win_hamming" => win::hamming(params.unwrap()["m"].as_i64().unwrap() as isize)?,
        "win_hanning" => win::hanning(params.unwrap()["m"].as_i64().unwrap() as isize)?,
        "win_kaiser" => {
            let p = params.unwrap();
            win::kaiser(p["m"].as_i64().unwrap() as isize, p["beta"].as_f64().unwrap())?
        }

        // Einsum
        "ein_matmul" | "ein_transpose" | "ein_diag" | "ein_bmm" | "ein_outer" => {
            let sub = match op {
                "ein_matmul" => "ij,jk->ik",
                "ein_transpose" => "ij->ji",
                "ein_diag" => "ii->i",
                "ein_bmm" => "bij,bjk->bik",
                "ein_outer" => "i,j->ij",
                _ => unreachable!(),
            };
            let decoded: Vec<NdArrayValue> = inputs.iter().map(decode_host).collect();
            let bufs: Vec<Vec<f64>> = decoded.iter().map(as_f64_vec).collect();
            let ops: Vec<(&[usize], &[f64])> = decoded
                .iter()
                .zip(bufs.iter())
                .map(|(h, b)| (h.shape(), b.as_slice()))
                .collect();
            let (out_shape, out_data) = einsum::einsum(sub, &ops)?;
            return Ok(NdArrayValue::from_storage(out_shape, NdArrayStorage::F64(out_data)).unwrap());
        }

        // scipy.stats continuous
        "st_norm_logpdf" => stats::norm::logpdf(&v(0), &v(1), &v(2))?,
        "st_norm_pdf" => stats::norm::pdf(&v(0), &v(1), &v(2))?,
        "st_norm_cdf" => stats::norm::cdf(&v(0), &v(1), &v(2))?,
        "st_norm_logcdf" => stats::norm::logcdf(&v(0), &v(1), &v(2))?,
        "st_norm_sf" => stats::norm::sf(&v(0), &v(1), &v(2))?,
        "st_norm_logsf" => stats::norm::logsf(&v(0), &v(1), &v(2))?,
        "st_norm_ppf" => stats::norm::ppf(&v(0), &v(1), &v(2))?,
        "st_norm_isf" => stats::norm::isf(&v(0), &v(1), &v(2))?,

        "st_expon_logpdf" => stats::expon::logpdf(&v(0), &v(1), &v(2))?,
        "st_expon_pdf" => stats::expon::pdf(&v(0), &v(1), &v(2))?,
        "st_expon_cdf" => stats::expon::cdf(&v(0), &v(1), &v(2))?,
        "st_expon_logcdf" => stats::expon::logcdf(&v(0), &v(1), &v(2))?,
        "st_expon_sf" => stats::expon::sf(&v(0), &v(1), &v(2))?,
        "st_expon_logsf" => stats::expon::logsf(&v(0), &v(1), &v(2))?,
        "st_expon_ppf" => stats::expon::ppf(&v(0), &v(1), &v(2))?,

        "st_gamma_logpdf" => stats::gamma::logpdf(&v(0), &v(1), &v(2), &v(3))?,
        "st_gamma_pdf" => stats::gamma::pdf(&v(0), &v(1), &v(2), &v(3))?,
        "st_gamma_cdf" => stats::gamma::cdf(&v(0), &v(1), &v(2), &v(3))?,
        "st_gamma_logcdf" => stats::gamma::logcdf(&v(0), &v(1), &v(2), &v(3))?,
        "st_gamma_sf" => stats::gamma::sf(&v(0), &v(1), &v(2), &v(3))?,
        "st_gamma_logsf" => stats::gamma::logsf(&v(0), &v(1), &v(2), &v(3))?,

        "st_beta_logpdf" => stats::beta::logpdf(&v(0), &v(1), &v(2), &v(3), &v(4))?,
        "st_beta_pdf" => stats::beta::pdf(&v(0), &v(1), &v(2), &v(3), &v(4))?,
        "st_beta_cdf" => stats::beta::cdf(&v(0), &v(1), &v(2), &v(3), &v(4))?,
        "st_beta_logcdf" => stats::beta::logcdf(&v(0), &v(1), &v(2), &v(3), &v(4))?,
        "st_beta_sf" => stats::beta::sf(&v(0), &v(1), &v(2), &v(3), &v(4))?,
        "st_beta_logsf" => stats::beta::logsf(&v(0), &v(1), &v(2), &v(3), &v(4))?,

        "st_chi2_logpdf" => stats::chi2::logpdf(&v(0), &v(1), &v(2), &v(3))?,
        "st_chi2_pdf" => stats::chi2::pdf(&v(0), &v(1), &v(2), &v(3))?,
        "st_chi2_cdf" => stats::chi2::cdf(&v(0), &v(1), &v(2), &v(3))?,
        "st_chi2_logcdf" => stats::chi2::logcdf(&v(0), &v(1), &v(2), &v(3))?,
        "st_chi2_sf" => stats::chi2::sf(&v(0), &v(1), &v(2), &v(3))?,
        "st_chi2_logsf" => stats::chi2::logsf(&v(0), &v(1), &v(2), &v(3))?,

        "st_t_logpdf" => stats::t::logpdf(&v(0), &v(1), &v(2), &v(3))?,
        "st_t_pdf" => stats::t::pdf(&v(0), &v(1), &v(2), &v(3))?,

        "st_cauchy_logpdf" => stats::cauchy::logpdf(&v(0), &v(1), &v(2))?,
        "st_cauchy_pdf" => stats::cauchy::pdf(&v(0), &v(1), &v(2))?,
        "st_cauchy_cdf" => stats::cauchy::cdf(&v(0), &v(1), &v(2))?,
        "st_cauchy_logcdf" => stats::cauchy::logcdf(&v(0), &v(1), &v(2))?,
        "st_cauchy_sf" => stats::cauchy::sf(&v(0), &v(1), &v(2))?,
        "st_cauchy_logsf" => stats::cauchy::logsf(&v(0), &v(1), &v(2))?,
        "st_cauchy_ppf" => stats::cauchy::ppf(&v(0), &v(1), &v(2))?,
        "st_cauchy_isf" => stats::cauchy::isf(&v(0), &v(1), &v(2))?,

        "st_laplace_logpdf" => stats::laplace::logpdf(&v(0), &v(1), &v(2))?,
        "st_laplace_pdf" => stats::laplace::pdf(&v(0), &v(1), &v(2))?,
        "st_laplace_cdf" => stats::laplace::cdf(&v(0), &v(1), &v(2))?,

        "st_logistic_logpdf" => stats::logistic::logpdf(&v(0), &v(1), &v(2))?,
        "st_logistic_pdf" => stats::logistic::pdf(&v(0), &v(1), &v(2))?,
        "st_logistic_cdf" => stats::logistic::cdf(&v(0), &v(1), &v(2))?,
        "st_logistic_sf" => stats::logistic::sf(&v(0), &v(1), &v(2))?,
        "st_logistic_ppf" => stats::logistic::ppf(&v(0), &v(1), &v(2))?,
        "st_logistic_isf" => stats::logistic::isf(&v(0), &v(1), &v(2))?,

        "st_uniform_logpdf" => stats::uniform::logpdf(&v(0), &v(1), &v(2))?,
        "st_uniform_pdf" => stats::uniform::pdf(&v(0), &v(1), &v(2))?,
        "st_uniform_cdf" => stats::uniform::cdf(&v(0), &v(1), &v(2))?,
        "st_uniform_ppf" => stats::uniform::ppf(&v(0), &v(1), &v(2))?,

        "st_gumbel_r_logpdf" => stats::gumbel_r::logpdf(&v(0), &v(1), &v(2))?,
        "st_gumbel_r_pdf" => stats::gumbel_r::pdf(&v(0), &v(1), &v(2))?,
        "st_gumbel_r_cdf" => stats::gumbel_r::cdf(&v(0), &v(1), &v(2))?,
        "st_gumbel_r_logcdf" => stats::gumbel_r::logcdf(&v(0), &v(1), &v(2))?,
        "st_gumbel_r_sf" => stats::gumbel_r::sf(&v(0), &v(1), &v(2))?,
        "st_gumbel_r_logsf" => stats::gumbel_r::logsf(&v(0), &v(1), &v(2))?,
        "st_gumbel_r_ppf" => stats::gumbel_r::ppf(&v(0), &v(1), &v(2))?,

        "st_gumbel_l_logpdf" => stats::gumbel_l::logpdf(&v(0), &v(1), &v(2))?,
        "st_gumbel_l_pdf" => stats::gumbel_l::pdf(&v(0), &v(1), &v(2))?,
        "st_gumbel_l_cdf" => stats::gumbel_l::cdf(&v(0), &v(1), &v(2))?,
        "st_gumbel_l_logcdf" => stats::gumbel_l::logcdf(&v(0), &v(1), &v(2))?,
        "st_gumbel_l_sf" => stats::gumbel_l::sf(&v(0), &v(1), &v(2))?,
        "st_gumbel_l_logsf" => stats::gumbel_l::logsf(&v(0), &v(1), &v(2))?,
        "st_gumbel_l_ppf" => stats::gumbel_l::ppf(&v(0), &v(1), &v(2))?,

        // scipy.stats discrete
        "st_bernoulli_logpmf" => stats::bernoulli::logpmf(&v(0), &v(1), &v(2))?,
        "st_bernoulli_pmf" => stats::bernoulli::pmf(&v(0), &v(1), &v(2))?,
        "st_bernoulli_cdf" => stats::bernoulli::cdf(&v(0), &v(1))?,
        "st_bernoulli_ppf" => stats::bernoulli::ppf(&v(0), &v(1))?,

        "st_binom_logpmf" => stats::binom::logpmf(&v(0), &v(1), &v(2), &v(3))?,
        "st_binom_pmf" => stats::binom::pmf(&v(0), &v(1), &v(2), &v(3))?,

        "st_poisson_logpmf" => stats::poisson::logpmf(&v(0), &v(1), &v(2))?,
        "st_poisson_pmf" => stats::poisson::pmf(&v(0), &v(1), &v(2))?,
        "st_poisson_cdf" => stats::poisson::cdf(&v(0), &v(1), &v(2))?,

        "st_geom_logpmf" => stats::geom::logpmf(&v(0), &v(1), &v(2))?,
        "st_geom_pmf" => stats::geom::pmf(&v(0), &v(1), &v(2))?,

        // PRNG
        "prng_threefry2x32" => {
            let k = as_u32_vec(&decode_host(&inputs[0]));
            let c = as_u32_vec(&decode_host(&inputs[1]));
            let out = threefry_2x32([k[0], k[1]], [c[0], c[1]]);
            return Ok(NdArrayValue::from_storage(vec![2], NdArrayStorage::U32(out.to_vec())).unwrap());
        }

        other => panic!("unhandled op in part2 test: {other}"),
    };
    value_as_ndarray_host(&res)
}

fn check_group(group: &[&str], tol_f64: f64) {
    let fx = fixture();
    let cases = fx["cases"].as_array().unwrap();
    let wanted: BTreeSet<&str> = group.iter().copied().collect();
    let mut failures = Vec::new();
    let mut passed = 0usize;

    for (idx, c) in cases.iter().enumerate() {
        let op = c["op"].as_str().unwrap();
        if !wanted.contains(op) {
            continue;
        }
        let inputs = c["inputs"].as_array().unwrap();
        let expected = decode_host(&c["expected"]);
        let actual = match eval_op(op, inputs, c.get("params")) {
            Ok(h) => h,
            Err(e) => {
                failures.push(format!("#{idx} {op}: eval error: {e}"));
                continue;
            }
        };
        if actual.shape() != expected.shape() {
            failures.push(format!(
                "#{idx} {op}: shape mismatch {:?} vs {:?}",
                actual.shape(),
                expected.shape()
            ));
            continue;
        }
        let mut ok = true;
        match (actual.storage(), expected.storage()) {
            (NdArrayStorage::Bool(a), NdArrayStorage::Bool(e)) => {
                if a != e {
                    failures.push(format!("#{idx} {op}: bool mismatch {a:?} vs {e:?}"));
                    ok = false;
                }
            }
            (NdArrayStorage::I32(a), NdArrayStorage::I32(e)) => {
                if a != e {
                    failures.push(format!("#{idx} {op}: i32 mismatch {a:?} vs {e:?}"));
                    ok = false;
                }
            }
            (NdArrayStorage::U32(a), NdArrayStorage::U32(e)) => {
                if a != e {
                    failures.push(format!("#{idx} {op}: u32 mismatch {a:?} vs {e:?}"));
                    ok = false;
                }
            }
            _ => {
                let a = as_f64_vec(&actual);
                let e = as_f64_vec(&expected);
                let mut worst = 0.0_f64;
                let mut bad = None;
                for (i, (&av, &ev)) in a.iter().zip(e.iter()).enumerate() {
                    if ev.is_nan() {
                        if !av.is_nan() {
                            bad = Some((i, av, ev, f64::INFINITY));
                            break;
                        }
                    } else if ev.is_infinite() {
                        if av != ev {
                            bad = Some((i, av, ev, f64::INFINITY));
                            break;
                        }
                    } else {
                        let err = (av - ev).abs();
                        let lim = tol_f64 + tol_f64 * ev.abs();
                        if err.is_nan() || err > lim {
                            bad = Some((i, av, ev, err));
                            break;
                        }
                        if err > worst {
                            worst = err;
                        }
                    }
                }
                if let Some((i, av, ev, err)) = bad {
                    failures.push(format!(
                        "#{idx} {op}[{i}]: actual={av} expected={ev} err={err:.3e} (tol={tol_f64:.1e})"
                    ));
                    ok = false;
                } else {
                    let _ = worst;
                }
            }
        }
        if ok {
            passed += 1;
        }
    }
    println!("[part2] passed={passed} failed={}", failures.len());
    assert!(
        failures.is_empty(),
        "{} parity failures:\n{}",
        failures.len(),
        failures.iter().take(40).cloned().collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn part2_ufuncs_match_python_jax_0_12_1() {
    check_group(GROUP_UFUNCS, 2e-5);
}

#[test]
fn part2_contractions_windows_einsum_match_python_jax_0_12_1() {
    check_group(GROUP_TC_WIN_EIN, 2e-5);
}

#[test]
fn part2_scipy_stats_continuous_match_python_jax_0_12_1() {
    check_group(GROUP_STATS_CONT, 2e-4);
}

#[test]
fn part2_scipy_stats_discrete_and_prng_match_python_jax_0_12_1() {
    check_group(GROUP_STATS_DISC_PRNG, 2e-4);
}
