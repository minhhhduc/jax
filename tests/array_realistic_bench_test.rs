//! Realistic-size parity & timing benchmark comparing public `jax::Array` APIs
//! against recorded Python JAX 0.12.1 timings (no tiny 2x2 matrices).

use std::time::Instant;

use jax::Array;
use jax::lax as jl;
use jax::nn as jnn;
use jax::numpy as jnp;
use jax::numpy::fft as jfft;
use jax::numpy::linalg as nla;
use jax::scipy as jsp;
use serde_json::Value;

fn splitmix64_f64(seed: u64, n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    let mut state = seed;
    for _ in 0..n {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        out.push(((z >> 11) as f64) * (1.0 / (1u64 << 53) as f64) * 2.0 - 1.0);
    }
    out
}

fn to_array(data: Vec<f64>, shape: &[isize], dtype: &str) -> Array {
    let flat = if dtype == "f32" {
        jnp::array(data.into_iter().map(|v| v as f32).collect::<Vec<f32>>())
    } else {
        jnp::array(data)
    };
    jnp::reshape(&flat, shape)
}

fn make_mat(seed: u64, n: usize, dtype: &str) -> Array {
    to_array(splitmix64_f64(seed, n * n), &[n as isize, n as isize], dtype)
}

fn make_spd(seed: u64, n: usize, dtype: &str) -> Array {
    let raw = splitmix64_f64(seed, n * n);
    let mut m = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = if i == j { n as f64 } else { 0.0 };
            for k in 0..n {
                s += raw[i * n + k] * raw[j * n + k];
            }
            m[i * n + j] = s;
        }
    }
    to_array(m, &[n as isize, n as isize], dtype)
}

fn as_f64_flat(a: &Array) -> Vec<f64> {
    if let Ok(v) = a.as_f64_vec() {
        v
    } else if let Ok(v) = a.as_f32_vec() {
        v.into_iter().map(f64::from).collect()
    } else {
        Vec::new()
    }
}

fn time_op(mut f: impl FnMut() -> Array, warmup: usize, iters: usize) -> (f64, Array) {
    let mut last = f();
    for _ in 1..warmup {
        last = f();
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        last = f();
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(f64::total_cmp);
    (times[times.len() / 2], last)
}

#[test]
fn array_realistic_bench_vs_python() {
    let raw = include_str!("fixtures/array_realistic_bench_v12.json");
    let doc: Value = serde_json::from_str(raw).expect("parse fixture");
    let cases = doc["cases"].as_array().expect("cases");
    let warmup = doc["meta"]["warmup"].as_u64().unwrap_or(3) as usize;
    let iters = doc["meta"]["iters"].as_u64().unwrap_or(15) as usize;

    println!(
        "{:<18} {:<4} {:<12} {:>9} {:>9} {:>8} {:>10}  {}",
        "op", "dt", "shape", "rust_ms", "py_ms", "py/rust", "l2_rel", "status"
    );

    let mut faster = 0usize;
    let mut total = 0usize;

    for c in cases {
        let op = c["op"].as_str().unwrap();
        let dt = c["dtype"].as_str().unwrap();
        let shape: Vec<usize> = c["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let py_ms = c["py_ms"].as_f64().unwrap();
        let py_l2 = c["stats"]["l2"].as_f64().unwrap_or(f64::NAN);

        let (rust_ms, out) = match shape.as_slice() {
            [n, _] => {
                let n = *n;
                let a = make_mat(100 + n as u64, n, dt);
                let b = make_mat(200 + n as u64, n, dt);
                let spd = make_spd(300 + n as u64, n, dt);
                let rhs = make_mat(400 + n as u64, n, dt);
                let small_a = to_array(
                    splitmix64_f64(500 + n as u64, n * n)
                        .into_iter()
                        .map(|v| v / n as f64)
                        .collect(),
                    &[n as isize, n as isize],
                    dt,
                );
                match op {
                    "matmul" => time_op(|| jnp::matmul(&a, &b), warmup, iters),
                    "lax_dot" => time_op(|| jl::dot(&a, &b, None), warmup, iters),
                    "inv" => time_op(|| nla::inv(&spd), warmup, iters),
                    "sl_inv" => time_op(|| jsp::linalg::inv(&spd), warmup, iters),
                    "sl_solve" => time_op(|| jsp::linalg::solve(&spd, &rhs, false), warmup, iters),
                    "sl_cholesky" => {
                        time_op(|| jsp::linalg::cholesky(&spd, true), warmup, iters)
                    }
                    "sl_expm" => time_op(|| jsp::linalg::expm(&small_a), warmup, iters),
                    "sl_det" => time_op(|| jsp::linalg::det(&spd), warmup, iters),
                    other => panic!("unexpected 2d op {other}"),
                }
            }
            [bs, m, k] => {
                let ba = to_array(
                    splitmix64_f64(601, bs * m * k),
                    &[*bs as isize, *m as isize, *k as isize],
                    dt,
                );
                let bb = to_array(
                    splitmix64_f64(602, bs * m * k),
                    &[*bs as isize, *m as isize, *k as isize],
                    dt,
                );
                time_op(|| jl::batch_matmul(&ba, &bb), warmup, iters)
            }
            [n] => {
                let n = *n;
                match op {
                    "rfft" => {
                        let v = to_array(splitmix64_f64(700 + n as u64, n), &[n as isize], dt);
                        time_op(|| jfft::rfft(&v, None, "backward"), warmup, iters)
                    }
                    "irfft" => {
                        let v = to_array(splitmix64_f64(700 + n as u64, n), &[n as isize], dt);
                        let spec = jfft::rfft(&v, None, "backward");
                        time_op(|| jfft::irfft(&spec, Some(n), "backward"), warmup, iters)
                    }
                    "scp_entr" => {
                        let pos = to_array(
                            splitmix64_f64(800 + n as u64, n)
                                .into_iter()
                                .map(|v| v.abs() + 0.1)
                                .collect(),
                            &[n as isize],
                            dt,
                        );
                        time_op(|| jsp::special::entr(&pos), warmup, iters)
                    }
                    "scp_xlogy" => {
                        let a = to_array(
                            splitmix64_f64(800 + n as u64, n)
                                .into_iter()
                                .map(|v| v.abs() + 0.1)
                                .collect(),
                            &[n as isize],
                            dt,
                        );
                        let b = to_array(
                            splitmix64_f64(900 + n as u64, n)
                                .into_iter()
                                .map(|v| v.abs() + 0.1)
                                .collect(),
                            &[n as isize],
                            dt,
                        );
                        time_op(|| jsp::special::xlogy(&a, &b), warmup, iters)
                    }
                    "scp_xlog1py" => {
                        let a = to_array(
                            splitmix64_f64(800 + n as u64, n)
                                .into_iter()
                                .map(|v| v.abs() + 0.1)
                                .collect(),
                            &[n as isize],
                            dt,
                        );
                        let b = to_array(
                            splitmix64_f64(900 + n as u64, n)
                                .into_iter()
                                .map(|v| v.abs() + 0.1)
                                .collect(),
                            &[n as isize],
                            dt,
                        );
                        time_op(|| jsp::special::xlog1py(&a, &b), warmup, iters)
                    }
                    "softmax" => {
                        let x = to_array(splitmix64_f64(1000 + n as u64, n), &[n as isize], dt);
                        time_op(|| jnn::softmax(&x), warmup, iters)
                    }
                    "log_softmax" => {
                        let x = to_array(splitmix64_f64(1000 + n as u64, n), &[n as isize], dt);
                        time_op(|| jnn::log_softmax(&x), warmup, iters)
                    }
                    other => panic!("unexpected 1d op {other}"),
                }
            }
            _ => panic!("unexpected shape {shape:?}"),
        };

        let vals = as_f64_flat(&out);
        let rust_l2 = vals.iter().map(|v| v * v).sum::<f64>().sqrt();
        let l2_rel = if py_l2.is_finite() && py_l2 > 0.0 && rust_l2.is_finite() {
            (rust_l2 - py_l2).abs() / py_l2
        } else {
            f64::NAN
        };
        let ratio = if rust_ms > 0.0 { py_ms / rust_ms } else { 0.0 };
        total += 1;
        if ratio >= 1.0 {
            faster += 1;
        }
        let status = if op == "rfft" {
            "COMPLEX_SKIP_L2"
        } else if !py_l2.is_finite() && !rust_l2.is_finite() {
            "BOTH_INF"
        } else if l2_rel.is_finite() && l2_rel < if dt == "f32" { 1e-3 } else { 1e-8 } {
            "OK"
        } else {
            "CHECK"
        };
        println!(
            "{:<18} {:<4} {:<12} {:>9.4} {:>9.4} {:>7.2}x {:>10.2e}  {}",
            op,
            dt,
            format!("{shape:?}"),
            rust_ms,
            py_ms,
            ratio,
            l2_rel,
            status
        );
    }
    println!("\nSummary: {faster}/{total} realistic cases faster than or equal to Python JAX 0.12.1");
}
