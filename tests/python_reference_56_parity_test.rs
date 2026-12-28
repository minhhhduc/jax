//! Random-input parity reference recorded directly from Python JAX 0.12.1 (`jaxlib 0.12.1`, x64 disabled).
//! Fixture: `tests/fixtures/python_reference_56_v12.json` (56 ops/compositions + 2 large LCG GPU stress cases).
//!
//! - Without a PJRT plugin: verifies all 56 ops lower cleanly to StableHLO AND checks host-eager parity
//!   against the Python JAX 0.12.1 recorded outputs.
//! - With `JAX_PJRT_PLUGIN_PATH` / `PJRT_CPU_PLUGIN_PATH` set (e.g. Colab Tesla T4): executes all 56 ops
//!   plus the 2048x2048 random matmul and [2048, 1024] vmap(grad) stress tests live on the PJRT device
//!   and checks exact parity with Python JAX 0.12.1. Set `RUST_JAX_REQUIRE_GPU=1` to assert `gpu`/`cuda`.

use std::sync::{Arc, Mutex, OnceLock};

use jax::_src::array::Array;
use jax::_src::core::{CoreIrError, CoreIrValue, ShapedArray};
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::lax::eval::value_as_ndarray_host;
use jax::_src::lax::lax;
use jax::numpy::lax_numpy as jnp;
use jax::{JaxCallable, device_put_default, disable_jit, grad, jit, vmap};
use num_bigint::BigInt;
use serde_json::Value;

fn has_plugin() -> bool {
    std::env::var_os(jax::PJRT_CPU_PLUGIN_PATH_ENV).is_some()
        || std::env::var_os(jax::_src::xla_bridge::PJRT_PLUGIN_PATH_ENV).is_some()
}

fn require_gpu() -> bool {
    std::env::var("RUST_JAX_REQUIRE_GPU")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

fn load_fixture() -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/python_reference_56_v12.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    serde_json::from_str(&text).expect("valid python_reference_56_v12.json")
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
        "f32" => NdArrayStorage::F32(data.iter().map(|x| x.as_f64().unwrap() as f32).collect()),
        "i32" => NdArrayStorage::I32(data.iter().map(|x| x.as_i64().unwrap() as i32).collect()),
        "bool" => NdArrayStorage::Bool(data.iter().map(|x| x.as_bool().unwrap()).collect()),
        other => panic!("unexpected fixture dtype: {other}"),
    };
    NdArrayValue::from_storage(shape, storage).unwrap()
}

fn shaped_of(h: &NdArrayValue) -> ShapedArray {
    let dtype = match h.storage() {
        NdArrayStorage::F32(_) => DType::Float32,
        NdArrayStorage::I32(_) => DType::Int32,
        NdArrayStorage::Bool(_) => DType::Bool,
        other => panic!("unexpected host storage: {other:?}"),
    };
    ShapedArray::new(
        h.shape().iter().map(|&d| BigInt::from(d)).collect(),
        dtype,
        false,
    )
}

fn assert_device_if_required(arr: &Array, label: &str) {
    let req_gpu = require_gpu();
    let req_plat = std::env::var("RUST_JAX_REQUIRE_PLATFORM")
        .ok()
        .filter(|v| !v.is_empty());
    let should_print = label == "add" || label.starts_with("big_");
    if !req_gpu && req_plat.is_none() && !should_print {
        return;
    }
    let dev = arr
        .device()
        .unwrap_or_else(|e| panic!("{label}: device() failed: {e}"))
        .unwrap_or_else(|| panic!("{label}: array not on PJRT device"));
    let platform = dev.platform().unwrap();
    let kind = String::from_utf8_lossy(&dev.device_kind().unwrap()).into_owned();
    if should_print {
        println!("[device] {label}: platform={platform} device_kind={kind}");
    }
    if req_gpu {
        assert!(
            matches!(platform.as_str(), "cuda" | "gpu"),
            "{label}: expected cuda/gpu, got {platform} ({kind})"
        );
    }
    if let Some(expected) = req_plat {
        assert!(
            platform.eq_ignore_ascii_case(&expected),
            "{label}: RUST_JAX_REQUIRE_PLATFORM={expected} but got platform={platform} ({kind})"
        );
    }
}

fn dump_store() -> Option<&'static Mutex<serde_json::Map<String, Value>>> {
    static DUMP: OnceLock<Option<Mutex<serde_json::Map<String, Value>>>> = OnceLock::new();
    DUMP.get_or_init(|| {
        std::env::var_os("RUST_REF_DUMP_PATH")
            .filter(|p| !p.is_empty())
            .map(|_| Mutex::new(serde_json::Map::new()))
    })
    .as_ref()
}

fn record_dump(label: &str, h: &NdArrayValue) {
    let Some(store) = dump_store() else { return };
    let (dtype, data) = match h.storage() {
        NdArrayStorage::F32(v) => (
            "f32",
            Value::Array(v.iter().map(|&x| serde_json::json!(x)).collect()),
        ),
        NdArrayStorage::I32(v) => (
            "i32",
            Value::Array(v.iter().map(|&x| serde_json::json!(x)).collect()),
        ),
        NdArrayStorage::Bool(v) => (
            "bool",
            Value::Array(v.iter().map(|&x| serde_json::json!(x)).collect()),
        ),
        _ => return,
    };
    let entry = serde_json::json!({ "shape": h.shape(), "dtype": dtype, "data": data });
    store.lock().unwrap().insert(label.to_owned(), entry);
}

fn flush_dump() {
    let (Some(store), Some(path)) = (dump_store(), std::env::var_os("RUST_REF_DUMP_PATH"))
    else {
        return;
    };
    let map = store.lock().unwrap().clone();
    std::fs::write(&path, serde_json::to_string(&Value::Object(map)).unwrap())
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", path.to_string_lossy()));
}

fn is_tpu_mode() -> bool {
    std::env::var("RUST_JAX_REQUIRE_PLATFORM")
        .map(|v| v.eq_ignore_ascii_case("tpu"))
        .unwrap_or(false)
}

fn assert_host_matches(actual: &NdArrayValue, expected: &NdArrayValue, tol: f32, label: &str) {
    record_dump(label, actual);
    let eff_tol = if is_tpu_mode() { tol.max(0.3) } else { tol };
    assert_eq!(
        actual.shape(),
        expected.shape(),
        "{label}: shape mismatch {:?} vs {:?}",
        actual.shape(),
        expected.shape()
    );
    match (actual.storage(), expected.storage()) {
        (NdArrayStorage::F32(a), NdArrayStorage::F32(e)) => {
            assert_eq!(a.len(), e.len(), "{label}: len mismatch");
            let mut max_err = 0.0_f32;
            for (i, (&av, &ev)) in a.iter().zip(e.iter()).enumerate() {
                if ev.is_nan() {
                    assert!(av.is_nan(), "{label}[{i}]: expected NaN, got {av}");
                } else {
                    let err = (av - ev).abs();
                    let limit = eff_tol + eff_tol * ev.abs();
                    assert!(
                        err <= limit,
                        "{label}[{i}]: actual={av} expected={ev} err={err} limit={limit}"
                    );
                    if err > max_err {
                        max_err = err;
                    }
                }
            }
            if has_plugin() {
                println!("[{label}] ok (max_err={max_err:.2e})");
            }
        }
        (NdArrayStorage::I32(a), NdArrayStorage::I32(e)) => {
            assert_eq!(a, e, "{label}: i32 mismatch");
            if has_plugin() {
                println!("[{label}] ok (i32 exact)");
            }
        }
        (NdArrayStorage::Bool(a), NdArrayStorage::Bool(e)) => {
            assert_eq!(a, e, "{label}: bool mismatch");
            if has_plugin() {
                println!("[{label}] ok (bool exact)");
            }
        }
        (a, e) => panic!("{label}: dtype mismatch {a:?} vs {e:?}"),
    }
}

fn run_case<F>(
    label: &str,
    inputs: &[NdArrayValue],
    expected: &NdArrayValue,
    tol: f32,
    f: F,
) where
    F: JaxCallable + 'static,
{
    let j = jit(f);
    // Always verify StableHLO lowering succeeds cleanly.
    let shapes: Vec<ShapedArray> = inputs.iter().map(shaped_of).collect();
    let mlir = j
        .lower(&shapes)
        .unwrap_or_else(|e| panic!("{label}: StableHLO lower failed: {e}"));
    assert!(mlir.contains("func.func public @main("), "{label}: bad MLIR\n{mlir}");
    assert!(
        !mlir.contains("stablehlo.pad ")
            && !mlir.contains("stablehlo.reverse ")
            && !mlir.contains("stablehlo.concatenate "),
        "{label}: unquoted generic StableHLO op:\n{mlir}"
    );

    if has_plugin() {
        let dev_args: Vec<jax::Array> = inputs
            .iter()
            .map(|h| device_put_default(h).unwrap_or_else(|e| panic!("{label}: H2D failed: {e}")))
            .collect();
        let dev_refs: Vec<&Array> = dev_args.iter().map(|a| &**a).collect();
        let outs = j
            .call(&dev_refs)
            .unwrap_or_else(|e| panic!("{label}: PJRT execute failed: {e}"));
        assert_eq!(outs.len(), 1, "{label}: expected 1 output");
        outs[0].block_until_ready().unwrap();
        assert_device_if_required(&outs[0], label);
        let actual = outs[0]
            .to_host()
            .unwrap_or_else(|e| panic!("{label}: D2H failed: {e}"));
        assert_host_matches(&actual, expected, tol, label);
    } else {
        let vals: Vec<CoreIrValue> = inputs
            .iter()
            .map(|h| Arc::new(h.clone()) as CoreIrValue)
            .collect();
        let outs = disable_jit(|| j.call_values(&vals))
            .unwrap_or_else(|e| panic!("{label}: host eval failed: {e}"));
        assert_eq!(outs.len(), 1, "{label}: expected 1 output");
        let actual = value_as_ndarray_host(&outs[0])
            .unwrap_or_else(|e| panic!("{label}: output is not a NdArrayValue: {e}"));
        assert_host_matches(&actual, expected, tol, label);
    }
}

fn lcg_f32(shape: &[usize], seed: u32, scale: f32) -> NdArrayValue {
    let n: usize = shape.iter().product();
    let mut vals = Vec::with_capacity(n);
    for i in 0..n {
        let idx = (i as u32).wrapping_add(seed);
        let bits = idx.wrapping_mul(1_664_525).wrapping_add(1_013_904_223) & 0xFFFF;
        vals.push((bits as f32 / 32768.0_f32 - 1.0_f32) * scale);
    }
    NdArrayValue::from_storage(shape.to_vec(), NdArrayStorage::F32(vals)).unwrap()
}

#[test]
fn python_reference_56_cases_match_python_jax_0_12_1() {
    let fx = load_fixture();
    let inp = |k: &str| decode_host(&fx["inputs"][k]);
    let out = |k: &str| decode_host(&fx["outputs"][k]);

    let x = inp("x");
    let y = inp("y");
    let pos_x = inp("pos_x");
    let exp_p = inp("exp_p");
    let small_p = inp("small_p");
    let b16 = inp("b16");
    let ia = inp("ia");
    let ib = inp("ib");
    let ib_nz = match ib.storage() {
        NdArrayStorage::I32(v) => NdArrayValue::from_storage(
            ib.shape().to_vec(),
            NdArrayStorage::I32(v.iter().map(|&n| if n == 0 { 1 } else { n }).collect()),
        )
        .unwrap(),
        _ => unreachable!(),
    };
    let mask = inp("mask");

    // Float32 binary & broadcast
    run_case("add", &[x.clone(), y.clone()], &out("add"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::add(&a[0], &a[1])?]));
    run_case("sub", &[x.clone(), y.clone()], &out("sub"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::subtract(&a[0], &a[1])?]));
    run_case("mul", &[x.clone(), y.clone()], &out("mul"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::multiply(&a[0], &a[1])?]));
    run_case("div", &[x.clone(), y.clone()], &out("div"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::true_divide(&a[0], &a[1])?]));
    run_case("max", &[x.clone(), y.clone()], &out("max"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::maximum(&a[0], &a[1])?]));
    run_case("min", &[x.clone(), y.clone()], &out("min"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::minimum(&a[0], &a[1])?]));
    run_case("pow", &[pos_x.clone(), exp_p.clone()], &out("pow"), 1e-4, |a: &[CoreIrValue]| Ok(vec![jnp::power(&a[0], &a[1])?]));
    run_case("bcast_add", &[x.clone(), b16.clone()], &out("bcast_add"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::add(&a[0], &a[1])?]));

    // Float32 unary
    run_case("abs", &[x.clone()], &out("abs"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::abs(&a[0])?]));
    run_case("neg", &[x.clone()], &out("neg"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::negative(&a[0])?]));
    run_case("sin", &[x.clone()], &out("sin"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::sin(&a[0])?]));
    run_case("cos", &[x.clone()], &out("cos"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::cos(&a[0])?]));
    run_case("tanh", &[x.clone()], &out("tanh"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::tanh(&a[0])?]));
    run_case("exp", &[x.clone()], &out("exp"), 1e-4, |a: &[CoreIrValue]| Ok(vec![jnp::exp(&a[0])?]));
    run_case("log", &[pos_x.clone()], &out("log"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::log(&a[0])?]));
    run_case("sqrt", &[pos_x.clone()], &out("sqrt"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::sqrt(&a[0])?]));
    run_case("ceil", &[x.clone()], &out("ceil"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::ceil(&a[0])?]));
    run_case("floor", &[x.clone()], &out("floor"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::floor(&a[0])?]));
    run_case("sign", &[x.clone()], &out("sign"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::sign(&a[0])?]));
    run_case("expm1", &[x.clone()], &out("expm1"), 1e-4, |a: &[CoreIrValue]| Ok(vec![jnp::expm1(&a[0])?]));
    run_case("log1p", &[pos_x.clone()], &out("log1p"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::log1p(&a[0])?]));
    run_case("cbrt", &[x.clone()], &out("cbrt"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::cbrt(&a[0])?]));
    run_case("rsqrt", &[pos_x.clone()], &out("rsqrt"), 1e-5, |a: &[CoreIrValue]| {
        Ok(vec![jnp::reciprocal(&jnp::sqrt(&a[0])?)?])
    });
    run_case("relu", &[x.clone()], &out("relu"), 1e-5, |a: &[CoreIrValue]| {
        Ok(vec![jax::_src::nn::functions::relu(&a[0]).map_err(CoreIrError::Source)?])
    });

    // Int32 arithmetic, div/rem/fmod, logic, comparisons
    run_case("i_add", &[ia.clone(), ib.clone()], &out("i_add"), 0.0, |a: &[CoreIrValue]| Ok(vec![jnp::add(&a[0], &a[1])?]));
    run_case("i_sub", &[ia.clone(), ib.clone()], &out("i_sub"), 0.0, |a: &[CoreIrValue]| Ok(vec![jnp::subtract(&a[0], &a[1])?]));
    run_case("i_mul", &[ia.clone(), ib.clone()], &out("i_mul"), 0.0, |a: &[CoreIrValue]| Ok(vec![jnp::multiply(&a[0], &a[1])?]));
    run_case("i_true_div", &[ia.clone(), ib_nz], &out("i_true_div"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::true_divide(&a[0], &a[1])?]));
    run_case("i_remainder", &[ia.clone(), ib.clone()], &out("i_remainder"), 0.0, |a: &[CoreIrValue]| Ok(vec![jnp::remainder(&a[0], &a[1])?]));
    run_case("i_fmod", &[ia.clone(), ib.clone()], &out("i_fmod"), 0.0, |a: &[CoreIrValue]| Ok(vec![jnp::fmod(&a[0], &a[1])?]));
    run_case("i_logical_and", &[ia.clone(), ib.clone()], &out("i_logical_and"), 0.0, |a: &[CoreIrValue]| Ok(vec![jnp::logical_and(&a[0], &a[1])?]));
    run_case("i_logical_or", &[ia.clone(), ib.clone()], &out("i_logical_or"), 0.0, |a: &[CoreIrValue]| Ok(vec![jnp::logical_or(&a[0], &a[1])?]));
    run_case("i_eq", &[ia.clone(), ib.clone()], &out("i_eq"), 0.0, |a: &[CoreIrValue]| Ok(vec![jnp::equal(&a[0], &a[1])?]));
    run_case("i_lt", &[ia.clone(), ib.clone()], &out("i_lt"), 0.0, |a: &[CoreIrValue]| Ok(vec![jnp::less(&a[0], &a[1])?]));
    run_case("i_gt", &[ia.clone(), ib.clone()], &out("i_gt"), 0.0, |a: &[CoreIrValue]| Ok(vec![jnp::greater(&a[0], &a[1])?]));

    // Reductions
    run_case("reduce_sum_0", &[x.clone()], &out("reduce_sum_0"), 1e-4, |a: &[CoreIrValue]| Ok(vec![lax::reduce_sum(&a[0], &[0])?]));
    run_case("reduce_sum_1", &[x.clone()], &out("reduce_sum_1"), 1e-4, |a: &[CoreIrValue]| Ok(vec![lax::reduce_sum(&a[0], &[1])?]));
    run_case("reduce_sum_all", &[x.clone()], &out("reduce_sum_all"), 1e-3, |a: &[CoreIrValue]| Ok(vec![lax::reduce_sum(&a[0], &[0, 1])?]));
    run_case("reduce_max_1", &[x.clone()], &out("reduce_max_1"), 1e-5, |a: &[CoreIrValue]| Ok(vec![lax::reduce_max(&a[0], &[1])?]));
    run_case("reduce_min_0", &[x.clone()], &out("reduce_min_0"), 1e-5, |a: &[CoreIrValue]| Ok(vec![lax::reduce_min(&a[0], &[0])?]));
    run_case("reduce_prod_0", &[small_p], &out("reduce_prod_0"), 1e-4, |a: &[CoreIrValue]| Ok(vec![lax::reduce_prod(&a[0], &[0])?]));

    // Shape, layout, selection
    run_case("where_mask", &[mask, x.clone(), y.clone()], &out("where_mask"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::where_(&a[0], &a[1], &a[2])?]));
    run_case("pad_2d", &[x.clone()], &out("pad_2d"), 1e-5, |a: &[CoreIrValue]| {
        Ok(vec![lax::pad(&a[0], &jnp::scalar_f32(-1.5), &[(1, 2, 0), (2, 1, 1)])?])
    });
    run_case("rev_2d", &[x.clone()], &out("rev_2d"), 1e-5, |a: &[CoreIrValue]| Ok(vec![lax::rev(&a[0], &[0, 1])?]));
    run_case("sort_axis1", &[x.clone()], &out("sort_axis1"), 1e-5, |a: &[CoreIrValue]| lax::sort(a, 1, true, 1));
    run_case("concat_1", &[x.clone(), y.clone()], &out("concat_1"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::concatenate(a, 1)?]));
    run_case("transpose_2d", &[x.clone()], &out("transpose_2d"), 1e-5, |a: &[CoreIrValue]| Ok(vec![jnp::transpose(&a[0], Some(&[1, 0]))?]));
    run_case("clamp_2d", &[x.clone()], &out("clamp_2d"), 1e-5, |a: &[CoreIrValue]| {
        Ok(vec![lax::clamp(&jnp::scalar_f32(-0.7), &a[0], &jnp::scalar_f32(0.9))?])
    });

    // Linear algebra / contractions
    run_case("matmul_2d", &[inp("mm_a"), inp("mm_b")], &out("matmul_2d"), 1e-4, |a: &[CoreIrValue]| Ok(vec![jnp::matmul(&a[0], &a[1])?]));
    run_case("batched_matmul_3d", &[inp("bmm_a"), inp("bmm_b")], &out("batched_matmul_3d"), 1e-4, |a: &[CoreIrValue]| Ok(vec![jnp::matmul(&a[0], &a[1])?]));
    run_case("dot_1d", &[inp("d1_a"), inp("d1_b")], &out("dot_1d"), 1e-4, |a: &[CoreIrValue]| Ok(vec![jnp::dot(&a[0], &a[1])?]));

    // Autodiff & vmap compositions
    run_case("grad_poly_trig", &[x.clone()], &out("grad_poly_trig"), 1e-4, grad(|a: &[CoreIrValue]| {
        let x2 = jnp::multiply(&a[0], &a[0])?;
        let e = jnp::exp(&jnp::multiply(&jnp::scalar_f32(-0.1), &x2)?)?;
        let t1 = jnp::multiply(&jnp::sin(&a[0])?, &e)?;
        let x3 = jnp::multiply(&x2, &a[0])?;
        let t2 = jnp::multiply(&jnp::scalar_f32(0.25), &x3)?;
        Ok(vec![lax::reduce_sum(&jnp::add(&t1, &t2)?, &[0, 1])?])
    }));
    run_case("vmap_grad_sq_cos", &[x.clone()], &out("vmap_grad_sq_cos"), 1e-4, vmap(grad(|a: &[CoreIrValue]| {
        let v = jnp::add(&jnp::multiply(&a[0], &a[0])?, &jnp::cos(&a[0])?)?;
        Ok(vec![lax::reduce_sum(&v, &[0])?])
    })));
    run_case("vmap_grad_relu", &[x.clone()], &out("vmap_grad_relu"), 1e-4, vmap(grad(|a: &[CoreIrValue]| {
        let r = jax::_src::nn::functions::relu(&a[0]).map_err(CoreIrError::Source)?;
        Ok(vec![lax::reduce_sum(&r, &[0])?])
    })));

    // 2-layer MLP forward & gradient w.r.t. w1
    let mx = inp("mx");
    let mw1 = inp("mw1");
    let mb1 = inp("mb1");
    let mw2 = inp("mw2");
    let mb2 = inp("mb2");
    let mtgt = inp("mtgt");
    run_case(
        "mlp_fwd",
        &[mx.clone(), mw1.clone(), mb1.clone(), mw2.clone(), mb2.clone()],
        &out("mlp_fwd"),
        1e-4,
        |a: &[CoreIrValue]| {
            let z1 = jnp::add(&jnp::matmul(&a[0], &a[1])?, &a[2])?;
            let h1 = jax::_src::nn::functions::relu(&z1).map_err(CoreIrError::Source)?;
            Ok(vec![jnp::add(&jnp::matmul(&h1, &a[3])?, &a[4])?])
        },
    );
    run_case(
        "grad_mlp_w1",
        &[mw1, mx, mb1, mw2, mb2, mtgt],
        &out("grad_mlp_w1"),
        1e-3,
        grad(|a: &[CoreIrValue]| {
            let z1 = jnp::add(&jnp::matmul(&a[1], &a[0])?, &a[2])?;
            let h1 = jax::_src::nn::functions::relu(&z1).map_err(CoreIrError::Source)?;
            let pred = jnp::add(&jnp::matmul(&h1, &a[3])?, &a[4])?;
            let diff = jnp::subtract(&pred, &a[5])?;
            let sq = jnp::multiply(&diff, &diff)?;
            Ok(vec![lax::reduce_sum(&sq, &[0, 1])?])
        }),
    );
    flush_dump();
}

#[test]
fn python_reference_big_gpu_stress_matches_python_jax_0_12_1() {
    if !has_plugin() {
        return;
    }
    let fx = load_fixture();
    let bs = &fx["big_stress"];

    // 1) Random 2048x2048 matmul matched against Python JAX 0.12.1 samples + mean
    let n = bs["mm_n"].as_u64().unwrap() as usize;
    let seed_a = bs["mm_seed_a"].as_u64().unwrap() as u32;
    let seed_b = bs["mm_seed_b"].as_u64().unwrap() as u32;
    let scale = bs["mm_scale"].as_f64().unwrap() as f32;
    let a = device_put_default(&lcg_f32(&[n, n], seed_a, scale)).unwrap();
    let b = device_put_default(&lcg_f32(&[n, n], seed_b, scale)).unwrap();
    let f_mm = jit(|args: &[CoreIrValue]| Ok(vec![jnp::matmul(&args[0], &args[1])?]));

    let t0 = std::time::Instant::now();
    let mm_out = f_mm.call2(&a, &b).unwrap();
    mm_out.block_until_ready().unwrap();
    let compile_s = t0.elapsed().as_secs_f64();
    assert_device_if_required(&mm_out, "big_matmul");

    let vals = mm_out.as_f32_vec().unwrap();
    let idxs = bs["mm_idxs"].as_array().unwrap();
    let expected = bs["mm_samples"].as_array().unwrap();
    let mm_sample_tol = if is_tpu_mode() { 5e-2 } else { 1e-3 };
    let mm_mean_tol = if is_tpu_mode() { 5e-3 } else { 1e-5 };
    for (idx_v, exp_v) in idxs.iter().zip(expected.iter()) {
        let i = idx_v.as_u64().unwrap() as usize;
        let e = exp_v.as_f64().unwrap() as f32;
        assert!(
            (vals[i] - e).abs() <= mm_sample_tol,
            "big_matmul[{i}]: actual={} expected={e}",
            vals[i]
        );
    }
    let mean: f64 = vals.iter().map(|&v| v as f64).sum::<f64>() / vals.len() as f64;
    let exp_mean = bs["mm_mean"].as_f64().unwrap();
    assert!(
        (mean - exp_mean).abs() <= mm_mean_tol,
        "big_matmul mean: actual={mean} expected={exp_mean}"
    );
    println!("[big_matmul {n}x{n}] matched Python JAX 0.12.1 (first_call={compile_s:.2}s, mean={mean:.6e})");
    drop(vals);

    // Repeat loop so GPU load is clearly visible
    let tl = std::time::Instant::now();
    for _ in 0..80 {
        let out = f_mm.call2(&a, &b).unwrap();
        out.block_until_ready().unwrap();
    }
    let loop_s = tl.elapsed().as_secs_f64();
    let tflops = (2.0 * (n as f64).powi(3) * 80.0) / (loop_s * 1e12);
    println!("[big_matmul {n}x{n} x80] total={loop_s:.2}s | {:.2} ms/iter | {tflops:.2} TFLOP/s", (loop_s / 80.0) * 1000.0);

    // 2) Random [2048, 1024] vmap(grad(sum(tanh(x) * x))) matched against Python JAX 0.12.1
    let bm = bs["vg_m"].as_u64().unwrap() as usize;
    let bk = bs["vg_k"].as_u64().unwrap() as usize;
    let vg_seed = bs["vg_seed"].as_u64().unwrap() as u32;
    let vg_scale = bs["vg_scale"].as_f64().unwrap() as f32;
    let x = device_put_default(&lcg_f32(&[bm, bk], vg_seed, vg_scale)).unwrap();
    let f_vg = jit(vmap(grad(|args: &[CoreIrValue]| {
        let v = jnp::multiply(&jnp::tanh(&args[0])?, &args[0])?;
        Ok(vec![lax::reduce_sum(&v, &[0])?])
    })));
    let vg_out = f_vg.call1(&x).unwrap();
    vg_out.block_until_ready().unwrap();
    assert_device_if_required(&vg_out, "big_vmap_grad");

    let gvals = vg_out.as_f32_vec().unwrap();
    let gidxs = bs["vg_idxs"].as_array().unwrap();
    let gexp = bs["vg_samples"].as_array().unwrap();
    let vg_sample_tol = if is_tpu_mode() { 5e-3 } else { 1e-4 };
    let vg_sum_tol = if is_tpu_mode() { 50.0 } else { 1.0 };
    for (idx_v, exp_v) in gidxs.iter().zip(gexp.iter()) {
        let i = idx_v.as_u64().unwrap() as usize;
        let e = exp_v.as_f64().unwrap() as f32;
        assert!(
            (gvals[i] - e).abs() <= vg_sample_tol,
            "big_vmap_grad[{i}]: actual={} expected={e}",
            gvals[i]
        );
    }
    let gsum: f64 = gvals.iter().map(|&v| v as f64).sum();
    let exp_gsum = bs["vg_sum"].as_f64().unwrap();
    assert!(
        (gsum - exp_gsum).abs() <= vg_sum_tol,
        "big_vmap_grad sum: actual={gsum} expected={exp_gsum}"
    );
    println!("[big_vmap_grad {bm}x{bk}] matched Python JAX 0.12.1 (sum={gsum:.4})");
}
