//! Proves the Rust → StableHLO path for the fused frontend ops.
//!
//! Each op must lower to a **single** StableHLO module that contains the whole chain
//! (`reduce`/`exponential`/`log`/`logistic`/`select` …), which is what XLA needs in order
//! to fuse it the way Python JAX does. Without a PJRT plugin the same body still runs
//! eagerly, so this test is plugin-independent.

use jax::_src::core::CoreIrValue;
use jax::_src::host_array::{HostArray, HostStorage};
use jax::_src::stages::Lowered;
use jax::{Array, nn};
use jax::scipy::special as sp;

fn f32_array(data: Vec<f32>, shape: Vec<usize>) -> Array {
    Array::from_host(HostArray::from_storage(shape, HostStorage::F32(data)).expect("host array"))
}

fn lowered(op: &str, jaxpr: jax::_src::core::Jaxpr) -> String {
    let lowered = Lowered::from_jaxpr(op, &jaxpr).unwrap_or_else(|e| panic!("{op}: lower failed: {e}"));
    let text = lowered.as_text().to_owned();
    assert!(
        text.contains("stablehlo."),
        "{op}: module is not StableHLO:\n{text}"
    );
    let funcs = text.matches("func.func").count();
    assert_eq!(funcs, 1, "{op}: expected one fused module, got {funcs}:\n{text}");
    text
}

fn assert_ops(op: &str, text: &str, ops: &[&str]) {
    for needle in ops {
        assert!(
            text.contains(needle),
            "{op}: StableHLO module is missing `{needle}`:\n{text}"
        );
    }
    let count = text.matches("stablehlo.").count();
    assert!(
        count >= 4,
        "{op}: only {count} StableHLO ops in the module — the chain was split:\n{text}"
    );
}

#[test]
fn softmax_lowers_to_one_fused_module() {
    let x = f32_array(vec![0.5, -1.0, 2.0, 0.0, 1.5, -0.5], vec![2, 3]);
    let jaxpr = jax::make_jaxpr_array(|args: &[Array]| nn::softmax(&args[0]), &[x]).expect("trace");
    let text = lowered("softmax", jaxpr);
    assert_ops("softmax", &text, &["stablehlo.reduce", "stablehlo.exponential"]);
}

#[test]
fn log_softmax_lowers_to_one_fused_module() {
    let x = f32_array(vec![0.5, -1.0, 2.0, 0.0, 1.5, -0.5], vec![2, 3]);
    let jaxpr = jax::make_jaxpr_array(|args: &[Array]| nn::log_softmax(&args[0]), &[x]).expect("trace");
    let text = lowered("log_softmax", jaxpr);
    assert_ops(
        "log_softmax",
        &text,
        &["stablehlo.reduce", "stablehlo.exponential", "stablehlo.log"],
    );
}

#[test]
fn log_sigmoid_lowers_to_one_fused_module() {
    let x = f32_array(vec![0.5, -1.0, 2.0, 0.0], vec![4]);
    let jaxpr = jax::make_jaxpr_array(|args: &[Array]| nn::log_sigmoid(&args[0]), &[x]).expect("trace");
    let text = lowered("log_sigmoid", jaxpr);
    assert_ops("log_sigmoid", &text, &["stablehlo.exponential", "stablehlo.log"]);
}

#[test]
fn logsumexp_lowers_to_one_fused_module() {
    let x = f32_array(vec![0.5, -1.0, 2.0, 0.0], vec![2, 2]);
    let jaxpr = jax::make_jaxpr_array(|args: &[Array]| nn::logsumexp(&args[0]), &[x]).expect("trace");
    let text = lowered("logsumexp", jaxpr);
    assert_ops("logsumexp", &text, &["stablehlo.reduce", "stablehlo.exponential"]);
}

#[test]
fn scipy_xlogy_lowers_to_one_fused_module() {
    let x = f32_array(vec![0.5, 0.0, 2.0, 1.5], vec![4]);
    let y = f32_array(vec![1.5, 2.0, 0.5, 3.0], vec![4]);
    let jaxpr = jax::make_jaxpr_array(
        |args: &[Array]| sp::xlogy(&args[0], &args[1]),
        &[x, y],
    )
    .expect("trace");
    let text = lowered("xlogy", jaxpr);
    assert_ops("xlogy", &text, &["stablehlo.log", "stablehlo.select"]);
}

#[test]
fn fused_path_reports_identity_when_no_plugin() {
    // With no PJRT plugin configured the fused body must still evaluate eagerly and stay
    // numerically identical to the per-primitive path.
    let x = f32_array(vec![0.5, -1.0, 2.0, 0.0], vec![2, 2]);
    let fused = nn::softmax(&x);
    let expected = {
        let m = jax::numpy::max(&x, Some(&[-1]), true);
        let shifted = jax::numpy::subtract(&x, &m);
        let e = jax::numpy::exp(&shifted);
        let denom = jax::numpy::sum_axis(&e, Some(&[-1]), true);
        jax::numpy::divide(&e, &denom)
    };
    let a: Vec<f32> = match fused.to_host().expect("host").storage() {
        HostStorage::F32(values) => values.clone(),
        other => panic!("unexpected dtype {:?}", other.dtype()),
    };
    let b: Vec<f32> = match expected.to_host().expect("host").storage() {
        HostStorage::F32(values) => values.clone(),
        other => panic!("unexpected dtype {:?}", other.dtype()),
    };
    assert_eq!(a.len(), b.len());
    for (lhs, rhs) in a.iter().zip(b.iter()) {
        assert!((lhs - rhs).abs() <= 1e-6, "{lhs} != {rhs}");
    }
    let _: Option<&CoreIrValue> = None;
}

#[test]
#[ignore]
fn dump_softmax_module_64k() {
    let x = f32_array(vec![0.37f32; 65_536], vec![65_536]);
    let jaxpr = jax::make_jaxpr_array(|args: &[Array]| nn::softmax(&args[0]), &[x]).expect("trace");
    let lowered = Lowered::from_jaxpr("softmax", &jaxpr).expect("lower");
    std::fs::write(r"D:\tmp\agyread\softmax64k.mlir", lowered.as_text()).expect("write");
    println!("{}", lowered.as_text());
}
