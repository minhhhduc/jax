//! Rust runner for the pinned JAX golden fixture `tests/fixtures/jax_goldens_v1.json`.
//!
//! The fixture is generated from pinned Python JAX 0.12.1 by
//! `tools/generate_jax_goldens.py` (the owner-authorized narrow R-07 exception for
//! offline fixture regeneration) and records `Py -> native` ground truth for the
//! migrated `jax.numpy` elementwise ufuncs: output values, shapes, dtypes, raised
//! source errors, top-level `jax.make_jaxpr` primitive names and
//! `jax.grad(lambda x: jnp.sum(op(x, *remaining_inputs)))` gradients.
//!
//! This runner never executes Python, never derives an expectation from the Rust
//! implementation and never skips: an unavailable fixture, an unavailable PJRT
//! plugin, or an unsupported fixture entry fails the test.

use std::collections::HashSet;
pub mod absmax;

use jax::_src::api::{grad, make_jaxpr};
use jax::_src::core::{CoreIrError, CoreIrValue, Jaxpr, ShapedArray};
use jax::_src::dtypes::DType;
use jax::Array;
use jax::numpy::lax_numpy as jnp;
use ndarray::{ArrayD, IxDyn};
use num_bigint::BigInt;
use serde_json::Value;

/// Fixture path relative to `CARGO_MANIFEST_DIR`, loaded at runtime.
const FIXTURE_PATH: &str = "tests/fixtures/jax_goldens_v1.json";

pub fn tolerance() -> f32 {
    static TOL: std::sync::LazyLock<f32> = std::sync::LazyLock::new(|| {
        let manifest: Value =
            serde_json::from_str(include_str!("../fixtures/jax_goldens_manifest_v1.json")).unwrap();
        manifest["atol"].as_f64().unwrap() as f32
    });
    *TOL
}

struct GoldenArray {
    shape: Vec<usize>,
    values: Vec<f32>,
}

struct GoldenError {
    class: String,
    message: String,
}

struct GoldenCase {
    id: String,
    op: String,
    inputs: Vec<GoldenArray>,
    output: Option<GoldenArray>,
    error: Option<GoldenError>,
    primitives: Vec<String>,
    gradient: Option<GoldenArray>,
}

/// Run every case of the pinned golden fixture, reporting every mismatch.
pub fn run_fixture() {
    let root = load_fixture();
    let manifest: Value =
        serde_json::from_str(include_str!("../fixtures/jax_goldens_manifest_v1.json")).unwrap();
    assert_eq!(
        root["atol"].as_f64().unwrap(),
        manifest["atol"].as_f64().unwrap()
    );
    for key in ["jax_version", "jaxlib_version", "schema_version", "seed"] {
        assert_eq!(root.get(key).unwrap(), manifest.get(key).unwrap(), "{key}");
    }
    let cases = root["cases"].as_array().unwrap();
    let specs = manifest["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    assert_eq!(cases.len(), specs.len());
    let mut ids = HashSet::new();
    let mut failures = Vec::new();
    for (record, spec) in cases.iter().zip(specs) {
        let case = parse_case(record);
        assert!(ids.insert(case.id.clone()), "duplicate case {}", case.id);
        assert_eq!(spec["id"], case.id);
        assert_eq!(spec["op"], case.op);
        assert_eq!(spec["gradient"], case.gradient.is_some());
        assert_eq!(spec["expect"] == "error", case.error.is_some());
        let inputs = spec["inputs"].as_array().unwrap();
        assert_eq!(inputs.len(), case.inputs.len());
        for (x, desc) in case.inputs.iter().zip(inputs) {
            assert_eq!(desc["dtype"], "float32");
            assert_eq!(desc["shape"], serde_json::json!(x.shape), "{}", case.id);
        }
        if let Err(message) = run_case(&case) {
            failures.push(message);
        }
    }
    assert!(
        failures.is_empty(),
        "jax golden mismatches: {} of {} case(s) failed\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

pub fn load_fixture() -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE_PATH);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|error| {
        panic!(
            "jax golden fixture {} is unavailable ({error}); it is generated from pinned JAX 0.12.1 \
             by tools/generate_jax_goldens.py and must never be produced by Rust",
            path.display()
        )
    });
    serde_json::from_str(&text).unwrap_or_else(|error| {
        panic!(
            "jax golden fixture {} is not valid JSON ({error}); non-finite values must be encoded as \
             the strings \"NaN\", \"Infinity\" and \"-Infinity\"",
            path.display()
        )
    })
}

fn parse_case(v: &Value) -> GoldenCase {
    let id = v["id"].as_str().unwrap();
    assert!(!id.is_empty());
    assert_eq!(v["options"], serde_json::json!({}), "{id}");
    let array = |a: &Value| {
        assert_eq!(a["dtype"], "float32", "{id}");
        let shape: Vec<usize> = serde_json::from_value(a["shape"].clone()).unwrap();
        let values: Vec<_> = a["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| parse_value(x, id))
            .collect();
        assert_eq!(values.len(), shape.iter().product::<usize>(), "{id}");
        GoldenArray { shape, values }
    };
    let optional = |key: &str| match v.get(key).unwrap() {
        Value::Null => None,
        a => Some(array(a)),
    };
    let error = match v.get("error").unwrap() {
        Value::Null => None,
        e => Some(GoldenError {
            class: e["class"].as_str().unwrap().to_owned(),
            message: e["message"].as_str().unwrap().to_owned(),
        }),
    };
    let output = optional("output");
    let gradient = optional("gradient");
    let primitives: Vec<String> = serde_json::from_value(v["primitives"].clone()).unwrap();
    assert_ne!(output.is_some(), error.is_some(), "{id}");
    assert!(
        error.is_none() || (gradient.is_none() && primitives.is_empty()),
        "{id}"
    );
    GoldenCase {
        id: id.to_owned(),
        op: v["op"].as_str().unwrap().to_owned(),
        inputs: v["inputs"].as_array().unwrap().iter().map(array).collect(),
        output,
        error,
        primitives,
        gradient,
    }
}

pub fn parse_value(value: &Value, case: &str) -> f32 {
    match value {
        Value::Number(number) => number
            .as_f64()
            .unwrap_or_else(|| panic!("{case}: value {number} is not representable as f64"))
            as f32,
        Value::String(text) => match text.as_str() {
            "NaN" => f32::NAN,
            "Infinity" => f32::INFINITY,
            "-Infinity" => f32::NEG_INFINITY,
            other => panic!("{case}: unsupported string value {other:?}"),
        },
        other => panic!("{case}: unsupported value {other}"),
    }
}

fn run_case(case: &GoldenCase) -> Result<(), String> {
    let inputs: Vec<CoreIrValue> = case
        .inputs
        .iter()
        .map(|array| to_device(&array.shape, array.values.clone()))
        .collect::<Result<_, _>>()
        .map_err(|error| format!("{}: {error}", case.id))?;
    match &case.error {
        Some(expected) => run_error_case(case, &inputs, expected),
        None => run_value_case(case, &inputs),
    }
}

fn run_error_case(
    case: &GoldenCase,
    inputs: &[CoreIrValue],
    expected: &GoldenError,
) -> Result<(), String> {
    let error = match apply(&case.op, inputs) {
        Err(error) => error,
        Ok(_) => {
            return Err(format!(
                "{}: {} returned a value; expected {}: {}",
                case.id, case.op, expected.class, expected.message
            ));
        }
    };
    let class = error.source_class().ok_or_else(|| {
        format!(
            "{}: {} raised an error without a source class: {error}",
            case.id, case.op
        )
    })?;
    expect_eq(
        &case.id,
        "error class",
        format!("{class:?}"),
        expected.class.clone(),
    )?;
    expect_eq(
        &case.id,
        "error message",
        error.to_string(),
        expected.message.clone(),
    )
}

fn run_value_case(case: &GoldenCase, inputs: &[CoreIrValue]) -> Result<(), String> {
    let output = case
        .output
        .as_ref()
        .ok_or_else(|| format!("{}: value case without a recorded output", case.id))?;
    let actual = apply(&case.op, inputs)
        .map_err(|error| format!("{}: {} raised {error}", case.id, case.op))?;
    compare_array(&case.id, "output", &actual, output)?;

    let primitives = trace_primitives(case)
        .map_err(|error| format!("{}: make_jaxpr({}) raised {error}", case.id, case.op))?;
    expect_eq(
        &case.id,
        "top-level jaxpr primitives",
        primitives,
        case.primitives.clone(),
    )?;

    if let Some(expected) = &case.gradient {
        let computed = sum_gradient(case, inputs).map_err(|error| {
            format!(
                "{}: grad(jnp.sum({}(...))) raised {error}",
                case.id, case.op
            )
        })?;
        compare_array(&case.id, "gradient", &computed, expected)?;
    }
    Ok(())
}

/// `jax.grad(lambda x: jnp.sum(op(x, *remaining_inputs)))(first_input)`.
fn sum_gradient(case: &GoldenCase, inputs: &[CoreIrValue]) -> Result<CoreIrValue, CoreIrError> {
    let op = case.op.as_str();
    let sum_of_op = grad(
        |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            Ok(vec![jnp::sum(&apply(op, args)?, None, false)?])
        },
    );
    let grads = sum_of_op.call(inputs)?;
    match grads.as_slice() {
        [grad] => Ok(grad.clone()),
        _ => Err(CoreIrError::ValueError {
            message: format!("expected a single gradient, got {}", grads.len()),
        }),
    }
}

/// Top-level `jax.make_jaxpr(op)(*inputs)` primitive names, in source order.
fn trace_primitives(case: &GoldenCase) -> Result<Vec<String>, CoreIrError> {
    let in_avals: Vec<ShapedArray> = case.inputs.iter().map(|a| shaped(&a.shape)).collect();
    let op = case.op.as_str();
    let jaxpr = make_jaxpr(|args| Ok(vec![apply(op, args)?]), &in_avals)?;
    Ok(primitive_names(&jaxpr))
}

fn shaped(shape: &[usize]) -> ShapedArray {
    ShapedArray::new(
        shape.iter().map(|&dim| BigInt::from(dim)).collect(),
        DType::Float32,
        false,
    )
}

fn primitive_names(jaxpr: &Jaxpr) -> Vec<String> {
    jaxpr
        .eqns()
        .read()
        .expect("jaxpr eqns lock poisoned")
        .iter()
        .map(|eqn| eqn.primitive().name().expect("primitive name"))
        .collect()
}

fn apply(op: &str, args: &[CoreIrValue]) -> Result<CoreIrValue, CoreIrError> {
    match (op, args) {
        ("add", [x, y]) => jnp::add(x, y),
        ("subtract", [x, y]) => jnp::subtract(x, y),
        ("multiply", [x, y]) => jnp::multiply(x, y),
        ("true_divide", [x, y]) => jnp::true_divide(x, y),
        ("maximum", [x, y]) => jnp::maximum(x, y),
        ("minimum", [x, y]) => jnp::minimum(x, y),
        ("negative", [x]) => jnp::negative(x),
        ("abs", [x]) => jnp::abs(x),
        ("square", [x]) => jnp::square(x),
        ("positive", [x]) => jnp::positive(x),
        ("sin", [x]) => jnp::sin(x),
        ("log", [x]) => jnp::log(x),
        ("sqrt", [x]) => jnp::sqrt(x),
        ("floor", [x]) => jnp::floor(x),
        _ => panic!("unsupported op or arity: {op}/{}", args.len()),
    }
}

fn to_device(shape: &[usize], values: Vec<f32>) -> Result<CoreIrValue, String> {
    let host = ArrayD::from_shape_vec(IxDyn(shape), values).map_err(|error| {
        format!("cannot build a Float32 host array of shape {shape:?}: {error}")
    })?;
    jnp::asarray(host).map_err(|error| {
        format!(
            "cannot transfer a Float32 array to the PJRT device (is the CPU plugin available?): {error}"
        )
    })
}

fn compare_array(
    case: &str,
    what: &str,
    actual: &CoreIrValue,
    expected: &GoldenArray,
) -> Result<(), String> {
    let array = Array::from_core(actual.clone())
        .map_err(|error| format!("{case}: {what} is not a device array: {error}"))?;
    expect_eq(
        case,
        &format!("{what} shape"),
        array.shape().to_vec(),
        expected.shape.clone(),
    )?;
    expect_eq(
        case,
        &format!("{what} dtype"),
        array.dtype().name().to_string(),
        "float32".to_string(),
    )?;
    let host = array
        .to_host::<f32>()
        .map_err(|error| format!("{case}: {what} cannot be read back as Float32: {error}"))?;
    let values: Vec<f32> = host.iter().copied().collect();
    compare_values(case, what, &values, &expected.values)
}

#[test]
fn absmax_rejects_the_tolerance_boundary() {
    let root = load_fixture();
    let zeros = root["numeric"]["creation"]["calls"].as_array().unwrap()
        .iter().find(|c| c["op"] == "zeros").unwrap();
    let expected = zeros["output"]["values"].as_array().unwrap()
        .iter().map(|v| parse_value(v, "zeros")).collect::<Vec<_>>();
    let mut actual = expected.clone();
    *actual.last_mut().unwrap() += tolerance();
    let error = compare_values("zeros", "output", &actual, &expected).unwrap_err();
    assert!(error.contains("absmax"));
}

/// Exact NaN agreement, exact signed infinity, the manifest tolerance elsewhere.
fn compare_values(case: &str, what: &str, actual: &[f32], expected: &[f32]) -> Result<(), String> {
    if actual.len() != expected.len() {
        return Err(format!(
            "{case}: {what} has {} values, expected {} (actual {actual:?}, expected {expected:?})",
            actual.len(),
            expected.len()
        ));
    }
    absmax::check(
        actual.iter().zip(expected).map(|(&a, &b)| (a.into(), b.into())),
        Some(tolerance().into()),
        None,
    )
    .map_err(|e| format!("{case}: {what} {e}"))
}

fn expect_eq<T: PartialEq + std::fmt::Debug>(
    case: &str,
    what: &str,
    actual: T,
    expected: T,
) -> Result<(), String> {
    if actual == expected {
        Ok(())
    } else {
        Err(format!(
            "{case}: {what} mismatch: actual {actual:?}, expected {expected:?}"
        ))
    }
}
