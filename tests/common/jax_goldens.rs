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

use jax::_src::api::{grad, make_jaxpr};
use jax::_src::core::{CoreIrError, CoreIrValue, Jaxpr, ShapedArray};
use jax::_src::dtypes::DType;
use jax::Array;
use jax::numpy::lax_numpy as jnp;
use ndarray::{ArrayD, IxDyn};
use num_bigint::BigInt;
use serde_json::{Map, Value};

/// Fixture path relative to `CARGO_MANIFEST_DIR`, loaded at runtime.
const FIXTURE_PATH: &str = "tests/fixtures/jax_goldens_v1.json";

/// Absolute tolerance carried over unchanged from the hand-written
/// `elementwise_ufuncs_match_reference_values` expectations. A mismatch is fixed
/// in the source logic, never by relaxing this tolerance.
const ABS_TOLERANCE: f32 = 1e-6;

/// Binary ufuncs migrated from `elementwise_ufuncs_match_reference_values`,
/// with their original `x = [1.0, -2.0]` / `y = [3.0, 4.0]` inputs.
const MIGRATED_BINARY: &[&str] = &[
    "add",
    "subtract",
    "multiply",
    "true_divide",
    "maximum",
    "minimum",
];

/// Unary ufuncs migrated from the same test, keeping the original `x` argument.
const MIGRATED_UNARY_X: &[&str] = &["negative", "abs", "square", "positive", "sin"];

/// Unary ufuncs migrated from the same test, keeping the original `y` argument.
const MIGRATED_UNARY_Y: &[&str] = &["log", "sqrt", "floor"];

const ORIGINAL_X: [f32; 2] = [1.0, -2.0];
const ORIGINAL_Y: [f32; 2] = [3.0, 4.0];

/// Argument count of every supported op, used to validate a case before it runs.
const OP_ARITIES: &[(&str, usize)] = &[
    ("add", 2),
    ("subtract", 2),
    ("multiply", 2),
    ("true_divide", 2),
    ("maximum", 2),
    ("minimum", 2),
    ("negative", 1),
    ("abs", 1),
    ("square", 1),
    ("positive", 1),
    ("sin", 1),
    ("log", 1),
    ("sqrt", 1),
    ("floor", 1),
];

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
    assert_header(&root);
    let cases = parse_cases(&root);
    assert_migrated_inputs_covered(&cases);
    // Strict plugin failure: the fixture is worthless without a device, so a
    // missing PJRT plugin aborts instead of skipping the comparison.
    to_device(&[], vec![0.0_f32]).unwrap_or_else(|error| {
        panic!("jax golden runner cannot place a Float32 array on a PJRT device: {error}")
    });
    let mut failures = Vec::new();
    for case in &cases {
        if let Err(message) = run_case(case) {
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

fn load_fixture() -> Value {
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

fn assert_header(root: &Value) {
    let object = object_of(root, "fixture root");
    let schema_version = u64_field(object, "schema_version", "fixture");
    assert_eq!(
        schema_version, 1,
        "jax golden fixture: unsupported schema_version {schema_version}"
    );
    assert_eq!(
        string_field(object, "jax_version", "fixture"),
        "0.12.1",
        "jax golden fixture: unexpected jax_version"
    );
    assert_eq!(
        string_field(object, "jaxlib_version", "fixture"),
        "0.12.1",
        "jax golden fixture: unexpected jaxlib_version"
    );
    assert_eq!(
        u64_field(object, "seed", "fixture"),
        1025,
        "jax golden fixture: unexpected seed"
    );
}

fn parse_cases(root: &Value) -> Vec<GoldenCase> {
    let object = object_of(root, "fixture root");
    let cases = list_field(object, "cases", "fixture");
    assert!(
        !cases.is_empty(),
        "jax golden fixture: cases must not be empty"
    );
    let parsed: Vec<GoldenCase> = cases.iter().map(parse_case).collect();
    let mut ids = HashSet::new();
    for case in &parsed {
        assert!(
            ids.insert(case.id.clone()),
            "jax golden fixture: duplicate case id {:?}",
            case.id
        );
    }
    parsed
}

fn parse_case(value: &Value) -> GoldenCase {
    let object = object_of(value, "case");
    let id = string_field(object, "id", "case");
    let op = string_field(object, "op", &id);
    let inputs: Vec<GoldenArray> = list_field(object, "inputs", &id)
        .iter()
        .map(|input| parse_array(input, &id, "input"))
        .collect();
    let options = object_of(
        expect_field(object, "options", &id),
        &format!("{id}: options"),
    );
    assert!(
        options.is_empty(),
        "{id}: unsupported options {options:?}; the runner implements none"
    );
    let output = match expect_field(object, "output", &id) {
        Value::Null => None,
        value => Some(parse_array(value, &id, "output")),
    };
    let error = match expect_field(object, "error", &id) {
        Value::Null => None,
        value => Some(parse_error(value, &id)),
    };
    let primitives = string_list(expect_field(object, "primitives", &id), &id, "primitives");
    let gradient = match expect_field(object, "gradient", &id) {
        Value::Null => None,
        value => Some(parse_array(value, &id, "gradient")),
    };
    assert!(
        output.is_some() != error.is_some(),
        "{id}: exactly one of output and error must be set"
    );
    assert!(
        error.is_none() || gradient.is_none(),
        "{id}: an error case cannot record a gradient"
    );
    assert!(
        error.is_none() || primitives.is_empty(),
        "{id}: an error case cannot record jaxpr primitives; make_jaxpr raises with the op"
    );
    GoldenCase {
        id,
        op,
        inputs,
        output,
        error,
        primitives,
        gradient,
    }
}

fn parse_array(value: &Value, case: &str, what: &str) -> GoldenArray {
    let context = format!("{case}: {what}");
    let object = object_of(value, &context);
    let dtype = string_field(object, "dtype", &context);
    assert_eq!(
        dtype, "float32",
        "{context}: unsupported dtype {dtype:?}; the runner handles Float32 only"
    );
    let shape: Vec<usize> = list_field(object, "shape", &context)
        .iter()
        .map(|dim| {
            dim.as_u64()
                .unwrap_or_else(|| panic!("{context}: shape entries must be non-negative integers"))
                as usize
        })
        .collect();
    let values: Vec<f32> = list_field(object, "values", &context)
        .iter()
        .map(|entry| parse_value(entry, &context))
        .collect();
    let expected_len: usize = shape.iter().product();
    assert_eq!(
        values.len(),
        expected_len,
        "{context}: {} values recorded for shape {shape:?}",
        values.len()
    );
    GoldenArray { shape, values }
}

fn parse_value(value: &Value, case: &str) -> f32 {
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

fn parse_error(value: &Value, case: &str) -> GoldenError {
    let context = format!("{case}: error");
    let object = object_of(value, &context);
    GoldenError {
        class: string_field(object, "class", &context),
        message: string_field(object, "message", &context),
    }
}

fn object_of<'a>(value: &'a Value, context: &str) -> &'a Map<String, Value> {
    value
        .as_object()
        .unwrap_or_else(|| panic!("jax golden fixture: {context} must be a JSON object"))
}

fn expect_field<'a>(object: &'a Map<String, Value>, key: &str, context: &str) -> &'a Value {
    object
        .get(key)
        .unwrap_or_else(|| panic!("jax golden fixture: {context} is missing {key}"))
}

fn string_field(object: &Map<String, Value>, key: &str, context: &str) -> String {
    let value = expect_field(object, key, context);
    value
        .as_str()
        .unwrap_or_else(|| panic!("jax golden fixture: {context} field {key} must be a string"))
        .to_string()
}

fn u64_field(object: &Map<String, Value>, key: &str, context: &str) -> u64 {
    expect_field(object, key, context)
        .as_u64()
        .unwrap_or_else(|| panic!("jax golden fixture: {context} field {key} must be an integer"))
}

fn list_field<'a>(object: &'a Map<String, Value>, key: &str, context: &str) -> &'a Vec<Value> {
    expect_field(object, key, context)
        .as_array()
        .unwrap_or_else(|| panic!("jax golden fixture: {context} field {key} must be an array"))
}

fn string_list(value: &Value, case: &str, what: &str) -> Vec<String> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("{case}: {what} must be an array of strings"))
        .iter()
        .map(|entry| {
            entry
                .as_str()
                .unwrap_or_else(|| panic!("{case}: {what} entries must be strings"))
                .to_string()
        })
        .collect()
}

/// The migrated target cases must keep their original input arrays.
fn assert_migrated_inputs_covered(cases: &[GoldenCase]) {
    let covers = |op: &str, inputs: &[[f32; 2]]| {
        cases.iter().any(|case| {
            case.op == op
                && case.error.is_none()
                && case.inputs.len() == inputs.len()
                && case
                    .inputs
                    .iter()
                    .zip(inputs)
                    .all(|(actual, expected)| actual.values.as_slice() == expected.as_slice())
        })
    };
    for &op in MIGRATED_BINARY {
        assert!(
            covers(op, &[ORIGINAL_X, ORIGINAL_Y]),
            "jax golden fixture lost the migrated case {op}({ORIGINAL_X:?}, {ORIGINAL_Y:?})"
        );
    }
    for &op in MIGRATED_UNARY_X {
        assert!(
            covers(op, &[ORIGINAL_X]),
            "jax golden fixture lost the migrated case {op}({ORIGINAL_X:?})"
        );
    }
    for &op in MIGRATED_UNARY_Y {
        assert!(
            covers(op, &[ORIGINAL_Y]),
            "jax golden fixture lost the migrated case {op}({ORIGINAL_Y:?})"
        );
    }
}

fn run_case(case: &GoldenCase) -> Result<(), String> {
    let arity = OP_ARITIES
        .iter()
        .find(|(name, _)| *name == case.op)
        .map(|&(_, arity)| arity)
        .ok_or_else(|| format!("{}: unsupported op {:?}", case.id, case.op))?;
    if case.inputs.len() != arity {
        return Err(format!(
            "{}: {:?} takes {arity} input(s), the fixture records {}",
            case.id,
            case.op,
            case.inputs.len()
        ));
    }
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
    match grads.len() {
        1 => Ok(grads.into_iter().next().expect("checked length 1")),
        other => Err(CoreIrError::ValueError {
            message: format!("grad with argnums=[0] produced {other} gradients"),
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
        _ => unreachable!("op name and arity are validated before apply"),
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

/// Exact NaN agreement, exact signed infinity, `ABS_TOLERANCE` elsewhere.
fn compare_values(case: &str, what: &str, actual: &[f32], expected: &[f32]) -> Result<(), String> {
    if actual.len() != expected.len() {
        return Err(format!(
            "{case}: {what} has {} values, expected {} (actual {actual:?}, expected {expected:?})",
            actual.len(),
            expected.len()
        ));
    }
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let matches = if expected.is_nan() {
            actual.is_nan()
        } else if expected.is_infinite() {
            // `==` also enforces the sign of the infinity.
            actual == expected
        } else {
            !actual.is_nan() && !actual.is_infinite() && (actual - expected).abs() < ABS_TOLERANCE
        };
        if !matches {
            return Err(format!(
                "{case}: {what}[{index}] mismatch: actual {actual}, expected {expected} \
                 (absolute tolerance {ABS_TOLERANCE})"
            ));
        }
    }
    Ok(())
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
