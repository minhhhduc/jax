use jax::_src::core::CoreIrValue;
use ndarray::{ArrayD, IxDyn};
use serde_json::Value;
mod absmax;

#[path = "fixture.rs"]
mod fixture;

pub fn cases() -> &'static serde_json::Map<String, Value> {
    fixture::load_fixture()["numeric"].as_object().unwrap()
}

pub fn case(name: &str) -> &'static Value {
    cases()
        .get(name)
        .unwrap_or_else(|| panic!("missing fixture {name}"))
}

pub fn dims(s: &Value, key: &str) -> Vec<usize> {
    serde_json::from_value(s[key].clone()).unwrap()
}

pub fn index_mode(s: &Value) -> jax::_src::lax::lax::GatherScatterMode {
    use jax::_src::lax::lax::GatherScatterMode::*;
    [Clip, Fill, Drop, PromiseInBounds]
        .into_iter()
        .find(|m| m.as_str() == s["mode"])
        .unwrap()
}

pub fn input(spec: &Value, index: &str) -> ArrayD<f64> {
    let x = &spec["inputs"][index];
    ArrayD::from_shape_vec(IxDyn(&dims(x, "shape")), values(x)).unwrap()
}

// serde_json's arbitrary_precision retains the decimal token. Parse it once
// at the target precision, including JAX's nonfinite string encodings.
pub fn float<T: std::str::FromStr<Err = std::num::ParseFloatError>>(v: &Value) -> T {
    match v {
        Value::Number(n) => n.as_str(),
        Value::String(s) if matches!(s.as_str(), "NaN" | "Infinity" | "-Infinity") => s,
        _ => panic!("invalid float {v}"),
    }
    .parse()
    .unwrap()
}

fn values<T: std::str::FromStr<Err = std::num::ParseFloatError>>(x: &Value) -> Vec<T> {
    x["values"].as_array().unwrap().iter().map(float).collect()
}

pub fn check(spec: &Value, actual: &[f64], shape: &[usize]) {
    let expected = &spec["output"];
    assert_eq!(expected["dtype"], spec["dtype"]);
    assert_eq!(expected["shape"], serde_json::json!(shape));
    let values = values(expected);
    assert_eq!(actual.len(), values.len());
    absmax::check(
        actual.iter().copied().zip(values),
        spec["atol"].as_f64(),
        spec["rtol"].as_f64(),
    )
    .unwrap();
}

pub fn operand(spec: &Value, key: &str) -> CoreIrValue {
    let x = &spec["inputs"][key];
    macro_rules! array {
        ($t:ty) => {{
            let shape = dims(x, "shape");
            let values = serde_json::from_value(x["values"].clone()).unwrap();
            jax::numpy::asarray(ArrayD::<$t>::from_shape_vec(IxDyn(&shape), values).unwrap())
        }};
    }
    match x["dtype"].as_str().unwrap() {
        "float32" => jax::numpy::asarray(
            ArrayD::<f32>::from_shape_vec(IxDyn(&dims(x, "shape")), values(x)).unwrap(),
        ),
        "float64" => jax::numpy::asarray(input(spec, key)),
        "int8" => array!(i8),
        "int16" => array!(i16),
        "int32" => array!(i32),
        "bool" => array!(bool),
        "uint8" => array!(u8),
        "uint16" => array!(u16),
        "uint32" => array!(u32),
        "complex64" => {
            let values = x["values"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| {
                    let [r, i] = v.as_array().unwrap().as_slice() else {
                        panic!("invalid complex pair {v}")
                    };
                    num_complex::Complex32::new(float(r), float(i))
                })
                .collect();
            jax::numpy::asarray(ArrayD::from_shape_vec(IxDyn(&dims(x, "shape")), values).unwrap())
        }
        dtype => panic!("{key}: unsupported input {dtype}"),
    }
    .unwrap()
}

pub fn run(name: &str, op: impl FnOnce(&CoreIrValue, &Value) -> CoreIrValue) {
    run_result(name, |x, spec| Ok(op(x, spec)));
}

pub fn mode() -> &'static str {
    if jax::_src::abstract_arrays::dtype_config().enable_x64 {
        "x64"
    } else {
        "x32"
    }
}

pub fn names(prefix: &str) -> impl Iterator<Item = &'static str> + '_ {
    let mut names = cases()
        .keys()
        .map(String::as_str)
        .filter(move |name| name.starts_with(prefix))
        .peekable();
    assert!(names.peek().is_some(), "missing fixtures for {prefix}");
    names
}

pub fn run_group(
    prefix: &str,
    op: impl Fn(&CoreIrValue, &Value) -> Result<CoreIrValue, jax::_src::core::CoreIrError>,
) {
    for name in names(prefix) {
        eprintln!("{name}");
        run_result(name, &op);
    }
}

pub fn run_result(
    name: &str,
    op: impl FnOnce(&CoreIrValue, &Value) -> Result<CoreIrValue, jax::_src::core::CoreIrError>,
) {
    let spec = case(name);
    let result = op(&operand(spec, "x"), spec);
    if spec.get("error").is_some() {
        return check_error(spec, result.unwrap_err());
    }
    check_result(name, result.unwrap());
}

pub fn check_error(spec: &Value, err: jax::_src::core::CoreIrError) {
    let error = &spec["error"];
    assert_eq!(
        format!("{:?}", err.source_class().unwrap()),
        error["class"],
        "{err}"
    );
    assert_eq!(err.to_string(), error["message"]);
}

pub fn check_result(name: &str, value: CoreIrValue) {
    let spec = case(name);
    let actual = jax::Array::from_core(value.clone()).unwrap();
    macro_rules! exact {
        ($t:ty) => {{
            let y = actual.to_host::<$t>().unwrap();
            assert_eq!(serde_json::json!(y.shape()), spec["output"]["shape"]);
            assert_eq!(
                serde_json::json!(y.as_slice().unwrap()),
                spec["output"]["values"]
            );
            return;
        }};
    }
    let y = match spec["output"]["dtype"].as_str().unwrap() {
        "bfloat16" => {
            assert_eq!(actual.dtype(), jax::dtypes::DType::Bfloat16);
            jax::Array::from_core(
                jax::_src::lax::lax::convert_element_type(&value, jax::dtypes::DType::Float32)
                    .unwrap(),
            )
            .unwrap()
            .to_host::<f32>()
            .unwrap()
            .mapv(f64::from)
        }
        "float32" => actual.to_host::<f32>().unwrap().mapv(f64::from),
        "float64" => actual.to_host::<f64>().unwrap(),
        dtype @ ("complex64" | "complex128") => {
            let y = if dtype == "complex64" {
                actual
                    .to_host::<num_complex::Complex32>()
                    .unwrap()
                    .mapv(|v| num_complex::Complex64::new(v.re.into(), v.im.into()))
            } else {
                actual.to_host::<num_complex::Complex64>().unwrap()
            };
            let gold: Vec<(f64, f64)> =
                serde_json::from_value(spec["output"]["values"].clone()).unwrap();
            assert_eq!(serde_json::json!(y.shape()), spec["output"]["shape"]);
            assert_eq!(y.len(), gold.len());
            let Some(epsilon) = spec["atol"].as_f64() else {
                assert!(
                    y.iter().map(|z| (z.re, z.im)).eq(gold),
                    "{name}: complex values differ"
                );
                return;
            };
            absmax::check_errors(y.iter().zip(gold).map(|(z, (re, im))| {
                let error = (z.re - re).hypot(z.im - im);
                if !error.is_finite() {
                    return Err(format!("{name}: {z} != ({re}, {im})"));
                }
                Ok((error, epsilon))
            }))
            .unwrap();
            return;
        }
        "bool" => exact!(bool),
        "int8" => exact!(i8),
        "int16" => exact!(i16),
        "int32" => exact!(i32),
        "int64" => exact!(i64),
        "uint8" => exact!(u8),
        "uint16" => exact!(u16),
        "uint32" => exact!(u32),
        dtype => panic!("{name}: unsupported output {dtype}"),
    };
    check(spec, y.as_slice().unwrap(), y.shape());
}
