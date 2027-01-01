use jax::_src::core::CoreIrValue;
use ndarray::{ArrayD, IxDyn};
use serde_json::Value;
mod absmax;

#[path = "fixture.rs"]
mod fixture;

pub fn case(name: &str) -> &'static Value {
    fixture::load_fixture()["numeric"].get(name).unwrap_or_else(|| panic!("missing fixture {name}"))
}

pub fn input(spec: &Value, index: &str) -> ArrayD<f64> {
    let x = &spec["inputs"][index];
    let shape: Vec<usize> = serde_json::from_value(x["shape"].clone()).unwrap();
    let values = serde_json::from_value(x["values"].clone()).unwrap();
    ArrayD::from_shape_vec(IxDyn(&shape), values).unwrap()
}

pub fn check(spec: &Value, actual: &[f64], shape: &[usize]) {
    let expected = &spec["output"];
    assert_eq!(expected["dtype"], spec["dtype"]);
    assert_eq!(expected["shape"], serde_json::json!(shape));
    let values: Vec<f64> = serde_json::from_value(expected["values"].clone()).unwrap();
    assert_eq!(actual.len(), values.len());
    absmax::check(actual.iter().copied().zip(values), spec["atol"].as_f64(), None).unwrap();
}

pub fn run(name: &str, op: impl FnOnce(&CoreIrValue, &Value) -> CoreIrValue) {
    let spec = case(name);
    let host = input(spec, "x");
    let x = match spec["inputs"]["x"]["dtype"].as_str().unwrap() {
        "float32" => jax::numpy::asarray(host.mapv(|v| v as f32)),
        "float64" => jax::numpy::asarray(host),
        dtype => panic!("{name}: unsupported input {dtype}"),
    }.unwrap();
    let actual = jax::Array::from_core(op(&x, spec)).unwrap();
    let y = match spec["output"]["dtype"].as_str().unwrap() {
        "float32" => actual.to_host::<f32>().unwrap().mapv(f64::from),
        "float64" => actual.to_host::<f64>().unwrap(),
        "bool" => {
            let y = actual.to_host::<bool>().unwrap();
            assert_eq!(serde_json::json!(y.shape()), spec["output"]["shape"]);
            assert_eq!(serde_json::json!(y.as_slice().unwrap()), spec["output"]["values"]);
            return;
        }
        dtype => panic!("{name}: unsupported output {dtype}"),
    };
    check(spec, y.as_slice().unwrap(), y.shape());
}
