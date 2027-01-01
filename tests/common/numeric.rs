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
