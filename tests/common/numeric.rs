use ndarray::{ArrayD, IxDyn};
use serde_json::Value;

pub fn case(name: &str) -> Value {
    let root: Value =
        serde_json::from_str(include_str!("../fixtures/jax_goldens_v1.json")).unwrap();
    root["numeric"]
        .get(name)
        .expect("missing numerical fixture")
        .clone()
}

pub fn input(spec: &Value, index: usize) -> ArrayD<f64> {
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
    if let Some(tol) = spec["atol"].as_f64() {
        for (a, b) in actual.iter().zip(values) {
            assert!((a - b).abs() < tol, "{a} != {b}");
        }
    } else {
        assert_eq!(actual, values);
    }
}
