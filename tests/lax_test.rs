#[path = "common/numeric.rs"]
mod numeric;
use jax::{Array, numpy};
use numeric::{case, check, input};

#[test]
fn lax_transpose_and_broadcast_to_match_reference() {
    for name in ["transpose", "broadcast_to"] {
        let spec = case(name);
        let x = numpy::asarray(input(&spec, "x")).unwrap();
        let result = if name == "transpose" {
            numpy::lax_numpy::transpose(&x, None)
        } else {
            let shape: Vec<usize> = serde_json::from_value(spec["shape"].clone()).unwrap();
            numpy::lax_numpy::broadcast_to(&x, &shape)
        }
        .unwrap();
        let y = Array::from_core(result).unwrap().to_host::<f64>().unwrap();
        check(&spec, y.as_slice().unwrap(), y.shape());
    }
}
