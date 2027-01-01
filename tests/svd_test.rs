#[path = "common/numeric.rs"]
mod numeric;
use jax::{Array, numpy};
use numeric::{case, check, input};

#[test]
fn svd_singular_values_match_jax() {
    let spec = case("svd");
    let a = numpy::asarray(input(&spec, "x").mapv(|v| v as f32)).unwrap();
    let (_, s, _) = jax::scipy::linalg::svd(
        &a,
        spec["full_matrices"].as_bool().unwrap(),
        spec["compute_uv"].as_bool().unwrap(),
    )
    .unwrap();
    let y = Array::from_core(s)
        .unwrap()
        .to_host::<f32>()
        .unwrap()
        .mapv(f64::from);
    check(&spec, y.as_slice().unwrap(), y.shape());
}
