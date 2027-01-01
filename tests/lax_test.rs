#[path = "common/numeric.rs"]
mod numeric;
use numeric::run;
use jax::numpy::lax_numpy::{broadcast_to, transpose};

#[test]
fn lax_transpose_and_broadcast_to_match_reference() {
    run("transpose", |x, _| transpose(x, None).unwrap());
    run("broadcast_to", |x, spec| {
        let shape: Vec<usize> = serde_json::from_value(spec["shape"].clone()).unwrap();
        broadcast_to(x, &shape).unwrap()
    });
}
