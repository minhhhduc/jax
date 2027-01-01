#[path = "common/numeric.rs"]
mod numeric;
use jax::scipy::linalg::{expm, frobenius_norm, outer, trace_square};
use numeric::{case, check, input, run};
#[test]
fn expm_zero_is_identity_and_helpers_match() {
    run("expm", |x, _| expm(x).unwrap());
    let spec = case("trace");
    let x = input(spec, "x");
    check(
        spec,
        &[trace_square(x.as_slice().unwrap(), *x.shape().first().unwrap()).unwrap()],
        &[],
    );
    let spec = case("norm");
    check(
        spec,
        &[frobenius_norm(input(spec, "x").as_slice().unwrap())],
        &[],
    );
    let spec = case("outer");
    let (a, b) = (input(spec, "left"), input(spec, "right"));
    check(
        spec,
        &outer(a.as_slice().unwrap(), b.as_slice().unwrap()),
        &[a.len(), b.len()],
    );
}
