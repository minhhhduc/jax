//! Port of `jax/tests/unary_ops_accuracy_test.py`.

#[path = "common/numeric.rs"]
mod numeric;
use numeric::run;
use jax::scipy::special::{bessel_i0e, bessel_i1e, ndtr, ndtri};

#[test]
fn ndtr_ndtri_roundtrip_and_bessel_zero() {
    run("ndtr_roundtrip", |x, _| ndtr(&ndtri(x).unwrap()).unwrap());
    run("bessel_i0e", |x, _| bessel_i0e(x).unwrap());
    run("bessel_i1e", |x, _| bessel_i1e(x).unwrap());
}
