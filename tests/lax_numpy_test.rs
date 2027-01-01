//! Port of `jax/tests/lax_numpy_test.py`.

#[path = "common/numeric.rs"]
mod numeric;
use numeric::run;
use jax::_src::numpy::ufuncs::{isfinite, square};

#[test]
fn numpy_square_and_isfinite() {
    run("square", |x, _| square(x).unwrap());
    run("isfinite", |x, _| isfinite(x).unwrap());
}
