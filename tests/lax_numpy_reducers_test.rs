//! Port of `jax/tests/lax_numpy_reducers_test.py`.

#[path = "common/numeric.rs"]
mod numeric;
use numeric::run;
use jax::_src::numpy::reductions::{max, mean, min, prod, sum};

#[test]
fn reducers_compute_sum_prod_min_max_mean() {
    run("reduce_sum", |x, _| sum(x, None, false).unwrap());
    run("reduce_prod", |x, _| prod(x, None, false).unwrap());
    run("reduce_min", |x, _| min(x, None, false).unwrap());
    run("reduce_max", |x, _| max(x, None, false).unwrap());
    run("reduce_mean", |x, _| mean(x, None, false).unwrap());
}
