//! Port of `jax/tests/lax_numpy_ufuncs_test.py`.

#[path = "common/numeric.rs"]
mod numeric;
use jax::_src::numpy::ufuncs::{hypot, isinf, isnan, logaddexp, positive};
use numeric::run;
use numeric::{operand, run_result};

#[test]
fn ufuncs_logaddexp_positive_isnan_isinf() {
    run("logaddexp", |x, _| logaddexp(x, x).unwrap());
    run("positive", |x, _| positive(x).unwrap());
    run("isnan", |x, _| isnan(x).unwrap());
    run("isinf", |x, _| isinf(x).unwrap());
}

#[test]
fn hypot_contract_is_stable_and_rejects_complex_inputs() {
    for name in ["hypot", "hypot_complex"] {
        run_result(name, |x, s| hypot(x, &operand(s, "y")));
    }
}
