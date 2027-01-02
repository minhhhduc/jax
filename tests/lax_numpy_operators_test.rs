//! Port of `jax/tests/lax_numpy_operators_test.py`.

#[path = "common/numeric.rs"]
mod numeric;
use jax::_src::numpy::lax_numpy::{concatenate, expand_dims, reshape, squeeze, stack, transpose};
use numeric::run;
use numeric::{operand, run_result};

fn axes(v: &serde_json::Value) -> Vec<isize> {
    serde_json::from_value(v.clone()).unwrap()
}

#[test]
fn reshape_expand_squeeze_concat_and_stack() {
    run("squeeze", |x, s| {
        let r = reshape(x, &axes(&s["shape"])).unwrap();
        squeeze(&r, Some(&axes(&s["axes"]))).unwrap()
    });
    run_result("expand", |x, s| {
        expand_dims(x, s["axis"].as_i64().unwrap() as isize)
    });
    run_result("concatenate", |x, s| {
        concatenate(
            &[x.clone(), operand(s, "y")],
            s["axis"].as_i64().unwrap() as isize,
        )
    });
    run_result("stack", |x, s| {
        stack(
            &[x.clone(), operand(s, "y")],
            s["axis"].as_i64().unwrap() as isize,
        )
    });
}

#[test]
fn lax_numpy_shape_contracts_reject_duplicate_axes_and_incompatible_concat() {
    run_result("transpose_duplicate", |x, s| {
        transpose(x, Some(&axes(&s["axes"])))
    });
    run_result("squeeze_duplicate", |x, s| {
        squeeze(x, Some(&axes(&s["axes"])))
    });
    run_result("concatenate_invalid", |x, s| {
        concatenate(
            &[x.clone(), operand(s, "y")],
            s["axis"].as_i64().unwrap() as isize,
        )
    });
}
