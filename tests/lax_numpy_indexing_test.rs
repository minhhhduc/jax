//! Port of `jax/tests/lax_numpy_indexing_test.py`.

#[path = "common/numeric.rs"]
mod numeric;
use jax::_src::numpy::indexing::{put_along_axis, roll};
use numeric::run;
use numeric::{operand, run_result};

#[test]
fn roll_shifts_elements_cyclically() {
    run("roll", |x, s| {
        let dims = |k: &str| serde_json::from_value::<Vec<isize>>(s[k].clone()).unwrap();
        roll(x, &dims("shift"), Some(&dims("axis"))).unwrap()
    });
}

#[test]
fn put_along_axis_contract_rejects_non_integer_indices_and_empty_values() {
    for name in ["put_float", "put_empty"] {
        run_result(name, |x, s| {
            put_along_axis(
                x,
                &operand(s, "indices"),
                &operand(s, "values"),
                s["axis"].as_i64().unwrap() as isize,
            )
        });
    }
}
