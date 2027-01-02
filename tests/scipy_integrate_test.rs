#[path = "common/numeric.rs"]
mod numeric;
use jax::scipy::integrate::{simpson_uniform, trapezoid};
use numeric::{case, check, input, operand, run_result};

#[test]
fn trapezoid_regular_and_irregular_grids() {
    for name in [
        "trap_regular",
        "trap_irregular",
        "trap_rows",
        "trap_columns",
        "trap_full_rank",
        "trap_spacing",
        "trap_singleton",
        "trap_invalid",
    ] {
        run_result(name, |y, s| {
            let x = s["inputs"].get("grid").map(|_| operand(s, "grid"));
            trapezoid(
                y,
                x.as_ref(),
                s["dx"].as_f64().unwrap(),
                s["axis"].as_i64().unwrap() as isize,
            )
        });
    }
}

#[test]
fn simpson_uniform_exact_for_quadratic() {
    for name in ["simpson", "simpson_one", "simpson_two", "simpson_empty"] {
        let s = case(name);
        let y = input(s, "x");
        let result = simpson_uniform(y.as_slice().unwrap(), s["dx"].as_f64().unwrap());
        if y.is_empty() {
            assert!(result.is_err());
        } else {
            check(s, &[result.unwrap()], &[]);
        }
    }
}
