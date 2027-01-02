#[path = "common/numeric.rs"]
mod numeric;

use jax::scipy::stats::core;
use numeric::{check_result, mode, run_group};
use serde_json::{Value, from_value};

fn axis(s: &Value) -> Option<isize> {
    from_value(s["axis"].clone()).unwrap()
}

#[test]
fn rankdata_matches_docstrings_and_methods() {
    run_group(&format!("stats_rankdata_{}_", mode()), |x, s| {
        core::rankdata(x, s["method"].as_str().unwrap(), axis(s))
    });
}

#[test]
fn mode_and_sem_match_reference_values() {
    run_group(&format!("stats_mode_{}_", mode()), |x, s| {
        let out = core::mode(
            x,
            axis(s),
            s["nan_policy"].as_str().unwrap(),
            s["keepdims"].as_bool().unwrap(),
        )?;
        check_result(s["count"].as_str().unwrap(), out.count);
        Ok(out.mode)
    });
    run_group("stats_sem_", |x, s| {
        core::sem(
            x,
            axis(s),
            s["ddof"].as_f64().unwrap(),
            s["nan_policy"].as_str().unwrap(),
            s["keepdims"].as_bool().unwrap(),
        )
    });
}
