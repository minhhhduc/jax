#[path = "common/numeric.rs"]
mod numeric;
use jax::numpy;
use numeric::{case, check_error, mode, operand, run_group};
use serde_json::{Value, from_value};

fn axis(s: &Value) -> Option<isize> {
    from_value(s["axis"].clone()).unwrap()
}

#[test]
fn sorting() {
    for (group, op) in [
        ("sort_", numpy::sort as fn(&_, _, _, _) -> _),
        (format!("argsort_{}_", mode()).as_str(), numpy::argsort),
    ] {
        run_group(group, |x, s| {
            op(
                x,
                axis(s),
                s["stable"].as_bool().unwrap(),
                s["descending"].as_bool().unwrap(),
            )
        });
    }
}

#[test]
fn lexsort() {
    let sort = |s: &Value| {
        let keys: Vec<_> = ["x", "y"]
            .into_iter()
            .filter(|k| s["inputs"].get(*k).is_some())
            .map(|k| operand(s, k))
            .collect();
        numpy::lexsort(
            &keys,
            axis(s).unwrap(),
            from_value(s["batch_size"].clone()).unwrap(),
        )
    };
    run_group(&format!("lexsort_{}_", mode()), |_, s| sort(s));
    for name in ["lexsort_empty", "lexsort_shapes", "lexsort_zero"] {
        let s = case(name);
        check_error(s, sort(s).unwrap_err());
    }
}

#[test]
fn searchsorted() {
    run_group("searchsorted_", |x, s| {
        let sorter = s["inputs"].get("sorter").map(|_| operand(s, "sorter"));
        numpy::searchsorted(
            x,
            &operand(s, "query"),
            s["side"].as_str().unwrap(),
            sorter.as_ref(),
        )
    });
}

#[test]
fn take_along_axis() {
    run_group("take_along_", |x, s| {
        let fill = s["inputs"].get("fill").map(|_| operand(s, "fill"));
        numpy::take_along_axis(
            x,
            &operand(s, "indices"),
            axis(s),
            s["wrap_negative_indices"].as_bool().unwrap(),
            s["mode"].as_str().unwrap(),
            fill.as_ref(),
        )
    });
}
