//! Ordering, membership and unique metadata from JAX 0.12.1.
#[path = "common/numeric.rs"]
mod numeric;
use jax::{
    _src::numpy::{setops as set, sorting as sort, window_functions as w},
    Array,
};
use numeric::{case, check, check_error, check_result, mode, names, operand, run_group, run_result};
use std::collections::HashMap;

#[test]
fn complex_partition_errors() {
    for (name, op) in [
        ("complex_partition", sort::partition as fn(&_, _, _) -> _),
        ("complex_argpartition", sort::argpartition),
    ] {
        run_result(name, |x, s| {
            op(
                x,
                s["kth"].as_i64().unwrap() as isize,
                s["axis"].as_i64().unwrap() as isize,
            )
        });
    }
}

#[test]
fn unique_metadata() {
    let prefix = format!("unique_{}_", mode());
    for name in names(&prefix) {
        let s = case(name);
        let flag = |key: &str| s[key].as_bool().unwrap();
        let fill = s["inputs"].get("fill").map(|_| operand(s, "fill"));
        let result = set::unique(
            &operand(s, "x"),
            flag("return_index"),
            flag("return_inverse"),
            flag("return_counts"),
            s["axis"].as_i64().map(|v| v as isize),
            flag("equal_nan"),
            s["size"].as_u64().map(|v| v as usize),
            fill.as_ref(),
        );
        if s.get("error").is_some() {
            check_error(s, result.err().expect(name));
            continue;
        }
        let out = result.unwrap();
        check_result(name, out.values);
        for (key, attr, value) in [
            ("return_index", "indices", out.indices),
            ("return_inverse", "inverse", out.inverse),
            ("return_counts", "counts", out.counts),
        ] {
            if flag(key) {
                check_result(&format!("{attr}_{name}"), value.unwrap());
            } else {
                assert!(value.is_none(), "{name}: unexpected {attr}");
            }
        }
    }
}

#[test]
fn set_operations() {
    run_group("membership_", |x, s| {
        set::isin(x, &operand(s, "y"), s["invert"].as_bool().unwrap())
    });
    for (name, op) in [
        ("complex_intersect1d", set::intersect1d as fn(&_, &_) -> _),
        ("complex_setdiff1d", set::setdiff1d),
        ("complex_setxor1d", set::setxor1d),
        ("mixed_setdiff", set::setdiff1d),
    ] {
        run_result(name, |x, s| op(x, &operand(s, "y")));
    }
}

#[test]
fn symmetric_windows() {
    let prefix = format!("window_{}_", mode());
    let centers: HashMap<_, _> = names(&prefix)
        .map(case)
        .filter(|s| s["length"] == 1)
        .map(|s| {
            (
                s["op"].as_str().unwrap(),
                s["output"]["values"][0].as_f64().unwrap(),
            )
        })
        .collect();
    for name in names(&prefix) {
        let s = case(name);
        let n = s["length"].as_i64().unwrap() as isize;
        let op = s["op"].as_str().unwrap();
        let out = match op {
            "hamming" => w::hamming(n),
            "hanning" => w::hanning(n),
            "blackman" => w::blackman(n),
            "bartlett" => w::bartlett(n),
            "kaiser" => w::kaiser(n, s["beta"].as_f64().unwrap()),
            other => panic!("{name}: unexpected window {other}"),
        }
        .unwrap();
        let actual = Array::from_core(out).unwrap();
        let v = match s["output"]["dtype"].as_str().unwrap() {
            "float32" => actual.to_host::<f32>().unwrap().mapv(f64::from),
            "float64" => actual.to_host::<f64>().unwrap(),
            other => panic!("{name}: unexpected dtype {other}"),
        };
        let slice = v.as_slice().unwrap();
        check(s, slice, v.shape());
        assert!(slice.iter().eq(slice.iter().rev()), "{name}: not symmetric");
        if slice.len() % 2 == 1 {
            let center = centers
                .get(op)
                .unwrap_or_else(|| panic!("{name}: missing singleton for {op}"));
            assert!(
                (slice[slice.len() / 2] - center).abs() < s["atol"].as_f64().unwrap(),
                "{name}"
            );
        }
    }
}
