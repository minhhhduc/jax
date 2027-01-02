//! Array creation, spacing and update contracts from JAX 0.12.1.
//!
//! Goldens come from `tools/generate_jax_goldens.py::_creation_index_cases`.
#[path = "common/numeric.rs"]
mod numeric;
use jax::{
    _src::{
        core::{CoreIrError, CoreIrValue},
        dtypes::DType,
        numpy::{array_creation as create, indexing as ix},
    },
    Array,
};
use numeric::{case, check_result, dims, names, operand, run_group};
use serde_json::Value;

/// `zeros`/`ones`/`identity` return exactly the dtype they were asked for, so the
/// recorded dtype is also the argument to pass.
fn dtype(s: &Value) -> DType {
    DType::parse(s["dtype"].as_str().unwrap()).unwrap()
}

/// Explicit dtype overrides are recorded with the call that requested them, never
/// read back from the golden output.
fn dtype_override(s: &Value) -> Option<DType> {
    s.get("dtype_override")
        .map(|name| DType::parse(name.as_str().unwrap()).unwrap())
}

/// `linspace`/`logspace`/`geomspace` default to float32 when nothing is requested.
fn spacing_dtype(s: &Value) -> DType {
    dtype_override(s).unwrap_or(DType::Float32)
}

/// `empty` leaves buffer contents backend-defined in JAX 0.12.1, so the recorded
/// shape and dtype are its whole observable contract.
#[track_caller]
fn check_meta(name: &str, value: CoreIrValue) {
    let s = case(name);
    let actual = Array::from_core(value).unwrap();
    assert_eq!(
        s["dtype"].as_str().unwrap(),
        actual.dtype().name(),
        "{name}"
    );
    assert_eq!(
        s["output"]["shape"],
        serde_json::json!(actual.shape()),
        "{name}"
    );
}

/// Every record under `prefix` builds its result from the recorded call options.
fn created(prefix: &str, op: impl Fn(&Value) -> Result<CoreIrValue, CoreIrError>) {
    for name in names(prefix) {
        check_result(name, op(case(name)).unwrap());
    }
}

#[test]
fn creation_fills_match_jax() {
    created("creation_zeros_", |s| {
        create::zeros(&dims(s, "shape"), dtype(s))
    });
    created("creation_ones_", |s| {
        create::ones(&dims(s, "shape"), dtype(s))
    });
}

#[test]
fn creation_empties_keep_the_recorded_shape_and_dtype() {
    for name in names("creation_zeros_") {
        let s = case(name);
        let (shape, kind) = (dims(s, "shape"), dtype(s));
        check_meta(name, create::empty(&shape, kind).unwrap());
        let source = create::zeros(&shape, kind).unwrap();
        check_meta(name, create::empty_like(&source, None).unwrap());
    }
}

#[test]
fn creation_like_helpers_follow_the_prototype() {
    run_group("creation_like_zeros_", |x, s| {
        create::zeros_like(x, dtype_override(s))
    });
    run_group("creation_like_ones_", |x, s| {
        create::ones_like(x, dtype_override(s))
    });
    run_group("creation_like_full_", |x, s| {
        create::full_like(x, s["fill"].as_f64().unwrap() as f32)
    });
}

#[test]
fn creation_identity_matches_jax() {
    created("creation_identity_", |s| {
        create::identity(s["n"].as_u64().unwrap() as usize, dtype(s))
    });
}

#[test]
fn creation_arange_matches_jax() {
    created("creation_arange_", |s| {
        let arg = |key: &str| s[key].as_f64().unwrap() as f32;
        create::arange(arg("start"), arg("stop"), arg("step"))
    });
}

#[test]
fn creation_linspace_matches_jax() {
    created("creation_linspace_", |s| {
        create::linspace(
            s["start"].as_f64().unwrap(),
            s["stop"].as_f64().unwrap(),
            s["num"].as_u64().unwrap() as usize,
            s["endpoint"].as_bool().unwrap(),
            spacing_dtype(s),
        )
    });
}

#[test]
fn creation_logspace_matches_jax() {
    created("creation_logspace_", |s| {
        create::logspace(
            s["start"].as_f64().unwrap(),
            s["stop"].as_f64().unwrap(),
            s["num"].as_u64().unwrap() as usize,
            s["base"].as_f64().unwrap(),
            s["endpoint"].as_bool().unwrap(),
            spacing_dtype(s),
        )
    });
}

#[test]
fn creation_geomspace_matches_jax() {
    created("creation_geomspace_", |s| {
        create::geomspace(
            s["start"].as_f64().unwrap(),
            s["stop"].as_f64().unwrap(),
            s["num"].as_u64().unwrap() as usize,
            s["endpoint"].as_bool().unwrap(),
            spacing_dtype(s),
        )
    });
}

#[test]
fn put_matches_jax() {
    run_group("update_put_", |x, s| {
        let indices: Vec<isize> = serde_json::from_value(s["indices"].clone()).unwrap();
        ix::put(
            x,
            &indices,
            &operand(s, "v"),
            s["mode"].as_str().unwrap_or_default(),
        )
    });
}

#[test]
fn place_matches_jax() {
    run_group("update_place_", |x, s| {
        ix::place(x, &operand(s, "mask"), &operand(s, "v"))
    });
}

#[test]
fn put_along_axis_matches_jax() {
    run_group("update_along_axis_", |x, s| {
        ix::put_along_axis(
            x,
            &operand(s, "indices"),
            &operand(s, "v"),
            s["axis"].as_i64().unwrap() as isize,
        )
    });
}
