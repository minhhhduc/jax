//! `jax/_src/numpy/{einsum,index_tricks,scalar_types,error,util}.py` contracts.
//!
//! Every expected value, shape and diagnostic comes from the JAX 0.12.1 goldens
//! in `tests/fixtures/jax_goldens_v1.json`; only `scalar_types` is pinned from
//! the source, because its aliases carry no recorded data.
#[path = "common/numeric.rs"]
mod numeric;

use jax::_src::core::CoreIrError;
use jax::_src::dtypes::DType;
use jax::_src::numpy::{
    array_constructors::array_with_shape,
    einsum::einsum,
    error::Behavior,
    index_tricks::{c_concat, r_concat, slice_range},
    scalar_types,
    util::{broadcast_shapes, canonicalize_axis, checked_shape_size, shape_size},
};
use numeric::{case, check, check_error, check_result, dims, input, mode, names};
use serde_json::Value;

/// The recorded operands of `spec`, in fixture key order.
fn operands(spec: &Value) -> Vec<ndarray::ArrayD<f64>> {
    spec["inputs"]
        .as_object()
        .unwrap()
        .keys()
        .map(|key| input(spec, key))
        .collect()
}

fn slices(arrays: &[ndarray::ArrayD<f64>]) -> Vec<&[f64]> {
    arrays
        .iter()
        .map(|array| array.as_slice().unwrap())
        .collect()
}

fn vectors(spec: &Value) -> Vec<Vec<usize>> {
    serde_json::from_value(spec["shapes"].clone()).unwrap()
}

/// `spec.inputs[key]` decoded as the float32 array the constructor consumes.
///
/// The generator records this operand with the dtype the Rust entry point takes,
/// so the values deserialize directly instead of narrowing a float64 array.
fn float32_operand(spec: &Value, key: &str) -> ndarray::ArrayD<f32> {
    let x = &spec["inputs"][key];
    assert_eq!(x["dtype"], "float32", "{key}: recorded dtype must match");
    let values: Vec<f32> = serde_json::from_value(x["values"].clone()).unwrap();
    let shape = dims(x, "shape");
    ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&shape), values).unwrap()
}

fn behavior(name: &str) -> Behavior {
    match name {
        "ignore" => Behavior::Ignore,
        "raise" => Behavior::Raise,
        other => panic!("unknown error checking behavior {other}"),
    }
}

fn behavior_name(behavior: Behavior) -> &'static str {
    match behavior {
        Behavior::Ignore => "ignore",
        Behavior::Raise => "raise",
    }
}

/// Compare a contract helper against the error the golden recorded for it.
///
/// `error_check.raise_if_error` raises `JaxValueError`, a `ValueError`; the Rust
/// contract surface has no `JaxValueError`, so the recorded subclass is compared
/// through the base class it is reported as.
fn check_contract(spec: &Value, result: Result<(), CoreIrError>) {
    let Some(recorded) = spec.get("error") else {
        return result.unwrap();
    };
    let error = result.unwrap_err();
    let class = match recorded["class"].as_str().unwrap() {
        "JaxValueError" => "ValueError",
        class => class,
    };
    assert_eq!(
        format!("{:?}", error.source_class().unwrap()),
        class,
        "{error}"
    );
    assert_eq!(error.to_string(), recorded["message"]);
}

#[test]
fn einsum_matches_goldens() {
    let prefix = format!("numpy_extras_einsum_{}_", mode());
    for name in names(&prefix) {
        let spec = case(name);
        let arrays = operands(spec);
        let operands: Vec<(&[usize], &[f64])> = arrays
            .iter()
            .map(|array| (array.shape(), array.as_slice().unwrap()))
            .collect();
        let (shape, values) = einsum(spec["subscripts"].as_str().unwrap(), &operands).unwrap();
        check(spec, &values, &shape);
    }
}

#[test]
fn einsum_rejects_empty_expression_and_operands() {
    for name in names("numpy_extras_einsum_invalid_") {
        let spec = case(name);
        let error = einsum(spec["subscripts"].as_str().unwrap(), &[]).unwrap_err();
        // Upstream reaches the rejection through `opt_einsum`, so only its class is
        // portable; the Rust helper rejects the empty operand list up front.
        assert_eq!(
            format!("{:?}", error.source_class().unwrap()),
            spec["error"]["class"],
            "{name}: {error}"
        );
    }
}

#[test]
fn index_tricks_match_goldens() {
    let spec = case("numpy_extras_r_concat");
    let arrays = operands(spec);
    let values = r_concat(&slices(&arrays));
    check(spec, &values, &[values.len()]);

    let spec = case("numpy_extras_c_concat");
    let arrays = operands(spec);
    let (values, rows, cols) = c_concat(&slices(&arrays)).unwrap();
    assert_eq!(serde_json::json!([rows, cols]), spec["output"]["shape"]);
    check(spec, &values, &[rows, cols]);

    let arrays = operands(&case("numpy_extras_c_concat_mismatch"));
    assert!(c_concat(&slices(&arrays)).is_err());
}

#[test]
fn slice_range_matches_goldens() {
    for name in [
        "numpy_extras_slice_range",
        "numpy_extras_slice_range_reverse",
    ] {
        let spec = case(name);
        let bounds: Vec<f64> = ["start", "stop", "step"]
            .map(|key| spec[key].as_f64().unwrap())
            .to_vec();
        let values = slice_range(bounds[0], bounds[1], bounds[2]).unwrap();
        check(spec, &values, &[values.len()]);
    }
    let bounds = input(case("numpy_extras_slice_bounds_invalid"), "x");
    for triple in bounds.as_slice().unwrap().chunks_exact(3) {
        assert!(
            slice_range(triple[0], triple[1], triple[2]).is_err(),
            "slice_range({triple:?}) should reject"
        );
    }
}

#[test]
fn util_shape_contracts_match_goldens() {
    let spec = case("numpy_extras_broadcast_shapes");
    let recorded = vectors(spec);
    let shapes: Vec<&[usize]> = recorded.iter().map(Vec::as_slice).collect();
    assert_eq!(
        serde_json::json!(broadcast_shapes(&shapes).unwrap()),
        spec["metadata"]
    );

    let spec = case("numpy_extras_broadcast_shapes_incompatible");
    let recorded = vectors(spec);
    let shapes: Vec<&[usize]> = recorded.iter().map(Vec::as_slice).collect();
    check_error(spec, broadcast_shapes(&shapes).unwrap_err());

    let spec = case("numpy_extras_shape_size");
    let shape = dims(spec, "shape");
    assert_eq!(
        serde_json::json!(checked_shape_size(&shape).unwrap()),
        spec["metadata"]
    );
    assert_eq!(serde_json::json!(shape_size(&shape)), spec["metadata"]);
    let overflow = dims(case("numpy_extras_shape_size_overflow"), "shape");
    assert!(checked_shape_size(&overflow).is_err());

    let spec = case("numpy_extras_canonicalize_axis");
    let axes = spec["axes"].as_array().unwrap();
    for (pair, axis) in spec["pairs"].as_array().unwrap().iter().zip(axes) {
        let (offset, ndim) = (pair[0].as_i64().unwrap() as isize, pair[1].as_u64().unwrap());
        assert_eq!(
            serde_json::json!(canonicalize_axis(offset, ndim as usize).unwrap()),
            *axis
        );
    }
    for name in [
        "numpy_extras_canonicalize_axis_low",
        "numpy_extras_canonicalize_axis_high",
    ] {
        let spec = case(name);
        let axis = spec["axis"].as_i64().unwrap() as isize;
        let ndim = spec["ndim"].as_u64().unwrap() as usize;
        assert_eq!(
            canonicalize_axis(axis, ndim).unwrap_err(),
            spec["error"]["message"].as_str().unwrap()
        );
    }
}

#[test]
fn array_constructor_matches_goldens() {
    let name = "numpy_extras_array_with_shape";
    let spec = case(name);
    let shape = dims(spec, "shape");
    let recorded = float32_operand(spec, "x");
    check_result(name, array_with_shape(recorded.view(), shape).unwrap());

    for name in [
        "numpy_extras_array_with_shape_mismatch",
        "numpy_extras_array_with_shape_overflow",
    ] {
        let spec = case(name);
        let shape = dims(spec, "shape");
        let recorded = float32_operand(spec, "x");
        assert!(array_with_shape(recorded.view(), shape).is_err(), "{name}");
    }
}

#[test]
fn numpy_scalar_type_aliases_match_source() {
    assert_eq!(scalar_types::FLOAT32, DType::Float32);
    assert_eq!(scalar_types::BFLOAT16, DType::Bfloat16);
    assert_eq!(scalar_types::COMPLEX128, DType::Complex128);
    assert_eq!(scalar_types::SINGLE, DType::Float32);
    assert_eq!(scalar_types::DOUBLE, DType::Float64);
    assert_eq!(scalar_types::CSINGLE, DType::Complex64);
    assert_eq!(scalar_types::CDOUBLE, DType::Complex128);
    assert_eq!(scalar_types::INT_, DType::Int64);
    assert_eq!(scalar_types::UINT, DType::Uint64);
    assert_eq!(scalar_types::FLOAT_, DType::Float64);
    assert_eq!(scalar_types::COMPLEX_, DType::Complex128);
    assert_eq!(scalar_types::INT2, DType::Int2);
    assert_eq!(scalar_types::INT4, DType::Int4);
    assert_eq!(scalar_types::UINT2, DType::Uint2);
    assert_eq!(scalar_types::UINT4, DType::Uint4);
    assert_eq!(scalar_types::FLOAT4_E2M1FN, DType::Float4E2M1Fn);
    assert_eq!(scalar_types::FLOAT6_E2M3FN, DType::Float6E2M3Fn);
    assert_eq!(scalar_types::FLOAT6_E3M2FN, DType::Float6E3M2Fn);
    assert_eq!(scalar_types::FLOAT8_E3M4, DType::Float8E3M4);
    assert_eq!(scalar_types::FLOAT8_E4M3FNUZ, DType::Float8E4M3Fnuz);
    assert_eq!(scalar_types::FLOAT8_E5M2FNUZ, DType::Float8E5M2Fnuz);
    assert_eq!(scalar_types::FLOAT8_E5M3FNU, DType::Float8E5M3Fnu);
    assert_eq!(scalar_types::FLOAT8_E8M0FNU, DType::Float8E8M0Fnu);
    assert_eq!(scalar_types::BCOMPLEX32, DType::Bcomplex32);
    assert_eq!(scalar_types::COMPLEX32, DType::Complex32);
}

#[test]
fn error_settings_match_goldens() {
    use jax::_src::numpy::error::ErrorCheckingSettings;

    for name in names("numpy_extras_error_settings_") {
        let spec = case(name);
        let settings = &spec["settings"];
        let field = |key: &str| settings[key].as_str().map(behavior);
        let resolved = ErrorCheckingSettings::resolve(
            field("all"),
            field("nan"),
            field("divide"),
            field("oob"),
        );
        for (key, actual) in [
            ("nan", resolved.nan),
            ("divide", resolved.divide),
            ("oob", resolved.oob),
        ] {
            assert_eq!(
                serde_json::json!(actual.map(behavior_name)),
                spec["resolved"][key],
                "{name}: {key}"
            );
        }
    }
}

#[test]
fn error_checking_contracts_match_goldens() {
    use jax::_src::numpy::error::{
        check_divide_by_zero_slice, check_nan_slice, check_precondition_oob_gather,
    };

    for name in names("numpy_extras_check_nan_") {
        let spec = case(name);
        let values = input(spec, "x");
        check_contract(
            spec,
            check_nan_slice(
                values.as_slice().unwrap(),
                behavior(spec["behavior"].as_str().unwrap()),
            ),
        );
    }
    for name in names("numpy_extras_check_divide_") {
        let spec = case(name);
        let values = input(spec, "x");
        check_contract(
            spec,
            check_divide_by_zero_slice(
                values.as_slice().unwrap(),
                behavior(spec["behavior"].as_str().unwrap()),
            ),
        );
    }
    for name in names("numpy_extras_check_oob_") {
        let spec = case(name);
        let shape: Vec<i64> = serde_json::from_value(spec["shape"].clone()).unwrap();
        let indices: Vec<i64> =
            serde_json::from_value(spec["inputs"]["indices"]["values"].clone()).unwrap();
        check_contract(
            spec,
            check_precondition_oob_gather(
                &shape,
                &indices,
                behavior(spec["behavior"].as_str().unwrap()),
            ),
        );
    }
}

#[test]
fn rank_promotion_error_matches_goldens() {
    use jax::_src::numpy::util::rank_promotion_error;

    let spec = case("numpy_extras_rank_promotion");
    let shapes = vectors(spec);
    let shapes: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    let error = rank_promotion_error(spec["fun_name"].as_str().unwrap(), &shapes);
    check_contract(spec, Err(error));
}

#[test]
fn ref_arg_error_matches_goldens() {
    use jax::_src::numpy::util::ref_arg_error;

    for name in names("numpy_extras_ref_arg_") {
        let spec = case(name);
        let error = ref_arg_error(
            spec["fun_name"].as_str().unwrap(),
            spec["ref_type"].as_str().unwrap(),
            spec["pos"].as_u64().map(|pos| pos as usize),
        );
        check_contract(spec, Err(error));
    }
}

#[test]
fn float0_diagnostic_matches_goldens() {
    use jax::_src::numpy::util::check_no_float0s;

    for name in names("numpy_extras_check_float0_") {
        let spec = case(name);
        let dtypes: Vec<DType> = spec["dtypes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|dtype| DType::parse(dtype.as_str().unwrap()).unwrap())
            .collect();
        let result = check_no_float0s(spec["fun_name"].as_str().unwrap(), &dtypes);
        check_contract(spec, result);
    }
}
