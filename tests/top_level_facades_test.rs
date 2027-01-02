#[path = "common/numeric.rs"]
mod numeric;

use jax::_src::lax::convolution::PaddingSpec;
use jax::custom_batching::CustomVmapOptions;
use jax::distributed::is_initialized;
use jax::dlpack::is_supported_dtype;
use jax::dtypes::DType;
use jax::ffi::FfiCallOptions;
use jax::lax::{AxisName, AxisSizes, PaddingType};
use jax::profiler::ProfileOptions;
use num_bigint::BigInt;
use numeric::{case, dims, operand, run_result};
use serde_json::from_value;

#[test]
fn top_level_facades_compile_and_reexport() {
    let _ = CustomVmapOptions::new("f", vec![]);
    let _ = is_initialized();
    assert!(is_supported_dtype(DType::Float32));
    assert_eq!(FfiCallOptions::new("op").target_name, "op");
    let _ = ProfileOptions::default();
}

#[test]
fn lax_facade_reexports_translated_module_api() {
    // `jax.lax.reduce_window_shape_tuple`
    let s = case("lax_facade_reduce_window_shape");
    let padding: Vec<(isize, isize)> = from_value(s["padding"].clone()).unwrap();
    assert_eq!(
        jax::lax::reduce_window_shape_tuple(
            &dims(s, "operand_shape"),
            &dims(s, "window_dimensions"),
            &dims(s, "window_strides"),
            &padding,
            None,
            None,
        )
        .unwrap(),
        dims(&s["output"], "values"),
    );

    // `jax.lax.padtype_to_pads`
    let s = case("lax_facade_padtype_to_pads");
    let bigints = |key: &str| dims(s, key).into_iter().map(BigInt::from).collect::<Vec<_>>();
    let expected: Vec<(BigInt, BigInt)> = from_value::<Vec<i64>>(s["output"]["values"].clone())
        .unwrap()
        .chunks_exact(2)
        .map(|pair| (BigInt::from(pair[0]), BigInt::from(pair[1])))
        .collect();
    assert_eq!(
        jax::lax::padtype_to_pads(
            &bigints("in_shape"),
            &bigints("window_shape"),
            &bigints("window_strides"),
            PaddingType::parse(s["padding"].as_str().unwrap()).unwrap(),
        )
        .unwrap(),
        expected,
    );

    // `jax.lax.psum` through the facade.
    run_result("lax_facade_psum", |x, s| {
        let axis = s["axis_name"].as_str().unwrap();
        let size = s["axis_size"].as_u64().unwrap() as usize;
        jax::lax::psum(
            x,
            &[AxisName::named(axis)],
            None,
            &AxisSizes::new().with(axis, size),
        )
    });

    // `jax.lax.conv_general_dilated_patches` through the facade.
    run_result("lax_facade_conv_patches", |x, s| {
        let kind = PaddingType::parse(s["padding"].as_str().unwrap()).unwrap();
        jax::lax::conv_general_dilated_patches(
            x,
            &dims(s, "filter_shape"),
            &dims(s, "window_strides"),
            &PaddingSpec::Type(kind),
            None,
            None,
            None,
            None,
            None,
        )
    });
}

#[test]
fn lax_facade_scaled_dot_matches_jax() {
    run_result("lax_facade_scaled_dot", |x, s| {
        jax::lax::scaled_dot(x, &operand(s, "rhs"), None, None, None, None)
    });
}
