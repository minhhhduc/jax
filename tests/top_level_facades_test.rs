use jax::custom_batching::CustomVmapOptions;
use jax::distributed::is_initialized;
use jax::dlpack::is_supported_dtype;
use jax::dtypes::DType;
use jax::ffi::FfiCallOptions;
use jax::profiler::ProfileOptions;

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
    use std::sync::Arc;

    use jax::_src::ndarray_host::NdArrayValue;
    use jax::_src::lax::convolution::PaddingSpec;
    use jax::lax::{AxisName, AxisSizes, PaddingType};

    // `jax.lax.reduce_window_shape_tuple` and `jax.lax.padtype_to_pads`.
    assert_eq!(
        jax::lax::reduce_window_shape_tuple(&[5], &[2], &[1], &[(0, 0)], None, None).unwrap(),
        vec![4]
    );
    assert_eq!(
        jax::lax::padtype_to_pads(
            &[num_bigint::BigInt::from(5)],
            &[num_bigint::BigInt::from(2)],
            &[num_bigint::BigInt::from(2)],
            PaddingType::Same,
        )
        .unwrap(),
        vec![(num_bigint::BigInt::from(0), num_bigint::BigInt::from(1))]
    );

    // `jax.lax.psum` through the facade.
    let x = Arc::new(NdArrayValue::from_vec_f32(vec![1.0, 2.0])) as jax::_src::core::CoreIrValue;
    let sizes = AxisSizes::new().with("i", 3);
    let out = jax::lax::psum(&x, &[AxisName::named("i")], None, &sizes).unwrap();
    let host = (&*out as &dyn std::any::Any)
        .downcast_ref::<NdArrayValue>()
        .expect("host array");
    assert_eq!(host.shape(), &[2]);

    // `jax.lax.conv_general_dilated_patches` and `jax.lax.scaled_dot` resolve.
    let lhs = Arc::new(
        NdArrayValue::from_vec_f32(vec![1.0, 2.0])
            .reshape(&[1, 1, 2])
            .unwrap(),
    ) as jax::_src::core::CoreIrValue;
    let patches = jax::lax::conv_general_dilated_patches(
        &lhs,
        &[1],
        &[1],
        &PaddingSpec::Type(PaddingType::Valid),
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(
        (&*patches as &dyn std::any::Any)
            .downcast_ref::<NdArrayValue>()
            .expect("host array")
            .shape(),
        &[1, 1, 2]
    );
    // Numeric execution stops at the documented bfloat16 host-storage boundary.
    let matrix = Arc::new(
        NdArrayValue::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0])
            .reshape(&[2, 2])
            .unwrap(),
    ) as jax::_src::core::CoreIrValue;
    let error = jax::lax::scaled_dot(&matrix, &matrix, None, None, None, None).unwrap_err();
    assert!(
        error.to_string().contains("bfloat16"),
        "unexpected scaled_dot error: {error}"
    );
}
