//! Package-marker contracts for empty upstream `__init__.py` modules.

#[test]
fn src_package_markers_keep_rust_facades() {
    assert_eq!(
        jax::_src::export::serialization::EXPORT_MAGIC,
        b"JXER"
    );
    assert_eq!(jax::_src::image::scale::resize_nearest_1d(&[1.0, 2.0], 3), vec![1.0, 2.0, 2.0]);
    assert_eq!(jax::_src::nn::initializers::zeros(2), vec![0.0, 0.0]);
    assert_eq!(jax::_src::ops::special::sigmoid(0.0), 0.5);
    let _: jax::_src::thunky::thunky::ThunkOptions = Default::default();
    assert!(!jax::_src::tpu::TPU_RUNTIME_PRESENT);
    assert_eq!(
        jax::_src::cudnn::fusion::CUDNN_FUSION_PRIMITIVE_NAME,
        "cudnn_fusion"
    );
    let _: fn(f64, f64) -> f64 = jax::_src::third_party::scipy::special::xlogy_f64;
}
