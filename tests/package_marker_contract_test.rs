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
    assert_eq!(
        jax::_src::pallas::mosaic::interpret::thread_map::TOP_LEVEL_TOKEN_VALUE,
        42
    );
    assert!(jax::_src::pallas::mosaic_gpu::interpret::gpu_callbacks::is_gmem_memory_space(
        Some("gmem")
    ));
    let _ = jax::_src::scipy::cluster::vq::vq::<jax::Array, jax::Array>;
    assert!(std::mem::size_of::<jax::_src::scipy::optimize::minimize::BfgsOptions>() > 0);
    let _ = jax::_src::scipy::sparse::linalg::cg::<jax::Array, jax::Array>;
    assert!(std::mem::size_of::<jax::_src::scipy::spatial::transform::Rotation>() > 0);
    assert!(std::mem::size_of::<jax::_src::lib::mlir::ir::MlirModule>() > 0);
    assert_eq!(
        jax::experimental::mosaic::gpu::examples::flash_attention::EXAMPLE_NAME,
        "flash_attention"
    );
    assert_eq!(jax::extend::mlir::dialects::arith::DIALECT_NAMESPACE, "arith");
    assert!(std::mem::size_of::<jax::scipy::spatial::transform::Rotation>() > 0);
    let _ = jax::scipy::cluster::vq::vq::<jax::Array, jax::Array>;
    let _ = jax::scipy::sparse::linalg::cg::<jax::Array, jax::Array>;
}
