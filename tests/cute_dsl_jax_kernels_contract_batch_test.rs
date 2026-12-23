use jax::_src::cute_dsl_jax_kernels::{
    elementwise_add_kernel, launch_elementwise_add, launch_fused_bias_relu, launch_gemm,
    launch_relu, launch_saxpy, launch_vector_add, split_keys, CuteDslError, CuteTensor,
    ErrorKind, KernelKind, ScalarArgument, SplitKey,
};
use jax::_src::dtypes::DType;

fn tensor(shape: impl Into<Vec<usize>>) -> CuteTensor {
    CuteTensor::new(shape, DType::Float32)
}

#[test]
fn vector_and_saxpy_launch_descriptors_preserve_source_grid_shapes() {
    let a = tensor(vec![1, 128, 4]);
    let b = tensor(vec![1, 128, 4]);
    let c = tensor(vec![1, 128, 4]);
    let vector = launch_vector_add(7, &a, &b, &c).unwrap();
    assert_eq!(vector.kernel.kind, KernelKind::VectorAdd);
    assert_eq!(vector.stream, 7);
    assert_eq!(vector.grid, [4, 1, 1]);
    assert_eq!(vector.block, [128, 1, 1]);

    let saxpy = launch_saxpy(8, &a, &b, &c, 2.5).unwrap();
    assert_eq!(saxpy.kernel.kind, KernelKind::Saxpy);
    assert_eq!(saxpy.kernel.scalars, vec![ScalarArgument::Float { name: "alpha", value: 2.5 }]);
}

#[test]
fn relu_fused_relu_and_elementwise_launches_preserve_static_parameters() {
    let x = tensor(vec![513]);
    let out = tensor(vec![513]);
    let relu = launch_relu(1, &x, &out, 513).unwrap();
    assert_eq!(relu.grid, [3, 1, 1]);
    assert_eq!(relu.block, [256, 1, 1]);

    let bias = tensor(vec![64]);
    let fused = launch_fused_bias_relu(2, &tensor(vec![1024]), &bias, &tensor(vec![1024]), 1024, 64).unwrap();
    assert_eq!(fused.kernel.kind, KernelKind::FusedBiasRelu);
    assert_eq!(fused.grid, [4, 1, 1]);

    let a = tensor(vec![16, 256]);
    let descriptor = launch_elementwise_add(3, &a, &a, &a).unwrap();
    assert_eq!(descriptor.kernel.kind, KernelKind::ElementwiseAdd);
    assert_eq!(descriptor.grid, [16, 1, 1]);
    assert_eq!(descriptor.block, [256, 1, 1]);
}

#[test]
fn gemm_descriptor_keeps_tile_and_grid_parameters_without_gpu_execution() {
    let a = tensor(vec![128 * 64]);
    let b = tensor(vec![64 * 65]);
    let d = tensor(vec![128 * 65]);
    let descriptor = launch_gemm(4, &a, &b, &d, 128, 65, 64).unwrap();
    assert_eq!(descriptor.kernel.kind, KernelKind::Gemm);
    assert_eq!(descriptor.grid, [2, 2, 1]);
    assert_eq!(descriptor.block, [256, 1, 1]);
    assert!(descriptor.kernel.scalars.contains(&ScalarArgument::Int { name: "BLOCK_M", value: 64 }));
    assert!(descriptor.kernel.scalars.contains(&ScalarArgument::Int { name: "BLOCK_N", value: 64 }));
}

#[test]
fn shape_validation_and_split_key_contracts_are_explicit() {
    let a = tensor(vec![1, 4, 2]);
    let b = tensor(vec![1, 4, 3]);
    let c = tensor(vec![1, 4, 2]);
    let error = launch_vector_add(0, &a, &b, &c).unwrap_err();
    assert_eq!(error.kind, ErrorKind::ValueError);

    let a = tensor(vec![2, 3]);
    let error = elementwise_add_kernel(&a, &tensor(vec![2, 3]), &tensor(vec![3, 2])).unwrap_err();
    assert!(matches!(error, CuteDslError { kind: ErrorKind::ValueError, .. }));

    assert_eq!(split_keys(9).take(2).collect::<Vec<_>>(), vec![SplitKey { seed: 9, index: 0 }, SplitKey { seed: 9, index: 1 }]);
}
