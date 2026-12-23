//! Port checks for `jax/_src/pallas/mosaic_gpu/torch.py` validation helpers.

use jax::_src::core::{CoreIrError, SourceError};
use jax::_src::pallas::mosaic_gpu::torch::{
    ReturnOperand, TorchOp, compile_fn_boundary, find_mgpu_call, mlir_to_torch_dtype_name,
    strip_torch_dtype_prefix, validate_single_main_func,
};

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

#[test]
fn dtype_names_and_main_validation() {
    assert_eq!(mlir_to_torch_dtype_name("f32").unwrap(), "float32");
    assert_eq!(mlir_to_torch_dtype_name("f16").unwrap(), "float16");
    assert_eq!(mlir_to_torch_dtype_name("bf16").unwrap(), "bfloat16");
    assert_eq!(mlir_to_torch_dtype_name("i32").unwrap(), "int32");
    assert_eq!(mlir_to_torch_dtype_name("si8").unwrap(), "int8");
    assert_eq!(mlir_to_torch_dtype_name("ui16").unwrap(), "uint16");
    assert!(source_error(mlir_to_torch_dtype_name("f64").unwrap_err())
        .message()
        .contains("Unsupported MLIR type: f64"));
    assert_eq!(strip_torch_dtype_prefix("torch.float32"), "float32");
    assert_eq!(strip_torch_dtype_prefix("int8"), "int8");

    assert!(validate_single_main_func(1).is_ok());
    assert!(source_error(validate_single_main_func(0).unwrap_err())
        .message()
        .contains("Expected a single function in the kernel module"));
    assert!(validate_single_main_func(2).is_err());
}

#[test]
fn valid_module_yields_the_output_plan() {
    let ops = vec![
        TorchOp::AllocateBuffer,
        TorchOp::MosaicGpuCall { num_results: 2 },
        TorchOp::Constant {
            label: "constant".to_owned(),
            shaped: false,
            splat: true,
            i32: true,
        },
        TorchOp::BroadcastInDim {
            has_dimensions: false,
        },
        TorchOp::Return {
            operands: vec![
                ReturnOperand::KernelResult(1),
                ReturnOperand::KernelResult(0),
            ],
        },
    ];
    let plan = find_mgpu_call(&ops).unwrap();
    assert_eq!(plan.num_results, 2);
    assert_eq!(plan.output_indices, vec![1, 0]);
}

#[test]
fn module_errors_match_the_source() {
    let call = TorchOp::MosaicGpuCall { num_results: 1 };
    let ret = TorchOp::Return {
        operands: vec![ReturnOperand::KernelResult(0)],
    };

    assert!(source_error(find_mgpu_call(&[call.clone(), call.clone()]).unwrap_err())
        .message()
        .contains("Multiple Mosaic GPU kernels found in the module"));
    assert!(source_error(find_mgpu_call(&[ret.clone()]).unwrap_err())
        .message()
        .contains("No Mosaic GPU call found in the module"));
    assert!(source_error(find_mgpu_call(&[call.clone(), ret.clone(), ret.clone()]).unwrap_err())
        .message()
        .contains("Multiple return ops found in the module"));
    assert!(source_error(find_mgpu_call(&[
        call.clone(),
        TorchOp::Return {
            operands: vec![ReturnOperand::Other],
        },
    ])
    .unwrap_err())
    .message()
    .contains("The function can only return kernel results"));
    assert!(source_error(find_mgpu_call(&[
        call.clone(),
        TorchOp::Return {
            operands: vec![ReturnOperand::KernelResult(1)],
        },
    ])
    .unwrap_err())
    .message()
    .contains("The function can only return kernel results"));

    let constant = |shaped, splat, i32| TorchOp::Constant {
        label: "constant".to_owned(),
        shaped,
        splat,
        i32,
    };
    assert!(source_error(find_mgpu_call(&[call.clone(), constant(true, true, true)]).unwrap_err())
        .message()
        .contains("Only scalar constants are supported, got constant"));
    assert!(source_error(find_mgpu_call(&[call.clone(), constant(false, false, true)]).unwrap_err())
        .message()
        .contains("Only splat constants are supported, got constant"));
    assert!(source_error(find_mgpu_call(&[call.clone(), constant(false, true, false)]).unwrap_err())
        .message()
        .contains("Only i32 constants are supported, got constant"));

    assert!(source_error(find_mgpu_call(&[
        call.clone(),
        TorchOp::BroadcastInDim {
            has_dimensions: true,
        },
    ])
    .unwrap_err())
    .message()
    .contains("Only scalar broadcasts are supported"));
    assert!(source_error(find_mgpu_call(&[call.clone(), TorchOp::Other("xla.call".to_owned())]).unwrap_err())
        .message()
        .contains("Unsupported operation found in the kernel module: xla.call"));

    assert!(source_error(find_mgpu_call(&[call]).unwrap_err())
        .message()
        .contains("No return op found in the module"));

    assert!(source_error(compile_fn_boundary())
        .message()
        .contains("Can't compile for PyTorch: import torch failed"));
}
