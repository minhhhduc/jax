use jax::_src::core::{CoreIrError, SourceError};
use jax::_src::dtypes::DType;
use jax::experimental::mosaic::gpu::{
    Barrier, KernelArgument, LayoutKind, LoweringSemantics, PtxValueType, Rounding, TMEMLayout,
    Tiling, WGSplatFragLayout, get_contiguous_strides, ptx_constraint, validate_debug_print,
    validate_kernel_arguments,
};

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected source error, got {other:?}"),
    }
}

#[test]
fn mosaic_gpu_public_exports_and_kernel_argument_contract() {
    assert_eq!(LoweringSemantics::Lane as u8, 0);
    assert_eq!(Rounding::Up as u8, 0);
    assert_eq!(LayoutKind::Wgmma as u8, 0);
    assert_eq!(
        Tiling::new(vec![vec![8, 8]]).unwrap().tiles,
        vec![vec![8, 8]]
    );
    assert_eq!(WGSplatFragLayout { shape: vec![8, 8] }.shape, vec![8, 8]);
    assert!(matches!(Barrier::new(1, 1, false), Ok(Barrier { .. })));
    assert!(std::mem::size_of::<TMEMLayout>() > 0);

    let expected = [KernelArgument::new(vec![2, 3], DType::Float32)];
    assert!(validate_kernel_arguments("(arg0,)", "(arg0,)", &expected, &expected).is_ok());
    let wrong_shape = [KernelArgument::new(vec![3, 2], DType::Float32)];
    assert!(
        source_error(
            validate_kernel_arguments("(arg0,)", "(arg0,)", &expected, &wrong_shape).unwrap_err()
        )
        .message
        .contains("Argument shape mismatch")
    );
    let wrong_structure =
        validate_kernel_arguments("(arg0,)", "(arg0, arg1)", &expected, &expected);
    assert!(
        source_error(wrong_structure.unwrap_err())
            .message
            .contains("Invalid argument structure")
    );
}

#[test]
fn mosaic_gpu_frontend_validation_stops_before_native_ir() {
    assert_eq!(ptx_constraint(PtxValueType::Int(32)).unwrap(), "r");
    assert_eq!(get_contiguous_strides(&[2, 3, 4]).unwrap(), vec![12, 4, 1]);
    assert!(validate_debug_print(true, true, 2).is_err());
    assert!(
        source_error(validate_debug_print(false, true, 0).unwrap_err())
            .message
            .contains("non-uniform debug_print")
    );
    assert!(
        source_error(validate_debug_print(true, false, 2).unwrap_err())
            .message
            .contains("2D+ vectors")
    );
}
