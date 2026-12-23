use std::collections::HashMap;

use jax::_src::core::{CoreIrError, SourceError};
use jax::_src::dtypes::DType;
use jax::experimental::mosaic::gpu::{
    Barrier, KernelArgument, LayoutKind, LoweringSemantics, PtxValueType, Rounding, TMEMLayout,
    Tiling, WGSplatFragLayout, get_contiguous_strides, ptx_constraint, validate_debug_print,
    validate_kernel_arguments,
};
use jax::experimental::mosaic::gpu::constraints::{
    Constraint, ConstraintSystem, Constant, Expression, MemorySpace, RegisterLayout,
    SmemTransforms, Transpose, Variable, is_valid_assignment, reduce_expression,
};
use jax::experimental::mosaic::gpu::layout_inference::{
    ValueSite, VariableType, check_layout_assignment, is_hopper, prime_decomposition,
};
use jax::experimental::mosaic::gpu::layouts::FragmentedLayout;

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

#[test]
fn mosaic_constraints_reduce_and_validate_frontend_contract() {
    let variable = Variable::new("v", vec![128, 128], MemorySpace::Reg);
    let layout = Constant::RegisterLayout(RegisterLayout {
        value: FragmentedLayout::WGSplatFragLayout {
            shape: vec![128, 128],
        },
    });
    let equality = Constraint::Equals {
        lhs: Expression::Variable(variable.clone()),
        rhs: Expression::Constant(layout.clone()),
    };
    let reduced = ConstraintSystem::new(HashMap::new(), vec![equality])
        .reduce()
        .unwrap();
    assert_eq!(reduced.assignments.get(&variable), Some(&layout));

    let invalid = Constant::RegisterLayout(RegisterLayout {
        value: FragmentedLayout::WGSplatFragLayout {
            shape: vec![64, 64],
        },
    });
    assert!(ConstraintSystem::new(
        HashMap::new(),
        vec![Constraint::Equals {
            lhs: Expression::Variable(variable.clone()),
            rhs: Expression::Constant(invalid),
        }],
    )
    .reduce()
    .is_err());

    let singleton = Constraint::OneOf {
        expression: Expression::Variable(variable),
        allowed: vec![layout.clone(), layout.clone()],
    };
    assert!(matches!(singleton.canonicalize(), Constraint::Equals { .. }));

    let smem = Constant::SmemTransforms(
        SmemTransforms::new(Some(vec![2, 4, 8]), Some(32)).unwrap(),
    );
    let transposed = Transpose::new(
        Expression::Constant(smem),
        vec![1, 2, 0],
    )
    .unwrap();
    let reduced = reduce_expression(&Expression::Transpose(Box::new(transposed)), &HashMap::new())
        .unwrap();
    assert_eq!(
        reduced,
        Expression::Constant(Constant::SmemTransforms(
            SmemTransforms::new(Some(vec![4, 8, 2]), Some(32)).unwrap(),
        ))
    );

    let smem_var = Variable::new("smem", vec![8, 8], MemorySpace::Smem);
    assert!(is_valid_assignment(
        &smem_var,
        &Constant::SmemTransforms(SmemTransforms::new(Some(vec![2, 4]), None).unwrap()),
    ));
    let divides = Constraint::Divides {
        expression: Expression::Constant(Constant::SmemTransforms(
            SmemTransforms::new(Some(vec![2, 2]), None).unwrap(),
        )),
        tiling_multiple: vec![4, 6],
    };
    assert_eq!(divides.holds().unwrap(), Some(true));
}

#[test]
fn mosaic_layout_inference_helpers_keep_source_errors_and_descriptors() {
    assert!(is_hopper((9, 0)));
    assert!(!is_hopper((9, 1)));
    assert_eq!(prime_decomposition(84).unwrap(), vec![2, 2, 3, 7]);
    assert!(source_error(prime_decomposition(0).unwrap_err())
        .message
        .contains("positive integer"));

    let operand = ValueSite::new("%0 = op", VariableType::Operand, 1, None).unwrap();
    assert_eq!(operand.to_string(), "%0 = op:o-1");
    let invalid = ValueSite::new("op", VariableType::Argument, 0, None).unwrap_err();
    assert!(source_error(invalid)
        .message
        .contains("region_index must be Some"));

    let variable = Variable::new("v", vec![8, 8], MemorySpace::Reg);
    let valid = Constant::RegisterLayout(RegisterLayout {
        value: FragmentedLayout::WGSplatFragLayout { shape: vec![8, 8] },
    });
    check_layout_assignment(&variable, &valid).unwrap();
    let invalid = Constant::SmemTransforms(SmemTransforms::new(None, None).unwrap());
    assert!(source_error(check_layout_assignment(&variable, &invalid).unwrap_err())
        .message
        .contains("should not be assigned"));
}
