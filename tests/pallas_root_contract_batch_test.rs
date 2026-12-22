//! Frontend contracts spanning the root `jax/_src/pallas/` modules.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::{AbstractValueRef, CoreIrError, CoreIrValue, ShapedArray, SourceError};
use jax::_src::dtypes::DType;
use jax::_src::host_array::{HostArray, HostStorage};
use jax::_src::pallas::hlo_interpreter::initialize_output_values;
use jax::_src::pallas::helpers::{
    KernelBodyMode, validate_kernel_arguments,
};
use jax::_src::pallas::mpmd::validate_mpmd_map_inputs;
use jax::_src::pallas::pallas_call::{
    PallasCallOptions, validate_grid_spec_exclusivity, validate_mesh_grid_shape,
};
use jax::_src::pallas::primitives::{
    NumPrograms, num_programs, program_id, validate_load_mask_shape,
};
use jax::_src::pallas::core::{GridAxis, grid_env};
use num_bigint::BigInt;

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected source error, got {other:?}"),
    }
}

fn aval(shape: &[usize], dtype: DType) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(
        shape.iter().map(|&dim| BigInt::from(dim)).collect(),
        dtype,
        false,
    ))
}

fn host(value: &CoreIrValue) -> &HostArray {
    (&**value as &dyn Any)
        .downcast_ref::<HostArray>()
        .expect("host array")
}

#[test]
fn kernel_and_mpmd_validate_frontend_sequence_contracts() {
    assert!(validate_kernel_arguments(KernelBodyMode::Decorator, false, 0, 0).is_ok());
    assert!(validate_kernel_arguments(KernelBodyMode::Single, false, 0, 0).is_ok());
    assert!(validate_kernel_arguments(KernelBodyMode::Multiple, true, 2, 2).is_ok());

    let error = validate_kernel_arguments(KernelBodyMode::Multiple, false, 2, 2).unwrap_err();
    assert!(source_error(error).message().contains("mesh must be a sequence"));
    let error = validate_kernel_arguments(KernelBodyMode::Multiple, true, 1, 2).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("body and mesh sequences must have the same length"));

    assert!(validate_mpmd_map_inputs(1).is_ok());
    let error = validate_mpmd_map_inputs(0).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("At least one mesh/function pair is required"));
}

#[test]
fn pallas_call_and_load_validate_source_errors() {
    assert!(validate_mesh_grid_shape(&[2, 4], &[2, 4]).is_ok());
    let error = validate_mesh_grid_shape(&[2], &[4]).unwrap_err();
    assert_eq!(error.class(), jax::_src::core::SourceErrorClass::ValueError);
    assert!(error.message().contains("Mesh shape [2] does not match grid shape [4]."));

    assert!(validate_load_mask_shape(&[1, 4], &[2, 4]).is_ok());
    let error = validate_load_mask_shape(&[3], &[2, 4]).unwrap_err();
    assert_eq!(error.class(), jax::_src::core::SourceErrorClass::ValueError);
}

#[test]
fn pallas_vmap_frontend_preserves_grid_and_alias_contracts() {
    let mut options = PallasCallOptions::default().with_grid(vec![2, 3]);
    options.input_output_aliases.insert(0, 0);
    let input = aval(&[4], DType::Int32);
    assert!(options.validate_alias_contract(&[input.clone()], &[input]).is_ok());
    assert_eq!(options.total_programs().unwrap(), 6);

    let bad = aval(&[5], DType::Int32);
    let error = options
        .validate_alias_contract(&[aval(&[4], DType::Int32)], &[bad])
        .unwrap_err();
    assert!(error.message().contains("different abstract value shape or dtype"));

    assert!(validate_grid_spec_exclusivity(true, &[], true, true, true).is_ok());
    let error = validate_grid_spec_exclusivity(true, &[2], true, true, true).unwrap_err();
    assert!(error.message().contains("grid` must be `()`"));

    grid_env(vec![GridAxis::concrete(1, 4)], || {
        assert_eq!(num_programs(0).unwrap(), NumPrograms::Static(4));
        let index = program_id(0).unwrap();
        assert_eq!(
            (&*index as &dyn Any)
                .downcast_ref::<BigInt>()
                .unwrap(),
            &BigInt::from(1)
        );
    });
}

#[test]
fn interpreter_output_initialization_reuses_aliases() {
    let input = Arc::new(HostArray::from_vec_f32(vec![1.0, 2.0])) as CoreIrValue;
    let outputs = initialize_output_values(
        std::slice::from_ref(&input),
        &[aval(&[2], DType::Float32), aval(&[3], DType::Int32)],
        &[(0, 0)],
    )
    .unwrap();
    assert!(Arc::ptr_eq(&outputs[0], &input));
    assert_eq!(host(&outputs[1]).shape(), &[3]);
    assert!(matches!(host(&outputs[1]).storage(), HostStorage::I32(values) if values == &vec![i32::MIN; 3]));
}

