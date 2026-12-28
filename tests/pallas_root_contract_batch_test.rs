//! Frontend contracts spanning the root `jax/_src/pallas/` modules.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::{AbstractValueRef, CoreIrError, CoreIrValue, ShapedArray, SourceError};
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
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

fn host(value: &CoreIrValue) -> &NdArrayValue {
    (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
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
    let input = Arc::new(NdArrayValue::from_vec_f32(vec![1.0, 2.0])) as CoreIrValue;
    let outputs = initialize_output_values(
        std::slice::from_ref(&input),
        &[aval(&[2], DType::Float32), aval(&[3], DType::Int32)],
        &[(0, 0)],
    )
    .unwrap();
    assert!(Arc::ptr_eq(&outputs[0], &input));
    assert_eq!(host(&outputs[1]).shape(), &[3]);
    assert!(matches!(host(&outputs[1]).storage(), NdArrayStorage::I32(values) if values == &vec![i32::MIN; 3]));
}

#[test]
fn pallas_test_block_grid_and_alias_contracts_match_source() {
    use jax::_src::core::SourceErrorClass;
    use jax::_src::pallas::core::{
        block_shape, ref_block_shape, BlockDim, BlockSpec, GridMappingDim, GridSpec,
        GridSpecInput, DYNAMIC_GRID_DIM, unzip_dynamic_grid_bounds,
    };

    let dims = vec![
        BlockDim::Blocked(4),
        BlockDim::Squeezed,
        BlockDim::Element { block_size: 8, padding: (1, 2) },
    ];
    assert_eq!(block_shape(&dims), vec![4, 1, 8]);
    assert_eq!(ref_block_shape(&dims), vec![4, 8]);
    assert_eq!(BlockDim::Blocked(4).start_index(3).unwrap(), 12);
    assert!(BlockDim::BoundedSlice(4).start_index(0).is_err());

    let spec = BlockSpec::new(dims.clone(), None);
    assert!(spec.check_rank("inputs[0]", &[4, 4, 8]).is_ok());
    let error = spec.check_rank("inputs[0]", &[4, 4]).unwrap_err();
    assert_eq!(source_error(error).class(), SourceErrorClass::ValueError);
    assert!(source_error(spec.check_rank("inputs[0]", &[4, 4]).unwrap_err())
        .message()
        .contains("same number of dimensions"));
    assert_eq!(BlockSpec::empty().canonical_block_shape(&[2, 3]).len(), 2);
    assert_eq!(
        BlockSpec::default_index_map(2).call(&[]).unwrap(),
        vec![
            jax::_src::pallas::core::GridMapIndex::Index(0),
            jax::_src::pallas::core::GridMapIndex::Index(0),
        ]
    );

    let named = GridSpec::new(
        GridSpecInput::NamedDimensions(vec![
            ("i".to_owned(), GridMappingDim::Static(4)),
            ("j".to_owned(), GridMappingDim::Dynamic(DYNAMIC_GRID_DIM)),
        ]),
        vec![Some(spec)],
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    assert_eq!(named.grid_names, Some(vec!["i".to_owned(), "j".to_owned()]));
    let (grid, bounds) = unzip_dynamic_grid_bounds(&named, false);
    assert_eq!(grid, vec![Some(GridMappingDim::Static(4)), None]);
    assert_eq!(bounds, vec![GridMappingDim::Dynamic(DYNAMIC_GRID_DIM)]);
    let (kept, _) = unzip_dynamic_grid_bounds(&named, true);
    assert_eq!(kept[1], Some(GridMappingDim::Dynamic(DYNAMIC_GRID_DIM)));

    let mut options = PallasCallOptions::default().with_grid(vec![2, 3]);
    options.input_output_aliases.insert(1, 0);
    let error = options.validate_aliases(1, 1).unwrap_err();
    assert!(error.message().contains("input index 1 out of bounds"));
    assert_eq!(options.total_programs().unwrap(), 6);
    let overflow = PallasCallOptions::default()
        .with_grid(vec![usize::MAX, 2])
        .total_programs()
        .unwrap_err();
    assert_eq!(overflow.class(), SourceErrorClass::OverflowError);

    for (in_default, out_default, scratch, needle) in [
        (false, true, true, "in_specs"),
        (true, false, true, "out_specs"),
        (true, true, false, "scratch_shapes"),
    ] {
        let error = validate_grid_spec_exclusivity(
            true,
            &[],
            in_default,
            out_default,
            scratch,
        )
        .unwrap_err();
        assert!(error.message().contains(needle));
    }
}

