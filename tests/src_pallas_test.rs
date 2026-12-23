use jax::_src::core::{AbstractValueRef, ShapedArray};
use jax::_src::dtypes::DType;
use jax::_src::pallas::core::{BlockDim, BlockSpec, MemorySpace};
use jax::_src::pallas::cost_estimate::CostEstimate;
use jax::_src::pallas::pallas_call::PallasCallOptions;
use jax::_src::pallas::pallas_call::{validate_grid_spec_exclusivity, validate_mesh_grid_shape};
use jax::_src::pallas::primitives::{load_p, program_id_p};
use jax::_src::pallas::triton::TritonCompilerParams;
use jax::_src::pallas::utils::{cdiv, next_power_of_2};
use num_bigint::BigInt;

#[test]
fn src_pallas_helpers_work() {
    let bs = BlockSpec::new(
        vec![BlockDim::blocked(16), BlockDim::blocked(32)],
        Some(MemorySpace::Default),
    );
    assert_eq!(bs.memory_space(), MemorySpace::Default);

    let ce = CostEstimate::default();
    assert_eq!(ce.flops, 0);

    assert_eq!(cdiv(10, 3).unwrap(), 4);
    assert!(cdiv(10, 0).is_err());
    assert_eq!(next_power_of_2(0), 1);
    assert_eq!(next_power_of_2(5), 8);
    assert_eq!(next_power_of_2(8), 8);

    assert!(!PallasCallOptions::default().interpret);
    assert_eq!(program_id_p().name().unwrap(), "program_id");
    assert_eq!(load_p().name().unwrap(), "masked_load");
    assert_eq!(TritonCompilerParams::default().num_warps, 0);
}

#[test]
fn pallas_call_contract_validates_aliases_and_grid_spec_exclusivity() {
    let mut options = PallasCallOptions::default();
    options.input_output_aliases.insert(0, 0);
    assert!(options.validate_aliases(1, 1).is_ok());
    assert!(options.validate_aliases(0, 1).is_err());
    let shaped = |shape: &[usize], dtype: DType| {
        AbstractValueRef::new(ShapedArray::new(
            shape.iter().map(|&dim| BigInt::from(dim)).collect(),
            dtype,
            false,
        ))
    };
    assert!(options
        .validate_alias_contract(
            &[shaped(&[4], DType::Float32)],
            &[shaped(&[4], DType::Float32)],
        )
        .is_ok());
    let error = options
        .validate_alias_contract(
            &[shaped(&[4], DType::Float32)],
            &[shaped(&[5], DType::Float32)],
        )
        .unwrap_err();
    assert!(error
        .message()
        .contains("different abstract value shape or dtype"));
    assert!(validate_grid_spec_exclusivity(true, &[2], true, true, true).is_err());
    assert!(validate_grid_spec_exclusivity(true, &[], true, true, true).is_ok());
    assert!(validate_grid_spec_exclusivity(true, &[], false, true, true).is_err());
    assert!(validate_grid_spec_exclusivity(true, &[], true, false, true).is_err());
    assert!(validate_grid_spec_exclusivity(true, &[], true, true, false).is_err());
    assert!(validate_mesh_grid_shape(&[2, 4], &[2, 4]).is_ok());
    let error = validate_mesh_grid_shape(&[2, 4], &[4, 2]).unwrap_err();
    assert_eq!(error.class(), jax::_src::core::SourceErrorClass::ValueError);
    assert!(error.message().contains("does not match grid shape"));
}

#[test]
fn pallas_call_grid_program_count_is_checked() {
    assert_eq!(
        PallasCallOptions::default()
            .with_grid(vec![2, 3, 4])
            .total_programs()
            .unwrap(),
        24
    );
    let error = PallasCallOptions::default()
        .with_grid(vec![usize::MAX, 2])
        .total_programs()
        .unwrap_err();
    assert_eq!(
        error.class(),
        jax::_src::core::SourceErrorClass::OverflowError
    );
}
