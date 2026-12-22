//! Frontend contract checks for the remaining `lax/parallel.py` boundary.

use jax::_src::core::{CoreIrError, SourceError};
use jax::_src::lax::parallel::{
    all_gather_output_shape, all_to_all_axes, reduce_scatter_output_shape,
    validate_all_gather_reduced_contract,
    validate_all_gather_target, validate_equal_replica_groups, validate_pcast_contract,
    validate_ppermute_pairs, validate_pshuffle_permutation, validate_ragged_all_to_all_contract,
    validate_unreduced_collective_contract, AxisName,
};

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected source error, got {other:?}"),
    }
}

#[test]
fn permutation_and_target_contracts_match_source_validation() {
    assert!(validate_ppermute_pairs(&[(0, 1), (1, 0)]).is_ok());
    assert!(validate_ppermute_pairs(&[(0, 1), (0, 2)]).is_err());
    assert!(validate_pshuffle_permutation(&[2, 0, 1]).is_ok());
    let error = validate_pshuffle_permutation(&[0, 0, 2]).unwrap_err();
    assert!(source_error(error).message().contains("does not represent a permutation"));

    assert!(validate_all_gather_target("varying", false, true).is_ok());
    assert!(validate_all_gather_target("reduced", false, true).is_ok());
    assert!(validate_all_gather_target("reduced", true, true).is_err());
    assert!(validate_all_gather_target("bad", false, true).is_err());
}

#[test]
fn collective_shape_contracts_preserve_tiled_and_untiled_forms() {
    assert_eq!(all_gather_output_shape(&[2, 3], 1, 4, false).unwrap(), vec![2, 4, 3]);
    assert_eq!(all_gather_output_shape(&[2, 3], 1, 4, true).unwrap(), vec![2, 12]);

    assert_eq!(
        reduce_scatter_output_shape("reduce_scatter", &[4, 3], 0, 4, false).unwrap(),
        vec![3]
    );
    assert_eq!(
        reduce_scatter_output_shape("reduce_scatter", &[8, 3], 0, 4, true).unwrap(),
        vec![2, 3]
    );
    let error = reduce_scatter_output_shape("reduce_scatter", &[6], 0, 4, true).unwrap_err();
    assert!(source_error(error).message().contains("must be divisible"));
}

#[test]
fn ragged_and_replica_group_contracts_match_source_checks() {
    assert!(validate_ragged_all_to_all_contract(
        &[4], &[4], &[4], &[4], true, true, true, true
    )
    .is_ok());
    let error = validate_ragged_all_to_all_contract(
        &[0], &[4], &[4], &[4], true, true, true, true,
    )
    .unwrap_err();
    assert!(source_error(error).message().contains("rank 1 with positive"));
    let error = validate_ragged_all_to_all_contract(
        &[4], &[4], &[4], &[4], false, true, true, true,
    )
    .unwrap_err();
    assert!(source_error(error).message().contains("input_offsets must be integer"));
    assert_eq!(validate_equal_replica_groups(&[vec![0, 1], vec![2, 3]]).unwrap(), 2);
    assert!(validate_equal_replica_groups(&[vec![0], vec![1, 2]]).is_err());
}

#[test]
fn pcast_and_manual_collective_state_contracts_match_source_checks() {
    assert!(validate_pcast_contract("'i'", false, false, "invarying", "varying").is_ok());
    assert!(validate_pcast_contract("'i'", false, false, "reduced", "varying").is_ok());
    assert!(validate_pcast_contract("'i'", false, false, "varying", "reduced").is_err());
    let error = validate_pcast_contract("{'i'}", true, false, "invarying", "varying")
        .unwrap_err();
    assert_eq!(source_error(error).class, jax::_src::core::SourceErrorClass::TypeError);

    let axes = [AxisName::Named("i".to_owned())];
    assert!(validate_all_gather_reduced_contract(
        &axes, true, true, true, false, "f32[4]"
    )
    .is_ok());
    assert!(validate_all_gather_reduced_contract(
        &axes, false, true, true, false, "f32[4]"
    )
    .is_err());
    let error = validate_unreduced_collective_contract(
        "unreduced_psum",
        &[AxisName::Positional(0)],
        true,
        true,
        "f32[4]",
        "sum",
        "sum",
    )
    .unwrap_err();
    assert!(source_error(error).message().contains("does not accept integer"));
}

#[test]
fn multiprocess_collective_shapes_and_permutations_match_source_contracts() {
    assert_eq!(all_gather_output_shape(&[2, 3], 1, 4, false).unwrap(), vec![2, 4, 3]);
    assert_eq!(all_gather_output_shape(&[2, 3], 1, 4, true).unwrap(), vec![2, 12]);
    assert_eq!(all_to_all_axes(&[4, 8], 0, 1, 4, "i", false).unwrap(), (0, 2));
    assert_eq!(all_to_all_axes(&[8, 4], 0, 1, 4, "i", true).unwrap(), (0, 1));
    assert!(validate_ppermute_pairs(&[(0, 1), (1, 0)]).is_ok());
    assert!(validate_ppermute_pairs(&[(0, 1), (0, 2)]).is_err());
}

