//! Port of `jax/tests/ragged_collective_test.py`.

use jax::_src::core::{CoreIrError, SourceError};
use jax::_src::lax::parallel::validate_ragged_all_to_all_contract;
use jax::experimental::transfer::TransferDirection;

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected source error, got {other:?}"),
    }
}

#[test]
fn collective_transfer_direction_variants_are_distinct() {
    assert_ne!(
        TransferDirection::HostToDevice,
        TransferDirection::DeviceToDevice
    );
}

#[test]
fn ragged_all_to_all_frontend_validation_matches_source_messages() {
    assert!(validate_ragged_all_to_all_contract(
        &[2],
        &[2],
        &[2],
        &[2],
        true,
        true,
        true,
        true,
    )
    .is_ok());

    let error = source_error(
        validate_ragged_all_to_all_contract(
            &[0],
            &[1],
            &[0],
            &[1],
            false,
            true,
            true,
            true,
        )
        .unwrap_err(),
    );
    assert_eq!(error.message(), "ragged_all_to_all input_offsets must be integer type.");

    let error = source_error(
        validate_ragged_all_to_all_contract(&[2], &[2], &[2], &[], true, true, true, true)
            .unwrap_err(),
    );
    assert_eq!(
        error.message(),
        "ragged_all_to_all recv_sizes must be rank 1 with positive dimension size, but got shape ()"
    );
}
