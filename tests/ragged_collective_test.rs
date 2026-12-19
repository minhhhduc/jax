//! Port of `jax/tests/ragged_collective_test.py`.

use jax::experimental::transfer::TransferDirection;

#[test]
fn collective_transfer_direction_variants_are_distinct() {
    assert_ne!(
        TransferDirection::HostToDevice,
        TransferDirection::DeviceToDevice
    );
}
