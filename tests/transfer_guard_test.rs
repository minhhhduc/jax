//! Port of `jax/tests/transfer_guard_test.py`.

use jax::experimental::transfer::{TransferDirection, TransferRequest};

#[test]
fn transfer_request_metadata_is_preserved() {
    let req = TransferRequest::new(TransferDirection::DeviceToDevice, 1024, 0, 1).unwrap();
    assert_eq!(req.src_device, 0);
    assert_eq!(req.dst_device, 1);
    assert_eq!(req.num_bytes, 1024);
    assert!(TransferRequest::new(TransferDirection::DeviceToDevice, 1024, 0, 0).is_err());
}
