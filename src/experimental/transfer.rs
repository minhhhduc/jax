//! Port of `jax/experimental/transfer.py` (host/device transfer metadata).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferDirection {
    HostToDevice,
    DeviceToHost,
    DeviceToDevice,
}
