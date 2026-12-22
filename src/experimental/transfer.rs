//! Port of `jax/experimental/transfer.py` (host/device transfer metadata).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferDirection {
    HostToDevice,
    DeviceToHost,
    DeviceToDevice,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransferCall {
    pub uuid: i64,
    pub timeout_present: bool,
}

impl TransferCall {
    pub const fn new(uuid: i64, timeout_present: bool) -> Self {
        Self {
            uuid,
            timeout_present,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransferRequest {
    pub direction: TransferDirection,
    pub num_bytes: usize,
    pub src_device: usize,
    pub dst_device: usize,
}

impl TransferRequest {
    pub fn new(
        direction: TransferDirection,
        num_bytes: usize,
        src_device: usize,
        dst_device: usize,
    ) -> Result<Self, &'static str> {
        if direction == TransferDirection::DeviceToDevice && src_device == dst_device {
            return Err("device-to-device transfer requires distinct src and dst devices");
        }
        Ok(Self {
            direction,
            num_bytes,
            src_device,
            dst_device,
        })
    }
}
