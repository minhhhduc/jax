//! Contract for `jaxlib.cuda._rnn`.

use super::{registration, Registration};

pub const REGISTRATIONS: &[Registration] = &[
    registration("cudnn_rnn_ffi_v2"),
    registration("cudnn_rnn_bwd_ffi_v2"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RnnContractError {
    InvalidArgument,
    CudaUnavailable,
}

pub fn compute_rnn_workspace_reserve_space_sizes(
    input_size: i32,
    hidden_size: i32,
    num_layers: i32,
    batch_size: i32,
    max_seq_length: i32,
    _dropout: f32,
    _bidirectional: bool,
    _cudnn_allow_tf32: bool,
) -> Result<(usize, usize), RnnContractError> {
    if [input_size, hidden_size, num_layers, batch_size, max_seq_length]
        .iter()
        .any(|value| *value < 0)
    {
        return Err(RnnContractError::InvalidArgument);
    }
    Err(RnnContractError::CudaUnavailable)
}

pub const fn registrations() -> &'static [Registration] {
    REGISTRATIONS
}
