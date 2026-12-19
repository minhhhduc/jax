//! Port of `jax/_src/lax/convolution.py` (conv output shape and padding helpers).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Compute 1-D dilated convolution output length (`VALID` / `SAME` / explicit).
pub fn conv_output_length(
    input_size: usize,
    filter_size: usize,
    stride: usize,
    pad_low: usize,
    pad_high: usize,
    lhs_dilation: usize,
    rhs_dilation: usize,
) -> Result<usize, CoreIrError> {
    if stride == 0 || lhs_dilation == 0 || rhs_dilation == 0 {
        return Err(value_error("stride and dilations must be positive"));
    }
    let eff_input = if input_size == 0 {
        0
    } else {
        (input_size - 1) * lhs_dilation + 1
    };
    let eff_filter = if filter_size == 0 {
        0
    } else {
        (filter_size - 1) * rhs_dilation + 1
    };
    let padded = eff_input + pad_low + pad_high;
    if padded < eff_filter {
        return Ok(0);
    }
    Ok((padded - eff_filter) / stride + 1)
}
