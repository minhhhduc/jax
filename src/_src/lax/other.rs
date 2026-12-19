//! Port of `jax/_src/lax/other.py` (misc lax helpers).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Compute the shape of a `pad` operation with `(low, high, interior)` config.
pub fn pad_output_shape(
    shape: &[usize],
    padding_config: &[(isize, isize, usize)],
) -> Result<Vec<usize>, CoreIrError> {
    if padding_config.len() != shape.len() {
        return Err(value_error(
            "padding_config length must match operand rank",
        ));
    }
    let mut out = Vec::with_capacity(shape.len());
    for (&dim, &(low, high, interior)) in shape.iter().zip(padding_config.iter()) {
        let dilated = if dim == 0 {
            0isize
        } else {
            (dim as isize) + ((dim - 1) * interior) as isize
        };
        let total = dilated + low + high;
        if total < 0 {
            return Err(value_error("padded dimension size cannot be negative"));
        }
        out.push(total as usize);
    }
    Ok(out)
}
