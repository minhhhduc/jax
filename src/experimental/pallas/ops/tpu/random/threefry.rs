//! Source translation of `jax/experimental/pallas/ops/tpu/random/threefry.py`
//! (shape/block validation and grid dimension planning).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const KERNEL_NAME: &str = "threefry";
pub const BLOCK_SIZE: (usize, usize) = (256, 256);

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

/// Validates shape and block_size for `threefry_2x32_count` and returns grid dimensions.
pub fn validate_threefry_grid(
    shape: &[usize],
    block_size: (usize, usize),
) -> Result<Vec<usize>, CoreIrError> {
    let total: u128 = shape.iter().map(|&d| d as u128).product();
    if total > u32::MAX as u128 {
        return Err(value_error(format!(
            "Shape too large: {total} > {}",
            u32::MAX
        )));
    }
    if shape.len() < 2 {
        return Err(value_error("shape must have rank >= 2"));
    }
    let last2 = (shape[shape.len() - 2], shape[shape.len() - 1]);
    if block_size.0 == 0
        || block_size.1 == 0
        || !last2.0.is_multiple_of(block_size.0)
        || !last2.1.is_multiple_of(block_size.1)
    {
        return Err(value_error(format!(
            "Shape dimension {last2:?} must be divisible by {block_size:?}"
        )));
    }
    let mut grid = shape[..shape.len() - 2].to_vec();
    grid.push(last2.0 / block_size.0);
    grid.push(last2.1 / block_size.1);
    Ok(grid)
}
