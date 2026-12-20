//! Source translation of `jax/experimental/pallas/ops/tpu/random/philox.py`
//! (`mul32_hi_lo`, `philox_4x32`, and Philox constants).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const KERNEL_NAME: &str = "philox";
pub const BLOCK_SIZE: (usize, usize) = (256, 256);

pub const K_HI_32: u32 = 0x9E37_79B9;
pub const K_LO_32: u32 = 0xBB67_AE85;
pub const MUL_A: u32 = 0xCD9E_8D57;
pub const MUL_B: u32 = 0xD251_1F53;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Validates the source's supported random-bit width.
pub fn validate_random_bits_width(bit_width: usize) -> Result<(), CoreIrError> {
    if bit_width != 32 {
        return Err(value_error("Only 32-bit PRNG supported."));
    }
    Ok(())
}

/// Validates shape and block_size for `philox_4x32_kernel` and returns grid dimensions.
pub fn validate_philox_grid(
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

/// Plans the canonical and padded shapes used by `philox_4x32_count`.
pub fn normalize_count_shapes(
    shape: &[usize],
) -> Result<(Vec<usize>, Vec<usize>), CoreIrError> {
    let canonical = match shape.len() {
        0 => vec![1, 1],
        1 => vec![1, shape[0]],
        _ => shape.to_vec(),
    };
    let mut kernel_shape = canonical.clone();
    let rank = kernel_shape.len();
    if !kernel_shape[rank - 2].is_multiple_of(BLOCK_SIZE.0)
        || !kernel_shape[rank - 1].is_multiple_of(BLOCK_SIZE.1)
    {
        kernel_shape[rank - 2] =
            super::prng_utils::round_up(kernel_shape[rank - 2], BLOCK_SIZE.0)?;
        kernel_shape[rank - 1] =
            super::prng_utils::round_up(kernel_shape[rank - 1], BLOCK_SIZE.1)?;
    }
    Ok((canonical, kernel_shape))
}

/// Preserves the source check that `offset` is a scalar array.
pub fn validate_offset_shape(offset_shape: &[usize]) -> Result<(), CoreIrError> {
    if !offset_shape.is_empty() {
        return Err(value_error(format!(
            "Offset must be scalar, got {offset_shape:?}"
        )));
    }
    Ok(())
}

/// Multiplies two 32-bit unsigned integers and returns `(hi, lo)`.
#[inline]
pub fn mul32_hi_lo(x: u32, y: u32) -> (u32, u32) {
    let xhi = x >> 16;
    let yhi = y >> 16;
    let xlo = x & 0xffff;
    let ylo = y & 0xffff;

    let xy_hi = xhi.wrapping_mul(yhi);
    let xy_lo = xlo.wrapping_mul(ylo);
    let cross_xy = xhi.wrapping_mul(ylo);
    let cross_yx = xlo.wrapping_mul(yhi);
    let carry = (cross_xy & 0xffff)
        .wrapping_add(cross_yx & 0xffff)
        .wrapping_add(xy_lo >> 16);
    let result_hi = xy_hi
        .wrapping_add(cross_xy >> 16)
        .wrapping_add(cross_yx >> 16)
        .wrapping_add(carry >> 16);
    let result_lo = (carry << 16).wrapping_add(xy_lo & 0xffff);
    (result_hi, result_lo)
}

/// Philox 4x32 keyed hash function.
pub fn philox_4x32(
    mut hi0: u32,
    mut lo0: u32,
    mut hi1: u32,
    mut lo1: u32,
    mut k_hi: u32,
    mut k_lo: u32,
    rounds: usize,
) -> (u32, u32, u32, u32) {
    for i in 0..rounds {
        let (mut new_hi0, new_lo0) = mul32_hi_lo(MUL_A, hi1);
        new_hi0 ^= lo0 ^ k_hi;
        let (mut new_hi1, new_lo1) = mul32_hi_lo(MUL_B, hi0);
        new_hi1 ^= lo1 ^ k_lo;
        hi0 = new_hi0;
        lo0 = new_lo0;
        hi1 = new_hi1;
        lo1 = new_lo1;
        if i + 1 != rounds {
            k_hi = k_hi.wrapping_add(K_HI_32);
            k_lo = k_lo.wrapping_add(K_LO_32);
        }
    }
    (hi0, lo0, hi1, lo1)
}
