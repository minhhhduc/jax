//! Port of `jax/_src/random/prng.py` (PRNG key type, `split` and `fold_in`).

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass, value_error};
use crate::_src::dtypes::DType;
use crate::_src::lax::lax;
use crate::_src::numpy::lax_numpy as jnp;

use super::threefry2x32::threefry_2x32;

pub const PRNG_KEY_SHAPE: &[usize] = &[2];

pub fn key_shape() -> &'static [usize] {
    PRNG_KEY_SHAPE
}

/// Validate the trailing shape required by the source PRNG key implementation.
pub fn validate_key_shape(shape: &[usize]) -> Result<(), CoreIrError> {
    if shape == PRNG_KEY_SHAPE {
        Ok(())
    } else {
        Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "JAX encountered invalid PRNG key data: expected key shape {:?}; got shape {:?}",
                PRNG_KEY_SHAPE, shape
            ),
        )))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrngKey(pub [u32; 2]);

impl PrngKey {
    pub fn from_seed(seed: u64) -> Self {
        Self([(seed >> 32) as u32, seed as u32])
    }

    pub fn split(self, num: usize) -> Vec<Self> {
        (0..num)
            .map(|i| Self(threefry_2x32(self.0, [0, i as u32])))
            .collect()
    }

    /// Source `_threefry_fold_in`: `threefry_2x32(key, threefry_seed(data))`.
    ///
    /// `threefry_seed(data)` is `[data >> 32, data & 0xFFFFFFFF]`, so a scalar
    /// `u32` folds in as the counter `[0, data]`.
    pub fn fold_in(self, data: u32) -> Self {
        Self(threefry_2x32(self.0, [0, data]))
    }
}

pub(crate) fn iota_2x32_shape(shape: &[usize]) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    if shape.is_empty() {
        let zero = jnp::asarray(0_u32)?;
        return Ok((zero.clone(), zero));
    }
    let size = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| value_error("random bits array of size exceeding 2 ** 64"))?;
    let flat = lax::iota(DType::Uint64, &[size], 0)?;
    let dims: Vec<_> = shape.iter().map(|&d| d as isize).collect();
    let indices = lax::reshape(&flat, &dims)?;
    let hi = lax::shift_right_logical(&indices, &jnp::asarray(32_u64)?)?;
    Ok((lax::convert_element_type(&hi, DType::Uint32)?,
        lax::convert_element_type(&indices, DType::Uint32)?))
}

pub(crate) fn raw_bits_to_random_bits(
    hi: CoreIrValue, lo: CoreIrValue, bit_width: u32,
) -> Result<CoreIrValue, CoreIrError> {
    if bit_width == 64 {
        let hi = lax::convert_element_type(&hi, DType::Uint64)?;
        let lo = lax::convert_element_type(&lo, DType::Uint64)?;
        return lax::bitwise_or(&lax::shift_left(&hi, &jnp::asarray(32_u64)?)?, &lo);
    }
    let bits = lax::bitwise_xor(&hi, &lo)?;
    match bit_width {
        8 => lax::convert_element_type(&bits, DType::Uint8),
        16 => lax::convert_element_type(&bits, DType::Uint16),
        _ => Ok(bits),
    }
}
