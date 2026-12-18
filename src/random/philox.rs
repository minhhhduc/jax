//! Philox PRNG implementations from `jax/_src/random/philox2x32.py` and
//! `philox4x32.py` (Random123 constants, 10 rounds).
//!
//! Keys use the same physical representation seam as the threefry module:
//! `uint32` host arrays with a trailing axis of size 1 (2x32) or 2 (4x32).

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, HostStorage};

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn host(array: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    (&**array as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| type_error("philox arguments must be host arrays"))
}

fn u32_values(array: &CoreIrValue) -> Result<Vec<u32>, CoreIrError> {
    match host(array)?.storage() {
        HostStorage::U32(values) => Ok(values.clone()),
        other => Err(type_error(format!(
            "Philox arguments must have uint32 type, got {other:?}"
        ))),
    }
}

fn check_key(key: &CoreIrValue, name: &str, words: usize) -> Result<Vec<u32>, CoreIrError> {
    let array = host(key)?;
    if array.dtype() != DType::Uint32 || array.shape() != [words] {
        return Err(type_error(format!(
            "{name}_random_bits got invalid prng key."
        )));
    }
    u32_values(key)
}

fn mulhilo(multiplier: u32, value: u32) -> (u32, u32) {
    let product = multiplier as u64 * value as u64;
    (product as u32, (product >> 32) as u32)
}

fn reshaped(array: HostArray, shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let mut array = array;
    let mut target = shape.to_vec();
    if target.is_empty() {
        // keep length-1 flat arrays for scalar shapes
        return Ok(Arc::new(array) as CoreIrValue);
    }
    let _ = &mut target;
    if shape.len() > 1 {
        let dims: Vec<isize> = shape.iter().map(|&dim| dim as isize).collect();
        array = array
            .reshape(&dims)
            .map_err(|error| value_error(error.to_string()))?;
    }
    Ok(Arc::new(array) as CoreIrValue)
}

fn concat_words(hi: &[u32], lo: &[u32]) -> Vec<u64> {
    hi.iter()
        .zip(lo.iter())
        .map(|(&a, &b)| ((a as u64) << 32) | b as u64)
        .collect()
}

fn combine_random_bits(
    words: &[Vec<u32>],
    bit_width: u32,
    shape: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    let size: usize = shape.iter().product();
    let array = match bit_width {
        32 => {
            let mut xor = words[0].clone();
            for extra in &words[1..] {
                for (slot, value) in xor.iter_mut().zip(extra.iter()) {
                    *slot ^= *value;
                }
            }
            HostArray::from_vec_u32(xor)
        }
        64 => HostArray::from_vec_u64(concat_words(&words[0], &words[1])),
        width => {
            let mut xor = words[0].clone();
            for extra in &words[1..] {
                for (slot, value) in xor.iter_mut().zip(extra.iter()) {
                    *slot ^= *value;
                }
            }
            xor.truncate(size);
            if width == 8 {
                HostArray::from_vec_u8(xor.iter().map(|&value| value as u8).collect())
            } else {
                HostArray::from_vec_u16(xor.iter().map(|&value| value as u16).collect())
            }
        }
    };
    reshaped(array, shape)
}

/// `philox2x32`: single-word key, two output words per counter pair.
pub mod philox2x32 {
    use super::*;

    pub const NAME: &str = "philox2x32";
    pub const TAG: &str = "phx2";
    pub const KEY_SHAPE: [usize; 1] = [1];
    const M0: u32 = 0xD256_D193;
    const W0: u32 = 0x9E37_79B9;

    /// `_philox2x32_lowering`: 10 rounds of the Philox 2x32 round function.
    pub fn hash(k0: u32, x0: &[u32], x1: &[u32]) -> (Vec<u32>, Vec<u32>) {
        let mut out0 = Vec::with_capacity(x0.len());
        let mut out1 = Vec::with_capacity(x0.len());
        for (&counter0, &counter1) in x0.iter().zip(x1.iter()) {
            let mut key = k0;
            let mut v0 = counter0;
            let mut v1 = counter1;
            for round in 0..10 {
                if round > 0 {
                    key = key.wrapping_add(W0);
                }
                let (lo, hi) = mulhilo(M0, v0);
                let next0 = hi ^ v1 ^ key;
                v0 = next0;
                v1 = lo;
            }
            out0.push(v0);
            out1.push(v1);
        }
        (out0, out1)
    }

    pub fn seed(seed: u64) -> [u32; 1] {
        let high = (seed >> 32) as u32;
        let low = seed as u32;
        let (out0, _) = hash(0, &[high], &[low]);
        [out0[0]]
    }

    fn key_value(key: [u32; 1]) -> CoreIrValue {
        Arc::new(HostArray::from_vec_u32(key.to_vec())) as CoreIrValue
    }

    /// `philox2x32_split`.
    pub fn split(key: &CoreIrValue, shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
        let key = check_key(key, NAME, 1)?;
        let size: usize = shape.iter().product();
        let counts: Vec<u32> = (0..size as u32).collect();
        let (out0, _) = hash(key[0], &vec![0; size], &counts);
        let mut out_shape = shape.to_vec();
        out_shape.push(1);
        reshaped(HostArray::from_vec_u32(out0), &out_shape)
    }

    /// `philox2x32_fold_in`.
    pub fn fold_in(key: &CoreIrValue, data: u32) -> Result<CoreIrValue, CoreIrError> {
        let key = check_key(key, NAME, 1)?;
        let (out0, _) = hash(key[0], &[0], &[data]);
        reshaped(HostArray::from_vec_u32(vec![out0[0]]), &[1])
    }

    /// `philox2x32_raw_bits`.
    pub fn raw_bits(
        key: &CoreIrValue,
        shape: &[usize],
    ) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
        let key = check_key(key, NAME, 1)?;
        let size: usize = shape.iter().product();
        let counts: Vec<u32> = (0..size as u32).collect();
        let (out0, out1) = hash(key[0], &vec![0; size], &counts);
        Ok((
            reshaped(HostArray::from_vec_u32(out0), shape)?,
            reshaped(HostArray::from_vec_u32(out1), shape)?,
        ))
    }

    /// `philox2x32_random_bits`.
    pub fn random_bits(
        key: &CoreIrValue,
        bit_width: u32,
        shape: &[usize],
    ) -> Result<CoreIrValue, CoreIrError> {
        if !matches!(bit_width, 8 | 16 | 32 | 64) {
            return Err(type_error("requires 8-, 16-, 32- or 64-bit field width."));
        }
        let _ = check_key(key, NAME, 1)?;
        let size: usize = shape.iter().product();
        let counts: Vec<u32> = (0..size as u32).collect();
        let key_values = u32_values(key)?;
        let (out0, out1) = hash(key_values[0], &vec![0; size], &counts);
        combine_random_bits(&[out0, out1], bit_width, shape)
    }

    pub fn key_value_of(key: [u32; 1]) -> CoreIrValue {
        key_value(key)
    }
}

/// `philox4x32`: two-word key, four output words per counter.
pub mod philox4x32 {
    use super::*;

    pub const NAME: &str = "philox4x32";
    pub const TAG: &str = "phx4";
    pub const KEY_SHAPE: [usize; 1] = [2];
    const M0: u32 = 0xD251_1F53;
    const M1: u32 = 0xCD9E_8D57;
    const W0: u32 = 0x9E37_79B9;
    const W1: u32 = 0xBB67_AE85;

    /// `_philox4x32_lowering`.
    #[allow(clippy::too_many_arguments)]
    pub fn hash(
        k0: u32,
        k1: u32,
        x0: &[u32],
        x1: &[u32],
        x2: &[u32],
        x3: &[u32],
    ) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
        let mut out0 = Vec::with_capacity(x0.len());
        let mut out1 = Vec::with_capacity(x0.len());
        let mut out2 = Vec::with_capacity(x0.len());
        let mut out3 = Vec::with_capacity(x0.len());
        for index in 0..x0.len() {
            let mut key0 = k0;
            let mut key1 = k1;
            let (mut v0, mut v1, mut v2, mut v3) = (x0[index], x1[index], x2[index], x3[index]);
            for round in 0..10 {
                if round > 0 {
                    key0 = key0.wrapping_add(W0);
                    key1 = key1.wrapping_add(W1);
                }
                let (lo0, hi0) = mulhilo(M0, v0);
                let (lo1, hi1) = mulhilo(M1, v2);
                let next0 = hi1 ^ v1 ^ key0;
                let next1 = lo1;
                let next2 = hi0 ^ v3 ^ key1;
                let next3 = lo0;
                v0 = next0;
                v1 = next1;
                v2 = next2;
                v3 = next3;
            }
            out0.push(v0);
            out1.push(v1);
            out2.push(v2);
            out3.push(v3);
        }
        (out0, out1, out2, out3)
    }

    pub fn seed(seed: u64) -> [u32; 2] {
        let high = (seed >> 32) as u32;
        let low = seed as u32;
        let (out0, out1, _, _) = hash(0, 0, &[high], &[low], &[0], &[0]);
        [out0[0], out1[0]]
    }

    fn key_of(values: &[u32]) -> CoreIrValue {
        Arc::new(HostArray::from_vec_u32(values.to_vec())) as CoreIrValue
    }

    /// `philox4x32_split`.
    pub fn split(key: &CoreIrValue, shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
        let key = check_key(key, NAME, 2)?;
        let size: usize = shape.iter().product();
        let counts: Vec<u32> = (0..size as u32).collect();
        let zeros = vec![0u32; size];
        let (out0, out1, _, _) = hash(key[0], key[1], &zeros, &zeros, &zeros, &counts);
        let mut stacked = Vec::with_capacity(size * 2);
        for index in 0..size {
            stacked.push(out0[index]);
            stacked.push(out1[index]);
        }
        let mut out_shape = shape.to_vec();
        out_shape.push(2);
        reshaped(HostArray::from_vec_u32(stacked), &out_shape)
    }

    /// `philox4x32_fold_in`.
    pub fn fold_in(key: &CoreIrValue, data: u32) -> Result<CoreIrValue, CoreIrError> {
        let key = check_key(key, NAME, 2)?;
        let (out0, out1, _, _) = hash(key[0], key[1], &[0], &[0], &[0], &[data]);
        reshaped(HostArray::from_vec_u32(vec![out0[0], out1[0]]), &[2])
    }

    /// `philox4x32_raw_bits`.
    pub fn raw_bits(
        key: &CoreIrValue,
        shape: &[usize],
    ) -> Result<(CoreIrValue, CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError> {
        let key = check_key(key, NAME, 2)?;
        let size: usize = shape.iter().product();
        let counts: Vec<u32> = (0..size as u32).collect();
        let zeros = vec![0u32; size];
        let (out0, out1, out2, out3) = hash(key[0], key[1], &zeros, &counts, &zeros, &zeros);
        Ok((
            reshaped(HostArray::from_vec_u32(out0), shape)?,
            reshaped(HostArray::from_vec_u32(out1), shape)?,
            reshaped(HostArray::from_vec_u32(out2), shape)?,
            reshaped(HostArray::from_vec_u32(out3), shape)?,
        ))
    }

    /// `philox4x32_random_bits`.
    pub fn random_bits(
        key: &CoreIrValue,
        bit_width: u32,
        shape: &[usize],
    ) -> Result<CoreIrValue, CoreIrError> {
        if !matches!(bit_width, 8 | 16 | 32 | 64) {
            return Err(type_error("requires 8-, 16-, 32- or 64-bit field width."));
        }
        let key_values = check_key(key, NAME, 2)?;
        let size: usize = shape.iter().product();
        let counts: Vec<u32> = (0..size as u32).collect();
        let zeros = vec![0u32; size];
        let (out0, out1, out2, out3) = hash(
            key_values[0],
            key_values[1],
            &counts,
            &counts,
            &zeros,
            &zeros,
        );
        // `_raw_bits_to_random_bits` with num_streams = 1 over four raw words:
        // 32-bit folds all four with xor, 64-bit folds pairs before combining.
        if bit_width == 64 {
            let high: Vec<u32> = out0.iter().zip(out1.iter()).map(|(a, b)| a ^ b).collect();
            let low: Vec<u32> = out2.iter().zip(out3.iter()).map(|(a, b)| a ^ b).collect();
            combine_random_bits(&[high, low], bit_width, shape)
        } else {
            let mut folded = out0;
            for extra in [out1, out2, out3] {
                for (slot, value) in folded.iter_mut().zip(extra.iter()) {
                    *slot ^= *value;
                }
            }
            combine_random_bits(&[folded], bit_width, shape)
        }
    }

    pub fn key_value_of(values: [u32; 2]) -> CoreIrValue {
        key_of(&values)
    }
}
