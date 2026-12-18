//! `jax._src.random.threefry2x32` host kernel (threefry 2x32 hash).

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, HostStorage};

/// The threefry rotation schedule from `_threefry2x32_lowering`.
const ROTATIONS: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];
const KEY_PARITY: u32 = 0x1BD1_1BDA;

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn rotate_left(value: u32, distance: u32) -> u32 {
    value.rotate_left(distance)
}

fn apply_round(x0: &mut u32, x1: &mut u32, rotation: u32) {
    *x0 = x0.wrapping_add(*x1);
    *x1 = rotate_left(*x1, rotation) ^ *x0;
}

/// Raw `threefry_2x32(key, count)` over flat count halves of equal length.
///
/// Mirrors `_threefry2x32_lowering` (rolled equivalent of the unrolled code).
pub fn hash_pair(key1: u32, key2: u32, x0: &[u32], x1: &[u32]) -> (Vec<u32>, Vec<u32>) {
    debug_assert_eq!(x0.len(), x1.len());
    let ks = [key1, key2, key1 ^ key2 ^ KEY_PARITY];
    let mut out0 = Vec::with_capacity(x0.len());
    let mut out1 = Vec::with_capacity(x1.len());
    for (&c0, &c1) in x0.iter().zip(x1.iter()) {
        let mut v0 = c0.wrapping_add(ks[0]);
        let mut v1 = c1.wrapping_add(ks[1]);
        // `fori_loop` state starts with `rotate_list(ks)`.
        let mut key_state = [ks[1], ks[2], ks[0]];
        for round in 0..5u32 {
            for &rotation in &ROTATIONS[(round % 2) as usize] {
                apply_round(&mut v0, &mut v1, rotation);
            }
            v0 = v0.wrapping_add(key_state[0]);
            v1 = v1
                .wrapping_add(key_state[1])
                .wrapping_add(round.wrapping_add(1));
            key_state = [key_state[1], key_state[2], key_state[0]];
        }
        out0.push(v0);
        out1.push(v1);
    }
    (out0, out1)
}

fn u32_values(array: &HostArray) -> Result<Vec<u32>, CoreIrError> {
    match array.storage() {
        HostStorage::U32(values) => Ok(values.clone()),
        other => Err(type_error(format!(
            "threefry2x32 requires uint32 arguments, got {other:?}"
        ))),
    }
}

fn host(array: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    (&**array as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| type_error("threefry2x32 arguments must be host arrays"))
}

fn reshaped(array: HostArray, shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let mut array = array;
    if shape.len() > 1 {
        let shape: Vec<isize> = shape.iter().map(|&dim| dim as isize).collect();
        array = array
            .reshape(&shape)
            .map_err(|error| value_error(error.to_string()))?;
    }
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}

/// `_threefry_seed`: split an integer seed into its high/low 32-bit halves.
pub fn threefry_seed(seed: u64) -> [u32; 2] {
    [(seed >> 32) as u32, seed as u32]
}

fn is_key_shape(shape: &[usize]) -> bool {
    shape.last() == Some(&2)
}

/// Validate a key array: `uint32` with a trailing axis of size 2.
pub fn check_key(key: &CoreIrValue) -> Result<Vec<u32>, CoreIrError> {
    let key = host(key)?;
    if key.dtype() != DType::Uint32 {
        return Err(type_error(format!(
            "threefry2x32 got invalid prng key dtype {}",
            key.dtype()
        )));
    }
    if !is_key_shape(key.shape()) {
        return Err(type_error(format!(
            "threefry2x32 got invalid prng key shape {:?}",
            key.shape()
        )));
    }
    u32_values(key)
}

/// `threefry_2x32(keypair, count)`: an odd-length count is padded with one
/// zero, hashed in halves, concatenated, and truncated back to `count.len()`.
pub fn threefry_2x32(key: [u32; 2], count: &[u32]) -> Vec<u32> {
    let half = count.len().div_ceil(2);
    let mut padded = count.to_vec();
    padded.resize(half * 2, 0);
    let (x0, x1) = padded.split_at(half);
    let (low, high) = hash_pair(key[0], key[1], x0, x1);
    let mut out = low;
    out.extend_from_slice(&high);
    out.truncate(count.len());
    out
}

/// `_threefry_split_original`: `threefry_2x32(key, iota(num * 2))` reshaped
/// to `shape + [2]`.
///
/// The source defaults to the partitionable implementation
/// (`jax_threefry_partitionable`); that variant hashes `(0, iota)` instead of
/// `iota(2 * num)` and therefore yields a different bit stream. This crate
/// translates the original, non-partitionable stream, which is the one with
/// recorded reference values.
pub fn split(key: &CoreIrValue, shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let key_values = check_key(key)?;
    if key_values.len() != 2 {
        return Err(value_error(
            "threefry_split requires a single key; batched keys are not supported yet",
        ));
    }
    let key = [key_values[0], key_values[1]];
    let size: usize = shape.iter().product();
    let counts: Vec<u32> = (0..(size * 2) as u32).collect();
    let out = threefry_2x32(key, &counts);
    let mut key_shape = shape.to_vec();
    key_shape.push(2);
    reshaped(HostArray::from_vec_u32(out), &key_shape)
}

/// `_threefry_random_bits_original`.
pub fn random_bits(
    key: &CoreIrValue,
    bit_width: u32,
    shape: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    if !matches!(bit_width, 8 | 16 | 32 | 64) {
        return Err(type_error(
            "random_bits requires 8-, 16-, 32- or 64-bit field width.",
        ));
    }
    let key_values = check_key(key)?;
    if key_values.len() != 2 {
        return Err(value_error(
            "random_bits requires a single key; batched keys are not supported yet",
        ));
    }
    let size: usize = shape.iter().product();
    let max_count = ((bit_width as usize * size).div_ceil(32)) as u32;
    let counts: Vec<u32> = (0..max_count).collect();
    let bits = threefry_2x32([key_values[0], key_values[1]], &counts);
    let array = match bit_width {
        32 => HostArray::from_vec_u32(bits),
        64 => {
            let half = bits.len() / 2;
            HostArray::from_vec_u64(
                bits[..half]
                    .iter()
                    .zip(bits[half..].iter())
                    .map(|(&hi, &lo)| ((hi as u64) << 32) | lo as u64)
                    .collect(),
            )
        }
        width => {
            // `lax.reshape(..., (max_count * 32 // bit_width,), (1, 0))`
            // transposes the (per_word, max_count) view, so the bit position
            // is the outer index and the word is inner.
            let per_word = 32 / width as usize;
            let mask = (1u32 << width) - 1;
            let mut values = Vec::with_capacity(per_word * bits.len());
            for shift in 0..per_word {
                for &word in &bits {
                    values.push((word >> (shift as u32 * width)) & mask);
                }
            }
            values.truncate(size);
            if width == 8 {
                HostArray::from_vec_u8(values.into_iter().map(|value| value as u8).collect())
            } else {
                HostArray::from_vec_u16(values.into_iter().map(|value| value as u16).collect())
            }
        }
    };
    let _ = size;
    reshaped(array, shape)
}

/// `_threefry_raw_bits_original`: split the key in two and draw one 32-bit
/// stream from each half.
pub fn raw_bits(
    key: &CoreIrValue,
    shape: &[usize],
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let keys = split(key, &[2])?;
    let values = check_key(&keys)?;
    let first =
        std::sync::Arc::new(HostArray::from_vec_u32(vec![values[0], values[1]])) as CoreIrValue;
    let second =
        std::sync::Arc::new(HostArray::from_vec_u32(vec![values[2], values[3]])) as CoreIrValue;
    Ok((
        random_bits(&first, 32, shape)?,
        random_bits(&second, 32, shape)?,
    ))
}

/// `threefry_fold_in`: `threefry_2x32(key, threefry_seed(data))`.
pub fn fold_in(key: &CoreIrValue, data: u32) -> Result<CoreIrValue, CoreIrError> {
    let key_values = check_key(key)?;
    if key_values.len() != 2 {
        return Err(value_error(
            "threefry_fold_in requires a single key; batched keys are not supported yet",
        ));
    }
    let count = threefry_seed(data as u64);
    let folded = threefry_2x32([key_values[0], key_values[1]], &count);
    reshaped(HostArray::from_vec_u32(folded), &[2])
}
