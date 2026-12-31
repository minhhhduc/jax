//! `jax._src.random.threefry2x32` key operations.

use crate::_src::api::{jit, JaxCallable};
use crate::_src::lax::lax;
use crate::_src::numpy::lax_numpy as jnp;
use crate::_src::core::type_error;
use crate::_src::core::{value_error, CoreIrError, CoreIrValue};
use crate::_src::dtypes::DType;
use crate::_src::ndarray_host::{NdArrayValue, NdArrayStorage};

/// The threefry rotation schedule from `_threefry2x32_lowering`.
const ROTATIONS: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];
const KEY_PARITY: u32 = 0x1BD1_1BDA;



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

fn u32_values(array: &NdArrayValue) -> Result<Vec<u32>, CoreIrError> {
    match array.storage() {
        NdArrayStorage::U32(values) => Ok(values.clone()),
        other => Err(type_error(format!(
            "threefry2x32 requires uint32 arguments, got {other:?}"
        ))),
    }
}

fn host(array: &CoreIrValue) -> Result<&NdArrayValue, CoreIrError> {
    (&**array as &dyn std::any::Any)
        .downcast_ref::<NdArrayValue>()
        .ok_or_else(|| type_error("threefry2x32 arguments must be host arrays"))
}

fn reshaped(array: NdArrayValue, shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let mut array = array;
    if array.shape() != shape {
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

fn iota_2x32(size: usize) -> (Vec<u32>, Vec<u32>) {
    let mut c1 = Vec::with_capacity(size);
    let mut c2 = Vec::with_capacity(size);
    for i in 0..size {
        let idx = i as u64;
        c1.push((idx >> 32) as u32);
        c2.push(idx as u32);
    }
    (c1, c2)
}

fn fmt_key_shape(shape: &[usize]) -> String {
    let inner = shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    if shape.len() == 1 {
        format!("({inner},)")
    } else {
        format!("({inner})")
    }
}

// JAX _threefry2x32_lowering, unrolled using the translated LAX primitives.
fn bind_pair(
    key: &CoreIrValue,
    mut x: CoreIrValue,
    mut y: CoreIrValue,
) -> Result<[CoreIrValue; 2], CoreIrError> {
    let k0 = lax::reshape(&lax::slice(key, &[0], &[1], None)?, &[])?;
    let k1 = lax::reshape(&lax::slice(key, &[1], &[2], None)?, &[])?;
    let k2 = lax::bitwise_xor(&lax::bitwise_xor(&k0, &k1)?, &jnp::asarray(KEY_PARITY)?)?;
    let ks = [k0, k1, k2];
    x = lax::add(&x, &ks[0])?;
    y = lax::add(&y, &ks[1])?;
    for i in 0..5 {
        for r in ROTATIONS[i % 2] {
            x = lax::add(&x, &y)?;
            let left = lax::shift_left(&y, &jnp::asarray(r)?)?;
            let right = lax::shift_right_logical(&y, &jnp::asarray(32 - r)?)?;
            y = lax::bitwise_xor(&lax::bitwise_or(&left, &right)?, &x)?;
        }
        x = lax::add(&x, &ks[(i + 1) % 3])?;
        y = lax::add(&lax::add(&y, &ks[(i + 2) % 3])?, &jnp::asarray(i as u32 + 1)?)?;
    }
    Ok([x, y])
}

fn check_single_key(key: &CoreIrValue, op: &str) -> Result<(), CoreIrError> {
    let dtype = jnp::value_dtype(key)?;
    if dtype != DType::Uint32 {
        return Err(type_error(format!("threefry2x32 got invalid prng key dtype {dtype}")));
    }
    let shape = jnp::shape(key)?;
    if !is_key_shape(&shape) {
        return Err(type_error(format!("threefry2x32 got invalid prng key shape {shape:?}")));
    }
    if shape.len() != 1 {
        return Err(value_error(format!(
            "{op} accepts a single key, but was given a key array of shape {} != (). Use jax.vmap for batching.",
            fmt_key_shape(&shape[..shape.len() - 1])
        )));
    }
    Ok(())
}

fn counts(shape: &[usize]) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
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

pub fn split(key: &CoreIrValue, shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    check_single_key(key, "split")?;
    jit(|args: &[CoreIrValue]| {
        let (hi, lo) = counts(shape)?;
        Ok(vec![jnp::stack(&bind_pair(&args[0], hi, lo)?, shape.len() as isize)?])
    }).call_values(std::slice::from_ref(key)).map(|mut out| out.remove(0))
}

/// Partitionable `threefry_random_bits` (`jax_threefry_partitionable=True`):
/// combines the two `hash_pair` output streams (`b1 ^ b2` for <=32 bits,
/// `(b1 << 32) | b2` for 64 bits).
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
    let (counts1, counts2) = iota_2x32(size);
    let (b1, b2) = hash_pair(key_values[0], key_values[1], &counts1, &counts2);
    let array = match bit_width {
        32 => NdArrayValue::from_vec_u32(
            b1.into_iter().zip(b2).map(|(x, y)| x ^ y).collect(),
        ),
        64 => NdArrayValue::from_vec_u64(
            b1.into_iter()
                .zip(b2)
                .map(|(hi, lo)| ((hi as u64) << 32) | lo as u64)
                .collect(),
        ),
        8 => NdArrayValue::from_vec_u8(
            b1.into_iter()
                .zip(b2)
                .map(|(x, y)| (x ^ y) as u8)
                .collect(),
        ),
        _ => NdArrayValue::from_vec_u16(
            b1.into_iter()
                .zip(b2)
                .map(|(x, y)| (x ^ y) as u16)
                .collect(),
        ),
    };
    reshaped(array, shape)
}

/// `_threefry_raw_bits_partitionable`: return the two 32-bit streams directly.
pub fn raw_bits(
    key: &CoreIrValue,
    shape: &[usize],
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let key_values = check_key(key)?;
    if key_values.len() != 2 {
        return Err(value_error(
            "raw_bits requires a single key; batched keys are not supported yet",
        ));
    }
    let size: usize = shape.iter().product();
    let (counts1, counts2) = iota_2x32(size);
    let (b1, b2) = hash_pair(key_values[0], key_values[1], &counts1, &counts2);
    Ok((
        reshaped(NdArrayValue::from_vec_u32(b1), shape)?,
        reshaped(NdArrayValue::from_vec_u32(b2), shape)?,
    ))
}

/// `threefry_fold_in`: `threefry_2x32(key, threefry_seed(data))`.
pub fn fold_in(key: &CoreIrValue, data: u32) -> Result<CoreIrValue, CoreIrError> {
    check_single_key(key, "fold_in")?;
    jit(|args: &[CoreIrValue]| {
        let pair = bind_pair(&args[0], jnp::asarray(0_u32)?, jnp::asarray(data)?)?;
        Ok(vec![jnp::stack(&pair, 0)?])
    }).call_values(std::slice::from_ref(key)).map(|mut out| out.remove(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pjrt_split_and_fold_match_partitionable_reference() {
        let key = crate::random::key(0);
        let keys = crate::random::split(&key, &[2, 2]);
        assert_eq!(keys.shape(), &[2, 2, 2]);
        assert_eq!(keys.to_host::<u32>().unwrap().as_slice().unwrap(), &[
            1797259609, 2579123966, 928981903, 3453687069,
            4146024105, 2718843009, 2467461003, 3840466878,
        ]);
        let folded = crate::random::fold_in(&key, 4);
        assert_eq!(folded.to_host::<u32>().unwrap(), ndarray::array![2285895361, 433833334].into_dyn());
    }

    #[test]
    fn random_bits_scalar_shape_returns_rank_0() {
        let key = std::sync::Arc::new(NdArrayValue::from_vec_u32(vec![0, 0])) as CoreIrValue;
        let out = random_bits(&key, 32, &[]).unwrap();
        assert_eq!(host(&out).unwrap().shape(), &[] as &[usize]);
    }
}
