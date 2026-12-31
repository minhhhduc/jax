//! JAX Philox round functions and key operations staged through LAX.

use crate::_src::api::{JaxCallable, jit};
use crate::_src::core::{CoreIrError, CoreIrValue, type_error};
use crate::_src::dtypes::DType;
use crate::_src::lax::lax;
use crate::_src::numpy::lax_numpy as jnp;
use crate::_src::random::prng::{iota_2x32_shape, raw_bits_to_random_bits};

fn check_key(key: &CoreIrValue, name: &str, words: usize) -> Result<(), CoreIrError> {
    if jnp::value_dtype(key)? != DType::Uint32 || jnp::shape(key)? != [words] {
        return Err(type_error(format!("{name} got invalid prng key.")));
    }
    Ok(())
}

// JAX _mulhi_lower widens unsigned 32-bit operands for StableHLO.
fn mulhilo(m: u32, x: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let lo = lax::mul(&jnp::asarray(m)?, x)?;
    let wide = lax::convert_element_type(x, DType::Uint64)?;
    let product = lax::mul(&jnp::asarray(u64::from(m))?, &wide)?;
    let hi = lax::shift_right_logical(&product, &jnp::asarray(32_u64)?)?;
    Ok((lo, lax::convert_element_type(&hi, DType::Uint32)?))
}

fn words(data: &[u32]) -> CoreIrValue {
    jnp::asarray(ndarray::ArrayView1::from(data).into_dyn()).expect("uint32 input")
}

fn read(value: &CoreIrValue) -> Vec<u32> {
    crate::Array::from_core(value.clone())
        .and_then(|a| a.to_host::<u32>())
        .expect("Philox output")
        .into_iter()
        .collect()
}

pub mod philox2x32 {
    use super::*;

    pub const NAME: &str = "philox2x32";
    pub const TAG: &str = "phx2";
    pub const KEY_SHAPE: [usize; 1] = [1];

    fn lower(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        let mut key = lax::reshape(&args[0], &[])?;
        let (mut x, mut y) = (args[1].clone(), args[2].clone());
        for round in 0..10 {
            if round > 0 {
                key = lax::add(&key, &jnp::asarray(0x9E37_79B9_u32)?)?;
            }
            let (lo, hi) = mulhilo(0xD256_D193, &x)?;
            x = lax::bitwise_xor(&lax::bitwise_xor(&hi, &y)?, &key)?;
            y = lo;
        }
        Ok(vec![x, y])
    }

    pub fn hash(k0: u32, x0: &[u32], x1: &[u32]) -> (Vec<u32>, Vec<u32>) {
        let out = jit(lower)
            .call_values(&[words(&[k0]), words(x0), words(x1)])
            .expect(NAME);
        (read(&out[0]), read(&out[1]))
    }

    pub fn seed(seed: u64) -> [u32; 1] {
        let (out, _) = hash(0, &[(seed >> 32) as u32], &[seed as u32]);
        [out[0]]
    }

    pub fn key_value_of(key: [u32; 1]) -> CoreIrValue {
        words(&key)
    }

    pub fn split(key: &CoreIrValue, shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
        let (x, _) = raw_bits(key, shape)?;
        jnp::expand_dims(&x, shape.len() as isize)
    }

    pub fn fold_in(key: &CoreIrValue, data: u32) -> Result<CoreIrValue, CoreIrError> {
        check_key(key, "philox2x32_fold_in", 1)?;
        let out =
            jit(lower).call_values(&[key.clone(), jnp::asarray(0_u32)?, jnp::asarray(data)?])?;
        jnp::expand_dims(&out[0], 0)
    }

    pub fn raw_bits(
        key: &CoreIrValue,
        shape: &[usize],
    ) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
        check_key(key, "philox2x32_raw_bits", 1)?;
        let out = jit(|args: &[CoreIrValue]| {
            let (hi, lo) = iota_2x32_shape(shape)?;
            lower(&[args[0].clone(), hi, lo])
        })
        .call_values(std::slice::from_ref(key))?;
        Ok((out[0].clone(), out[1].clone()))
    }

    pub fn random_bits(
        key: &CoreIrValue,
        bit_width: u32,
        shape: &[usize],
    ) -> Result<CoreIrValue, CoreIrError> {
        check_key(key, "philox2x32_random_bits", 1)?;
        if !matches!(bit_width, 8 | 16 | 32 | 64) {
            return Err(type_error("requires 8-, 16-, 32- or 64-bit field width."));
        }
        let (hi, lo) = raw_bits(key, shape)?;
        raw_bits_to_random_bits(hi, lo, bit_width)
    }
}

pub mod philox4x32 {
    use super::*;

    pub const NAME: &str = "philox4x32";
    pub const TAG: &str = "phx4";
    pub const KEY_SHAPE: [usize; 1] = [2];

    fn lower(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        let mut key = jnp::unstack(&args[0], 0)?;
        let mut x = args[1..].to_vec();
        for round in 0..10 {
            if round > 0 {
                key[0] = lax::add(&key[0], &jnp::asarray(0x9E37_79B9_u32)?)?;
                key[1] = lax::add(&key[1], &jnp::asarray(0xBB67_AE85_u32)?)?;
            }
            let (lo0, hi0) = mulhilo(0xD251_1F53, &x[0])?;
            let (lo1, hi1) = mulhilo(0xCD9E_8D57, &x[2])?;
            x[0] = lax::bitwise_xor(&lax::bitwise_xor(&hi1, &x[1])?, &key[0])?;
            x[2] = lax::bitwise_xor(&lax::bitwise_xor(&hi0, &x[3])?, &key[1])?;
            x[1] = lo1;
            x[3] = lo0;
        }
        Ok(x)
    }

    pub fn hash(
        k0: u32,
        k1: u32,
        x0: &[u32],
        x1: &[u32],
        x2: &[u32],
        x3: &[u32],
    ) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
        let out = jit(lower)
            .call_values(&[words(&[k0, k1]), words(x0), words(x1), words(x2), words(x3)])
            .expect(NAME);
        (read(&out[0]), read(&out[1]), read(&out[2]), read(&out[3]))
    }

    pub fn seed(seed: u64) -> [u32; 2] {
        let (x, y, _, _) = hash(0, 0, &[(seed >> 32) as u32], &[seed as u32], &[0], &[0]);
        [x[0], y[0]]
    }

    pub fn key_value_of(key: [u32; 2]) -> CoreIrValue {
        words(&key)
    }

    pub fn split(key: &CoreIrValue, shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
        check_key(key, "philox4x32_split", 2)?;
        let out = jit(|args: &[CoreIrValue]| {
            let (hi, lo) = iota_2x32_shape(shape)?;
            let zero = crate::_src::numpy::array_creation::zeros(shape, DType::Uint32)?;
            let out = lower(&[args[0].clone(), zero.clone(), zero, hi, lo])?;
            Ok(vec![jnp::stack(&out[..2], shape.len() as isize)?])
        })
        .call_values(std::slice::from_ref(key))?;
        Ok(out[0].clone())
    }

    pub fn fold_in(key: &CoreIrValue, data: u32) -> Result<CoreIrValue, CoreIrError> {
        check_key(key, "philox4x32_fold_in", 2)?;
        let zero = jnp::asarray(0_u32)?;
        let out = jit(lower).call_values(&[
            key.clone(),
            zero.clone(),
            zero.clone(),
            zero,
            jnp::asarray(data)?,
        ])?;
        jnp::stack(&out[..2], 0)
    }

    pub fn raw_bits(
        key: &CoreIrValue,
        shape: &[usize],
    ) -> Result<(CoreIrValue, CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError> {
        check_key(key, "philox4x32_raw_bits", 2)?;
        let out = jit(|args: &[CoreIrValue]| {
            let (hi, lo) = iota_2x32_shape(shape)?;
            let zero = crate::_src::numpy::array_creation::zeros(shape, DType::Uint32)?;
            lower(&[args[0].clone(), hi, lo, zero.clone(), zero])
        })
        .call_values(std::slice::from_ref(key))?;
        Ok((
            out[0].clone(),
            out[1].clone(),
            out[2].clone(),
            out[3].clone(),
        ))
    }

    pub fn random_bits(
        key: &CoreIrValue,
        bit_width: u32,
        shape: &[usize],
    ) -> Result<CoreIrValue, CoreIrError> {
        check_key(key, "philox4x32_random_bits", 2)?;
        if !matches!(bit_width, 8 | 16 | 32 | 64) {
            return Err(type_error("requires 8-, 16-, 32- or 64-bit field width."));
        }
        let (a, b, c, d) = raw_bits(key, shape)?;
        raw_bits_to_random_bits(
            lax::bitwise_xor(&a, &b)?,
            lax::bitwise_xor(&c, &d)?,
            bit_width,
        )
    }
}
