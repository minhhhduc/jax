//! Samplers from `jax/_src/random/core.py` over the host PRNG seam.
//!
//! `uniform` uses the legacy mantissa-bitcast construction
//! (`jax_legacy_random_uniform=True`) and `randint` follows the source's
//! two-key, `2 * nbits` sampling scheme. Both consume keys laid out as
//! `uint32[..., 2]` and produce host arrays.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, HostStorage};

use super::threefry2x32 as fry;

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn host(array: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    (&**array as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| type_error("random arguments must be host arrays"))
}

fn single_key(key: &CoreIrValue) -> Result<[u32; 2], CoreIrError> {
    let values = fry::check_key(key)?;
    if values.len() != 2 {
        return Err(type_error(
            "split accepts a single key, but was given a key array",
        ));
    }
    Ok([values[0], values[1]])
}

fn reshape(array: HostArray, shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let mut array = array;
    if shape.len() > 1 {
        let target: Vec<isize> = shape.iter().map(|&dim| dim as isize).collect();
        array = array
            .reshape(&target)
            .map_err(|error| value_error(error.to_string()))?;
    }
    Ok(Arc::new(array) as CoreIrValue)
}

/// `random.uniform` with the legacy mantissa-bitcast sampling.
pub fn uniform(
    key: &CoreIrValue,
    minval: f64,
    maxval: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let _ = single_key(key)?;
    let (nbits, nmant) = match dtype {
        DType::Float32 => (32u32, 23u32),
        DType::Float64 => (64u32, 52u32),
        _ => return Err(type_error("uniform only accepts floating point dtypes.")),
    };
    let size: usize = shape.iter().product();
    let bits = fry::random_bits(key, nbits, shape)?;
    let bits = host(&bits)?;
    let one_bits: u64 = if nbits == 32 {
        0x3F80_0000
    } else {
        0x3FF0_0000_0000_0000
    };
    let shift = nbits - nmant;
    let mut floats = Vec::with_capacity(size);
    match (dtype, bits.storage()) {
        (DType::Float32, HostStorage::U32(values)) => {
            for &value in values {
                let float_bits = (value >> shift) as u64 | one_bits;
                floats.push((f32::from_bits(float_bits as u32) - 1.0) as f64);
            }
        }
        (DType::Float64, HostStorage::U64(values)) => {
            for &value in values {
                let float_bits = (value >> shift) | one_bits;
                floats.push(f64::from_bits(float_bits) - 1.0);
            }
        }
        (dtype, storage) => {
            return Err(type_error(format!(
                "uniform got unexpected bits storage {storage:?} for {dtype}"
            )));
        }
    }
    let scaled: Vec<f64> = floats
        .into_iter()
        .map(|value| f64::max(minval, value * (maxval - minval) + minval))
        .collect();
    let array = if dtype == DType::Float32 {
        HostArray::from_vec_f32(scaled.into_iter().map(|value| value as f32).collect())
    } else {
        HostArray::from_vec_f64(scaled)
    };
    reshape(array, shape)
}

fn dtype_bits(dtype: DType) -> Option<(u32, bool)> {
    Some(match dtype {
        DType::Int8 => (8, true),
        DType::Int16 => (16, true),
        DType::Int32 => (32, true),
        DType::Int64 => (64, true),
        DType::Uint8 => (8, false),
        DType::Uint16 => (16, false),
        DType::Uint32 => (32, false),
        DType::Uint64 => (64, false),
        _ => return None,
    })
}

/// `random.randint`: the source's `_randint` over two split keys.
pub fn randint(
    key: &CoreIrValue,
    minval: i64,
    maxval: i64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let (nbits, signed) = dtype_bits(dtype)
        .ok_or_else(|| type_error(format!("randint only accepts integer dtypes, got {dtype}")))?;
    if !matches!(nbits, 8 | 16 | 32 | 64) {
        return Err(type_error(format!(
            "randint only accepts 8-, 16-, 32-, or 64-bit dtypes, got {dtype}"
        )));
    }
    let mask: u64 = if nbits == 64 {
        u64::MAX
    } else {
        (1u64 << nbits) - 1
    };
    let max_representable: i128 = if signed {
        (1i128 << (nbits - 1)) - 1
    } else {
        (1i128 << nbits) - 1
    };
    let min_representable: i128 = if signed { -(1i128 << (nbits - 1)) } else { 0 };
    let maxval_out_of_range = (maxval as i128) > max_representable;
    let minval = (minval as i128).clamp(min_representable, max_representable) as i64;
    let maxval = (maxval as i128).clamp(min_representable, max_representable) as i64;

    let keys = super::split(key, &[2])?;
    let keys = host(&keys)?;
    let split_keys: Vec<u32> = match keys.storage() {
        HostStorage::U32(values) => values.clone(),
        other => panic!("split returned non-u32 storage {other:?}"),
    };
    let key1 = Arc::new(HostArray::from_vec_u32(vec![split_keys[0], split_keys[1]])) as CoreIrValue;
    let key2 = Arc::new(HostArray::from_vec_u32(vec![split_keys[2], split_keys[3]])) as CoreIrValue;

    let higher = fry::random_bits(&key1, nbits, shape)?;
    let lower = fry::random_bits(&key2, nbits, shape)?;
    let higher = host(&higher)?;
    let lower = host(&lower)?;
    let values = |array: &HostArray| -> Vec<u64> {
        match array.storage() {
            HostStorage::U8(values) => values.iter().map(|&value| value as u64).collect(),
            HostStorage::U16(values) => values.iter().map(|&value| value as u64).collect(),
            HostStorage::U32(values) => values.iter().map(|&value| value as u64).collect(),
            HostStorage::U64(values) => values.clone(),
            other => panic!("random_bits returned unexpected storage {other:?}"),
        }
    };
    let higher = values(higher);
    let lower = values(lower);

    let mut span = (maxval.wrapping_sub(minval) as u64) & mask;
    if maxval <= minval {
        span = 1;
    }
    if maxval_out_of_range && maxval > minval {
        span = span.wrapping_add(1) & mask;
    }
    // `lax.rem(x, 0)` yields the dividend, which the source relies on when the
    // span wraps to zero for the full dtype range.
    let rem =
        |value: u128, modulus: u128| -> u128 { if modulus == 0 { value } else { value % modulus } };
    let half: u128 = 1u128 << (nbits / 2);
    let span_wide = span as u128;
    let multiplier = rem(rem(half, span_wide) * rem(half, span_wide), span_wide);

    let mut offsets = Vec::with_capacity(higher.len());
    for (&high, &low) in higher.iter().zip(lower.iter()) {
        let combined = rem(
            rem(high as u128, span_wide) * multiplier + rem(low as u128, span_wide),
            span_wide,
        );
        let base = (minval as u64) & mask;
        offsets.push(base.wrapping_add(combined as u64) & mask);
    }

    let array = match dtype {
        DType::Int8 => HostArray::from_vec_i8(offsets.iter().map(|&v| v as i8).collect()),
        DType::Int16 => HostArray::from_vec_i16(offsets.iter().map(|&v| v as i16).collect()),
        DType::Int32 => HostArray::from_vec_i32(offsets.iter().map(|&v| v as i32).collect()),
        DType::Int64 => HostArray::from_vec_i64(offsets.iter().map(|&v| v as i64).collect()),
        DType::Uint8 => HostArray::from_vec_u8(offsets.iter().map(|&v| v as u8).collect()),
        DType::Uint16 => HostArray::from_vec_u16(offsets.iter().map(|&v| v as u16).collect()),
        DType::Uint32 => HostArray::from_vec_u32(offsets.iter().map(|&v| v as u32).collect()),
        _ => HostArray::from_vec_u64(offsets),
    };
    reshape(array, shape)
}
