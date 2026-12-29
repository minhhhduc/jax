//! Samplers from `jax/_src/random/core.py` over the host PRNG seam.
//!
//! `uniform` uses the legacy mantissa-bitcast construction
//! (`jax_legacy_random_uniform=True`) and `randint` follows the source's
//! two-key, `2 * nbits` sampling scheme. Both consume keys laid out as
//! `uint32[..., 2]` and produce host arrays.

use crate::_src::core::{type_error};
use std::sync::Arc;

use crate::_src::core::{value_error, CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::ndarray_host::{NdArrayValue, NdArrayStorage};

use crate::random::threefry2x32 as fry;



fn host(array: &CoreIrValue) -> Result<&NdArrayValue, CoreIrError> {
    (&**array as &dyn std::any::Any)
        .downcast_ref::<NdArrayValue>()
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

fn reshape(array: NdArrayValue, shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let target: Vec<isize> = shape.iter().map(|&dim| dim as isize).collect();
    let array = array
        .reshape(&target)
        .map_err(|error| value_error(error.to_string()))?;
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
    let (nbits, nmant, _, _) = check_float("uniform", dtype)?;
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
        (DType::Float32, NdArrayStorage::U32(values)) => {
            for &value in values {
                let float_bits = (value >> shift) as u64 | one_bits;
                floats.push((f32::from_bits(float_bits as u32) - 1.0) as f64);
            }
        }
        (DType::Float64, NdArrayStorage::U64(values)) => {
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
        NdArrayValue::from_vec_f32(scaled.into_iter().map(|value| value as f32).collect())
    } else {
        NdArrayValue::from_vec_f64(scaled)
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
    if nbits < 32 {
        let min_rep: i128 = if signed { -(1i128 << (nbits - 1)) } else { 0 };
        let max_rep: i128 = if signed {
            (1i128 << (nbits - 1)) - 1
        } else {
            (1i128 << nbits) - 1
        };
        let lo = (minval as i128).clamp(min_rep, max_rep) as i64;
        let hi = (maxval as i128).clamp(min_rep, max_rep + 1) as i64;
        let wide = randint(key, lo, hi, shape, DType::Int32)?;
        return crate::numpy::lax_numpy::astype(&wide, dtype);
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

    let keys = crate::random::split(key, &[2])?;
    let keys = host(&keys)?;
    let split_keys: Vec<u32> = match keys.storage() {
        NdArrayStorage::U32(values) => values.clone(),
        other => panic!("split returned non-u32 storage {other:?}"),
    };
    let key1 = Arc::new(NdArrayValue::from_vec_u32(vec![split_keys[0], split_keys[1]])) as CoreIrValue;
    let key2 = Arc::new(NdArrayValue::from_vec_u32(vec![split_keys[2], split_keys[3]])) as CoreIrValue;

    let higher = fry::random_bits(&key1, nbits, shape)?;
    let lower = fry::random_bits(&key2, nbits, shape)?;
    let higher = host(&higher)?;
    let lower = host(&lower)?;
    let values = |array: &NdArrayValue| -> Vec<u64> {
        match array.storage() {
            NdArrayStorage::U8(values) => values.iter().map(|&value| value as u64).collect(),
            NdArrayStorage::U16(values) => values.iter().map(|&value| value as u64).collect(),
            NdArrayStorage::U32(values) => values.iter().map(|&value| value as u64).collect(),
            NdArrayStorage::U64(values) => values.clone(),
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
        DType::Int8 => NdArrayValue::from_vec_i8(offsets.iter().map(|&v| v as i8).collect()),
        DType::Int16 => NdArrayValue::from_vec_i16(offsets.iter().map(|&v| v as i16).collect()),
        DType::Int32 => NdArrayValue::from_vec_i32(offsets.iter().map(|&v| v as i32).collect()),
        DType::Int64 => NdArrayValue::from_vec_i64(offsets.iter().map(|&v| v as i64).collect()),
        DType::Uint8 => NdArrayValue::from_vec_u8(offsets.iter().map(|&v| v as u8).collect()),
        DType::Uint16 => NdArrayValue::from_vec_u16(offsets.iter().map(|&v| v as u16).collect()),
        DType::Uint32 => NdArrayValue::from_vec_u32(offsets.iter().map(|&v| v as u32).collect()),
        _ => NdArrayValue::from_vec_u64(offsets),
    };
    reshape(array, shape)
}

fn uniform_values(
    key: &CoreIrValue,
    minval: f64,
    maxval: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<Vec<f64>, CoreIrError> {
    let samples = uniform(key, minval, maxval, shape, dtype)?;
    let host = host(&samples)?;
    Ok(match host.storage() {
        NdArrayStorage::F32(values) => values.iter().map(|&value| value as f64).collect(),
        NdArrayStorage::F64(values) => values.clone(),
        other => {
            return Err(type_error(format!(
                "uniform returned unexpected storage {other:?}"
            )));
        }
    })
}

fn float_array(values: Vec<f64>, dtype: DType) -> NdArrayValue {
    if dtype == DType::Float32 {
        NdArrayValue::from_vec_f32(values.into_iter().map(|value| value as f32).collect())
    } else {
        NdArrayValue::from_vec_f64(values)
    }
}

fn float_storage_bits(dtype: DType) -> Option<(u32, u32, f64, f64)> {
    // (bits, nmant, tiny, epsneg)
    Some(match dtype {
        DType::Float32 => (32, 23, f32::MIN_POSITIVE as f64, f32::EPSILON as f64),
        DType::Float64 => (64, 52, f64::MIN_POSITIVE, f64::EPSILON),
        _ => return None,
    })
}

fn check_float(name: &str, dtype: DType) -> Result<(u32, u32, f64, f64), CoreIrError> {
    float_storage_bits(dtype).ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("dtype argument to `{name}` must be a float dtype, got {dtype}"),
        ))
    })
}

/// `random.exponential`: `-log1p(-u)` with `u ~ U(0, 1)`.
pub fn exponential(
    key: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("exponential", dtype)?;
    let values = uniform_values(key, 0.0, 1.0, shape, dtype)?
        .into_iter()
        .map(|value| -f64::ln_1p(-value))
        .collect();
    reshape(float_array(values, dtype), shape)
}

/// `random.laplace`: `sign(u) * log1p(-|u|)` with `u ~ U(-1 + epsneg, 1)`.
pub fn laplace(
    key: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let (_, _, _, epsneg) = check_float("laplace", dtype)?;
    let values = uniform_values(key, -1.0 + epsneg, 1.0, shape, dtype)?
        .into_iter()
        .map(|value| value.signum() * f64::ln_1p(-value.abs()))
        .collect();
    reshape(float_array(values, dtype), shape)
}

/// `random.logistic`: `log(x) - log1p(-x)` with `x ~ U(tiny, 1)`.
pub fn logistic(
    key: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let (_, _, tiny, _) = check_float("logistic", dtype)?;
    let values = uniform_values(key, tiny, 1.0, shape, dtype)?
        .into_iter()
        .map(|value| value.ln() - f64::ln_1p(-value))
        .collect();
    reshape(float_array(values, dtype), shape)
}

/// `random.cauchy`: `tan(pi * (u - 0.5))` with `u ~ U(eps, 1)`.
pub fn cauchy(
    key: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let (_, _, _, eps) = check_float("cauchy", dtype)?;
    let values = uniform_values(key, eps, 1.0, shape, dtype)?
        .into_iter()
        .map(|value| (std::f64::consts::PI * (value - 0.5)).tan())
        .collect();
    reshape(float_array(values, dtype), shape)
}

/// `random.gumbel`.
///
/// `mode="low"` matches the config default
/// (`use_high_dynamic_range_gumbel=False`); `mode="high"` consumes two
/// uniforms per sample exactly like the source. `mode="highest"` needs the
/// two-word fixed-point path and is rejected explicitly.
pub fn gumbel(
    key: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
    mode: &str,
) -> Result<CoreIrValue, CoreIrError> {
    let (_, nmant, tiny, _) = check_float("gumbel", dtype)?;
    match mode {
        "low" => {
            let values = uniform_values(key, tiny, 1.0, shape, dtype)?
                .into_iter()
                .map(|value| -(-value.ln()).ln())
                .collect();
            reshape(float_array(values, dtype), shape)
        }
        "high" => {
            let mut doubled = vec![2usize];
            doubled.extend_from_slice(shape);
            let samples = uniform_values(key, 0.0, 1.0, &doubled, dtype)?;
            let size: usize = shape.iter().product();
            let n_bits = nmant as f64;
            let mut values = Vec::with_capacity(size);
            for index in 0..size {
                let high = samples[index];
                let low = samples[size + index];
                let x = if high >= 0.5 {
                    high
                } else {
                    high + 2f64.powf(-n_bits) * low
                        + f64::max(2f64.powf(-(2.0 * n_bits + 1.0)), tiny)
                };
                values.push(-(-f64::ln_1p(-x)).ln());
            }
            reshape(float_array(values, dtype), shape)
        }
        other => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("Must provide valid mode for gumbel got: {other}"),
        ))),
    }
}

/// `random.pareto`: `exp(exponential(key) / b)`.
pub fn pareto(
    key: &CoreIrValue,
    b: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("pareto", dtype)?;
    let exponential = exponential(key, shape, dtype)?;
    let host = host(&exponential)?;
    let values: Vec<f64> = match host.storage() {
        NdArrayStorage::F32(values) => values.iter().map(|&value| value as f64).collect(),
        NdArrayStorage::F64(values) => values.clone(),
        other => panic!("exponential returned unexpected storage {other:?}"),
    };
    let values = values.into_iter().map(|value| (value / b).exp()).collect();
    reshape(float_array(values, dtype), shape)
}

/// `random.bernoulli` in the default `mode="low"`: `uniform(key) < p`.
pub fn bernoulli(
    key: &CoreIrValue,
    p: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    // Python returns bool for a scalar probability; the uniform draw still needs a float dtype.
    let uniform_dtype = if dtype == DType::Bool {
        crate::_src::dtypes::default_float_dtype(&crate::_src::abstract_arrays::dtype_config())
    } else {
        check_float("bernoulli", dtype)?;
        dtype
    };
    let values = uniform_values(key, 0.0, 1.0, shape, uniform_dtype)?
        .into_iter()
        .map(|value| value < p)
        .collect();
    let array = NdArrayValue::from_vec_bool(values);
    reshape(array, shape)
}

/// `random.rademacher`: `2 * bernoulli(0.5) - 1` in the output dtype.
pub fn rademacher(
    key: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let samples = bernoulli(key, 0.5, shape, DType::Float64)?;
    let host = host(&samples)?;
    let values: Vec<bool> = match host.storage() {
        NdArrayStorage::Bool(values) => values.clone(),
        other => panic!("bernoulli returned unexpected storage {other:?}"),
    };
    let ints: Vec<i64> = values
        .into_iter()
        .map(|value| if value { 1 } else { -1 })
        .collect();
    let array = match dtype {
        DType::Int8 => NdArrayValue::from_vec_i8(ints.iter().map(|&v| v as i8).collect()),
        DType::Int16 => NdArrayValue::from_vec_i16(ints.iter().map(|&v| v as i16).collect()),
        DType::Int32 => NdArrayValue::from_vec_i32(ints.iter().map(|&v| v as i32).collect()),
        DType::Int64 => NdArrayValue::from_vec_i64(ints),
        other => {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("dtype argument to `rademacher` must be an int dtype, got {other}"),
            )));
        }
    };
    reshape(array, shape)
}

/// `random.normal` in the default `mode="low"`:
/// `sqrt(2) * erfinv(u)` with `u ~ U(nextafter(-1, 0), 1)`, and
/// `(_re + 1j * _im) / sqrt(2)` for complex dtypes (`complex64`/`complex128`).
pub fn normal(
    key: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    if matches!(dtype, DType::Complex64 | DType::Complex128) {
        let real_dtype = if dtype == DType::Complex64 {
            DType::Float32
        } else {
            DType::Float64
        };
        let keys = crate::random::split(key, &[2])?;
        let keys = host(&keys)?;
        let kv: Vec<u32> = match keys.storage() {
            NdArrayStorage::U32(values) => values.clone(),
            other => panic!("split returned non-u32 storage {other:?}"),
        };
        let key_re = Arc::new(NdArrayValue::from_vec_u32(vec![kv[0], kv[1]])) as CoreIrValue;
        let key_im = Arc::new(NdArrayValue::from_vec_u32(vec![kv[2], kv[3]])) as CoreIrValue;
        let re = normal(&key_re, shape, real_dtype)?;
        let im = normal(&key_im, shape, real_dtype)?;
        let re_vals = f64_values_of(&re);
        let im_vals = f64_values_of(&im);
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        let storage = if dtype == DType::Complex64 {
            NdArrayStorage::C64(
                re_vals
                    .into_iter()
                    .zip(im_vals)
                    .map(|(r, i)| {
                        num_complex::Complex32::new((r * inv_sqrt2) as f32, (i * inv_sqrt2) as f32)
                    })
                    .collect(),
            )
        } else {
            NdArrayStorage::C128(
                re_vals
                    .into_iter()
                    .zip(im_vals)
                    .map(|(r, i)| num_complex::Complex64::new(r * inv_sqrt2, i * inv_sqrt2))
                    .collect(),
            )
        };
        let array = NdArrayValue::from_storage(shape.to_vec(), storage)
            .map_err(|error| value_error(error.to_string()))?;
        return Ok(Arc::new(array) as CoreIrValue);
    }
    float_storage_bits(dtype).ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("dtype argument to `normal` must be a float or complex dtype, got {dtype}"),
        ))
    })?;
    let lo = match dtype {
        DType::Float32 => (-1.0f32).next_up() as f64,
        _ => (-1.0f64).next_up(),
    };
    let values = uniform_values(key, lo, 1.0, shape, dtype)?;
    let uniforms = std::sync::Arc::new(float_array(values, dtype)) as CoreIrValue;
    let inverse = crate::scipy::special::erfinv(&uniforms)?;
    let host = host(&inverse)?;
    let normals = match host.storage() {
        NdArrayStorage::F32(values) => values
            .iter()
            .map(|&value| std::f64::consts::SQRT_2 * value as f64)
            .collect(),
        NdArrayStorage::F64(values) => values
            .iter()
            .map(|&value| std::f64::consts::SQRT_2 * value)
            .collect(),
        other => panic!("erfinv returned unexpected storage {other:?}"),
    };
    reshape(float_array(normals, dtype), shape)
}

/// `random.maxwell`: `norm(normal(key, shape + (3,)), axis=-1)`.
pub fn maxwell(
    key: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("maxwell", dtype)?;
    let mut grouped = shape.to_vec();
    grouped.push(3);
    let normals = normal(key, &grouped, dtype)?;
    let host = host(&normals)?;
    let values: Vec<f64> = match host.storage() {
        NdArrayStorage::F32(values) => values.iter().map(|&value| value as f64).collect(),
        NdArrayStorage::F64(values) => values.clone(),
        other => panic!("normal returned unexpected storage {other:?}"),
    };
    let maxwell: Vec<f64> = values
        .as_chunks::<3>()
        .0
        .iter()
        .map(|chunk| (chunk[0] * chunk[0] + chunk[1] * chunk[1] + chunk[2] * chunk[2]).sqrt())
        .collect();
    reshape(float_array(maxwell, dtype), shape)
}

/// `random.truncated_normal` in the default `mode="low"`.
///
/// `√2 * erfinv(uniform(erf(lower/√2), erf(upper/√2)))`, clamped to the open
/// interval `(lower, upper)` after rounding, as in the source. The high/
/// highest modes need the two-word fixed-point path and are rejected
/// explicitly.
pub fn truncated_normal(
    key: &CoreIrValue,
    lower: f64,
    upper: f64,
    shape: &[usize],
    dtype: DType,
    mode: &str,
) -> Result<CoreIrValue, CoreIrError> {
    if !matches!(mode, "low" | "high" | "highest") {
        return Err(value_error(format!(
            "Must provide valid mode for truncated_normal, got: {mode}"
        )));
    }
    check_float("truncated_normal", dtype)?;
    if mode == "highest" {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "truncated_normal mode \"highest\" needs the two-word fixed-point tail path",
        )));
    }
    let sqrt2 = std::f64::consts::SQRT_2;
    let (min_out, max_out) = match dtype {
        DType::Float32 => {
            let lower = lower as f32;
            let upper = upper as f32;
            (lower.next_up() as f64, upper.next_down() as f64)
        }
        _ => (lower.next_up(), upper.next_down()),
    };
    if mode == "high" {
        let bits = fry::random_bits(key, if dtype == DType::Float64 { 64 } else { 32 }, shape)?;
        let bits_h = host(&bits)?;
        let (lo_raw, hi_raw) = if dtype == DType::Float64 {
            (lower, upper)
        } else {
            (lower as f32 as f64, upper as f32 as f64)
        };
        let flip = lo_raw > -hi_raw;
        let (a, b) = if flip { (-hi_raw, -lo_raw) } else { (lo_raw, hi_raw) };
        let ea = so_special::erf(a / sqrt2);
        let eb = so_special::erf(b / sqrt2);
        let qa_l = so_special::erfc(-a / sqrt2);
        let qb_l = so_special::erfc(-b / sqrt2);
        let qa_r = so_special::erfc(a / sqrt2);
        let qb_r = so_special::erfc(b / sqrt2);
        let delta_q = if b <= -1.0 { qb_l - qa_l } else { eb - ea };
        let tiny = if dtype == DType::Float64 {
            f64::MIN_POSITIVE
        } else {
            f32::MIN_POSITIVE as f64
        };
        let mut x_erfs = Vec::with_capacity(bits_h.size());
        match bits_h.storage() {
            NdArrayStorage::U32(ws) => {
                let scale = 2.0f32.powi(-32);
                for &w in ws {
                    let sign_bit = w & 0x8000_0000;
                    let two_k = w << 1;
                    let abs_x = ((two_k | 1) as f32) * scale;
                    let q_s = ((!two_k) as f32) * scale;
                    let s = if sign_bit != 0 { -abs_x } else { abs_x } as f64;
                    let q_sd = q_s as f64;
                    let neg = s < 0.0;
                    let step = (0.5 * q_sd) * delta_q;
                    let q_l = (if neg { qa_l + step } else { qb_l - step }).clamp(tiny, 2.0);
                    let q_r = (if neg { qa_r - step } else { qb_r + step }).clamp(tiny, 2.0);
                    let x_end = if neg { ea + step } else { eb - step };
                    let x_mid = if q_sd < 0.5 {
                        x_end
                    } else {
                        0.5 * (ea + eb) + 0.5 * s * delta_q
                    };
                    let x_erf = if q_l < 0.5 {
                        q_l - 1.0
                    } else if q_r < 0.5 {
                        1.0 - q_r
                    } else {
                        x_mid
                    };
                    x_erfs.push(x_erf);
                }
            }
            NdArrayStorage::U64(ws) => {
                let scale = 2.0f64.powi(-64);
                for &w in ws {
                    let sign_bit = w & 0x8000_0000_0000_0000;
                    let two_k = w << 1;
                    let abs_x = ((two_k | 1) as f64) * scale;
                    let q_sd = ((!two_k) as f64) * scale;
                    let s = if sign_bit != 0 { -abs_x } else { abs_x };
                    let neg = s < 0.0;
                    let step = (0.5 * q_sd) * delta_q;
                    let q_l = (if neg { qa_l + step } else { qb_l - step }).clamp(tiny, 2.0);
                    let q_r = (if neg { qa_r - step } else { qb_r + step }).clamp(tiny, 2.0);
                    let x_end = if neg { ea + step } else { eb - step };
                    let x_mid = if q_sd < 0.5 {
                        x_end
                    } else {
                        0.5 * (ea + eb) + 0.5 * s * delta_q
                    };
                    let x_erf = if q_l < 0.5 {
                        q_l - 1.0
                    } else if q_r < 0.5 {
                        1.0 - q_r
                    } else {
                        x_mid
                    };
                    x_erfs.push(x_erf);
                }
            }
            other => {
                return Err(type_error(format!(
                    "random_bits returned unexpected storage {other:?}"
                )));
            }
        }
        let inputs = std::sync::Arc::new(float_array(x_erfs, dtype)) as CoreIrValue;
        let inverse = crate::scipy::special::erfinv(&inputs)?;
        let host_inverse = host(&inverse)?;
        let mut values: Vec<f64> = match host_inverse.storage() {
            NdArrayStorage::F32(values) => values.iter().map(|&v| sqrt2 * v as f64).collect(),
            NdArrayStorage::F64(values) => values.iter().map(|&v| sqrt2 * v).collect(),
            other => panic!("erfinv returned unexpected storage {other:?}"),
        };
        for v in &mut values {
            if flip {
                *v = -*v;
            }
            *v = v.clamp(min_out, max_out);
        }
        return reshape(float_array(values, dtype), shape);
    }
    let lower_std = std::sync::Arc::new(float_array(vec![lower / sqrt2], dtype)) as CoreIrValue;
    let upper_std = std::sync::Arc::new(float_array(vec![upper / sqrt2], dtype)) as CoreIrValue;
    let a = crate::scipy::special::erf(&lower_std)?;
    let b = crate::scipy::special::erf(&upper_std)?;
    let scalar_value = |array: &CoreIrValue| -> f64 {
        match host(array).map(|host| host.storage().clone()) {
            Ok(NdArrayStorage::F32(values)) => values[0] as f64,
            Ok(NdArrayStorage::F64(values)) => values[0],
            Ok(other) => panic!("erf returned unexpected storage {other:?}"),
            Err(error) => panic!("erf failed: {error:?}"),
        }
    };
    let (a, b) = (scalar_value(&a), scalar_value(&b));
    let uniforms = uniform_values(key, a, b, shape, dtype)?;
    let inputs = std::sync::Arc::new(float_array(uniforms, dtype)) as CoreIrValue;
    let inverse = crate::scipy::special::erfinv(&inputs)?;
    let host_inverse = host(&inverse)?;
    let mut values: Vec<f64> = match host_inverse.storage() {
        NdArrayStorage::F32(values) => values.iter().map(|&value| sqrt2 * value as f64).collect(),
        NdArrayStorage::F64(values) => values.iter().map(|&value| sqrt2 * value).collect(),
        other => panic!("erfinv returned unexpected storage {other:?}"),
    };
    for value in &mut values {
        *value = value.clamp(min_out, max_out);
    }
    reshape(float_array(values, dtype), shape)
}

fn unsigned_width(dtype: DType) -> Option<u32> {
    Some(match dtype {
        DType::Uint8 => 8,
        DType::Uint16 => 16,
        DType::Uint32 => 32,
        DType::Uint64 => 64,
        _ => return None,
    })
}

fn words_of(array: &CoreIrValue) -> Vec<u32> {
    match host(array).map(|host| host.storage().clone()) {
        Ok(NdArrayStorage::U32(values)) => values,
        Ok(other) => panic!("raw bits returned unexpected storage {other:?}"),
        Err(error) => panic!("raw bits failed: {error:?}"),
    }
}

/// `random.bits`: unsigned samples, optionally `num_streams` independent
/// streams (`_raw_bits_to_random_bits` semantics).
pub fn bits(
    key: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
    num_streams: Option<usize>,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let bit_width = unsigned_width(dtype).ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("dtype argument to `bits` must be an unsigned int dtype, got {dtype}"),
        ))
    })?;
    let streams = num_streams.unwrap_or(1);
    if !matches!(streams, 1 | 2 | 4) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("num_streams must be None, 1, 2, or 4, got {streams}"),
        )));
    }
    if streams == 1 {
        return Ok(vec![fry::random_bits(key, bit_width, shape)?]);
    }

    let words_per_stream = if bit_width == 64 { 2 } else { 1 };
    let total_words = streams * words_per_stream;
    let mut words: Vec<u32> = Vec::new();
    if total_words <= 2 {
        let (first, second) = fry::raw_bits(key, shape)?;
        words.extend(words_of(&first));
        words.extend(words_of(&second));
    } else {
        let n_keys = total_words / 2;
        let subkeys = crate::random::split(key, &[n_keys])?;
        let subkey_values = fry::check_key(&subkeys)?;
        for index in 0..n_keys {
            let subkey = std::sync::Arc::new(NdArrayValue::from_vec_u32(vec![
                subkey_values[2 * index],
                subkey_values[2 * index + 1],
            ])) as CoreIrValue;
            let (first, second) = fry::raw_bits(&subkey, shape)?;
            words.extend(words_of(&first));
            words.extend(words_of(&second));
        }
    }

    let size: usize = shape.iter().product();
    let mut out = Vec::with_capacity(streams);
    match bit_width {
        64 => {
            for stream in 0..streams {
                let base = stream * 2 * size;
                let values: Vec<u64> = words[base..base + size]
                    .iter()
                    .zip(words[base + size..base + 2 * size].iter())
                    .map(|(&hi, &lo)| ((hi as u64) << 32) | lo as u64)
                    .collect();
                out.push(reshape(NdArrayValue::from_vec_u64(values), shape)?);
            }
        }
        width => {
            for stream in 0..streams {
                let values = &words[stream * size..stream * size + size];
                let array = match width {
                    8 => NdArrayValue::from_vec_u8(values.iter().map(|&v| v as u8).collect()),
                    16 => NdArrayValue::from_vec_u16(values.iter().map(|&v| v as u16).collect()),
                    _ => NdArrayValue::from_vec_u32(values.to_vec()),
                };
                out.push(reshape(array, shape)?);
            }
        }
    }
    Ok(out)
}

/// `random.key_data`: the physical `uint32` key buffer.
pub fn key_data(key: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let _ = fry::check_key(key)?;
    Ok(std::sync::Arc::clone(key))
}

/// `random.wrap_key_data`: validate a physical `uint32[..., 2]` buffer as a key.
pub fn wrap_key_data(data: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let _ = fry::check_key(data)?;
    Ok(std::sync::Arc::clone(data))
}

fn split_pair(key: [u32; 2]) -> ([u32; 2], [u32; 2]) {
    let array = std::sync::Arc::new(NdArrayValue::from_vec_u32(vec![key[0], key[1]])) as CoreIrValue;
    let split = crate::random::split(&array, &[2]).expect("split of a valid key");
    let values = fry::check_key(&split).expect("split returns keys");
    ([values[0], values[1]], [values[2], values[3]])
}

fn split_triple(key: [u32; 2]) -> ([u32; 2], [u32; 2], [u32; 2]) {
    let array = std::sync::Arc::new(NdArrayValue::from_vec_u32(vec![key[0], key[1]])) as CoreIrValue;
    let split = crate::random::split(&array, &[3]).expect("split of a valid key");
    let values = fry::check_key(&split).expect("split returns keys");
    (
        [values[0], values[1]],
        [values[2], values[3]],
        [values[4], values[5]],
    )
}

fn key_value(key: [u32; 2]) -> CoreIrValue {
    std::sync::Arc::new(NdArrayValue::from_vec_u32(vec![key[0], key[1]])) as CoreIrValue
}

fn uniform_scalar(key: [u32; 2], dtype: DType) -> f64 {
    uniform_values(&key_value(key), 0.0, 1.0, &[], dtype).expect("uniform scalar")[0]
}

fn normal_scalar(key: [u32; 2], dtype: DType) -> f64 {
    let sqrt2 = std::f64::consts::SQRT_2;
    let lo = match dtype {
        DType::Float32 => (-1.0f32).next_up() as f64,
        _ => (-1.0f64).next_up(),
    };
    let u = uniform_values(&key_value(key), lo, 1.0, &[], dtype).expect("uniform scalar")[0];
    let uniforms = std::sync::Arc::new(float_array(vec![u], dtype)) as CoreIrValue;
    let inverse = crate::scipy::special::erfinv(&uniforms).expect("erfinv");
    let value = match host(&inverse).map(|host| host.storage().clone()) {
        Ok(NdArrayStorage::F32(values)) => values[0] as f64,
        Ok(NdArrayStorage::F64(values)) => values[0],
        other => panic!("erfinv returned unexpected storage {other:?}"),
    };
    sqrt2 * value
}

/// `_gamma_one`: Marsaglia-Tsang with the log-space variant.
fn gamma_one(key: [u32; 2], alpha: f64, log_space: bool, dtype: DType) -> f64 {
    let boost_mask = alpha >= 1.0;
    let alpha_orig = alpha;
    let alpha = if boost_mask { alpha } else { alpha + 1.0 };
    let d = alpha - 1.0 / 3.0;
    let c = (1.0 / 3.0) / d.sqrt();
    let squeeze_const = 0.0331;

    let (mut key, subkey) = split_pair(key);
    let (mut x, mut v, mut u) = (0.0f64, 1.0f64, 2.0f64);
    loop {
        let cond = u >= 1.0 - squeeze_const * x * x && u.ln() >= 0.5 * x + d * (1.0 - v + v.ln());
        if !cond {
            break;
        }
        let (next_key, x_key, u_key) = split_triple(key);
        key = next_key;
        let mut probe = x_key;
        loop {
            let (next_probe, sub) = split_pair(probe);
            probe = next_probe;
            let candidate = normal_scalar(sub, dtype);
            let candidate_v = 1.0 + candidate * c;
            x = candidate;
            v = candidate_v;
            if v > 0.0 {
                break;
            }
        }
        u = uniform_scalar(u_key, dtype);
    }

    if log_space {
        // `log_samples = -exponential(subkey) = log1p(-u)`.
        let log_samples = f64::ln_1p(-uniform_scalar(subkey, dtype));
        let log_boost = if boost_mask || log_samples == 0.0 {
            0.0
        } else {
            log_samples / alpha_orig
        };
        d.ln() + 3.0 * v.ln() + log_boost
    } else {
        let samples = 1.0 - uniform_scalar(subkey, dtype);
        let boost = if boost_mask {
            1.0
        } else {
            samples.powf(1.0 / alpha_orig)
        };
        d * v * v * v * boost
    }
}

fn alpha_values(alpha: &CoreIrValue) -> Result<Vec<f64>, CoreIrError> {
    let host = host(alpha)?;
    Ok(match host.storage() {
        NdArrayStorage::F32(values) => values.iter().map(|&value| value as f64).collect(),
        NdArrayStorage::F64(values) => values.clone(),
        other => {
            return Err(type_error(format!(
                "gamma parameters must be floating dtypes, got {other:?}"
            )));
        }
    })
}

fn gamma_samples(
    key: &CoreIrValue,
    alpha: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
    log_space: bool,
) -> Result<Vec<f64>, CoreIrError> {
    check_float("gamma", dtype)?;
    let alphas = alpha_values(alpha)?;
    let size: usize = shape.iter().product();
    let keys = crate::random::split(key, &[size])?;
    let key_values = fry::check_key(&keys)?;
    let mut samples = Vec::with_capacity(size);
    for index in 0..size {
        let key = [key_values[2 * index], key_values[2 * index + 1]];
        samples.push(gamma_one(
            key,
            alphas[index % alphas.len()],
            log_space,
            dtype,
        ));
    }
    Ok(samples)
}

/// `random.gamma`.
pub fn gamma(
    key: &CoreIrValue,
    alpha: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let samples = gamma_samples(key, alpha, shape, dtype, false)?;
    reshape(float_array(samples, dtype), shape)
}

/// `random.loggamma`.
pub fn loggamma(
    key: &CoreIrValue,
    alpha: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let samples = gamma_samples(key, alpha, shape, dtype, true)?;
    reshape(float_array(samples, dtype), shape)
}

/// `random.chisquare` (`method="exact"`): `2 * gamma(df / 2)`.
pub fn chisquare(
    key: &CoreIrValue,
    df: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let half = std::sync::Arc::new(float_array(vec![df / 2.0], dtype)) as CoreIrValue;
    let samples = gamma(key, &half, shape, dtype)?;
    let values = match host(&samples).map(|host| host.storage().clone()) {
        Ok(NdArrayStorage::F32(values)) => values.iter().map(|&value| 2.0 * value as f64).collect(),
        Ok(NdArrayStorage::F64(values)) => values.iter().map(|&value| 2.0 * value).collect(),
        other => panic!("gamma returned unexpected storage {other:?}"),
    };
    reshape(float_array(values, dtype), shape)
}

/// `random.t`: `normal * sqrt((df / 2) / gamma(df / 2))`.
pub fn t(
    key: &CoreIrValue,
    df: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("t", dtype)?;
    let values = fry::check_key(key)?;
    let (key_n, key_g) = split_pair([values[0], values[1]]);
    let normals = normal(&key_value(key_n), shape, dtype)?;
    let half = std::sync::Arc::new(float_array(vec![df / 2.0], dtype)) as CoreIrValue;
    let gammas = gamma(&key_value(key_g), &half, shape, dtype)?;
    let normals = match host(&normals).map(|host| host.storage().clone()) {
        Ok(NdArrayStorage::F32(values)) => {
            values.iter().map(|&value| value as f64).collect::<Vec<_>>()
        }
        Ok(NdArrayStorage::F64(values)) => values.clone(),
        other => panic!("normal returned unexpected storage {other:?}"),
    };
    let gammas = match host(&gammas).map(|host| host.storage().clone()) {
        Ok(NdArrayStorage::F32(values)) => {
            values.iter().map(|&value| value as f64).collect::<Vec<_>>()
        }
        Ok(NdArrayStorage::F64(values)) => values.clone(),
        other => panic!("gamma returned unexpected storage {other:?}"),
    };
    let half_df = df / 2.0;
    let samples = normals
        .iter()
        .zip(gammas.iter())
        .map(|(&normal, &gamma)| normal * (half_df / gamma).sqrt())
        .collect();
    reshape(float_array(samples, dtype), shape)
}

/// `random.beta`: normalize the exponentiated log-gamma draws.
pub fn beta(
    key: &CoreIrValue,
    a: f64,
    b: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("beta", dtype)?;
    let values = fry::check_key(key)?;
    let (key_a, key_b) = split_pair([values[0], values[1]]);
    let a_array = std::sync::Arc::new(float_array(vec![a], dtype)) as CoreIrValue;
    let b_array = std::sync::Arc::new(float_array(vec![b], dtype)) as CoreIrValue;
    let log_a = loggamma(&key_value(key_a), &a_array, shape, dtype)?;
    let log_b = loggamma(&key_value(key_b), &b_array, shape, dtype)?;
    let log_a = match host(&log_a).map(|host| host.storage().clone()) {
        Ok(NdArrayStorage::F32(values)) => {
            values.iter().map(|&value| value as f64).collect::<Vec<_>>()
        }
        Ok(NdArrayStorage::F64(values)) => values.clone(),
        other => panic!("loggamma returned unexpected storage {other:?}"),
    };
    let log_b = match host(&log_b).map(|host| host.storage().clone()) {
        Ok(NdArrayStorage::F32(values)) => {
            values.iter().map(|&value| value as f64).collect::<Vec<_>>()
        }
        Ok(NdArrayStorage::F64(values)) => values.clone(),
        other => panic!("loggamma returned unexpected storage {other:?}"),
    };
    let samples = log_a
        .iter()
        .zip(log_b.iter())
        .map(|(&left, &right)| {
            let max = left.max(right);
            let scaled_left = (left - max).exp();
            let scaled_right = (right - max).exp();
            scaled_left / (scaled_left + scaled_right)
        })
        .collect();
    reshape(float_array(samples, dtype), shape)
}

/// `random.dirichlet`: softmax over the log-gamma draws of the trailing axis.
pub fn dirichlet(
    key: &CoreIrValue,
    alpha: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("dirichlet", dtype)?;
    let alpha_shape = host(alpha)?.shape().to_vec();
    if alpha_shape.is_empty() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "dirichlet requires alpha.ndim >= 1",
        )));
    }
    let last = *alpha_shape.last().expect("non-empty alpha shape");
    let mut out_shape = shape.to_vec();
    out_shape.push(last);
    let samples = loggamma(key, alpha, &out_shape, dtype)?;
    let values = match host(&samples).map(|host| host.storage().clone()) {
        Ok(NdArrayStorage::F32(values)) => {
            values.iter().map(|&value| value as f64).collect::<Vec<_>>()
        }
        Ok(NdArrayStorage::F64(values)) => values.clone(),
        other => panic!("loggamma returned unexpected storage {other:?}"),
    };
    // Softmax along the last axis.
    let mut normalized = Vec::with_capacity(values.len());
    for chunk in values.chunks(last) {
        let max = chunk.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exponentials: Vec<f64> = chunk.iter().map(|&value| (value - max).exp()).collect();
        let total: f64 = exponentials.iter().sum();
        normalized.extend(exponentials.into_iter().map(|value| value / total));
    }
    reshape(float_array(normalized, dtype), &out_shape)
}

fn lgamma_f32(value: f32) -> f64 {
    let array = NdArrayValue::from_vec_f32(vec![value]);
    let result = crate::_src::lax_reference::lgamma(&array).expect("lgamma");
    match result.storage() {
        NdArrayStorage::F32(values) => values[0] as f64,
        other => panic!("lgamma returned unexpected storage {other:?}"),
    }
}

/// `_poisson_knuth`: Knuth's product-of-uniforms algorithm.
fn poisson_knuth(key: [u32; 2], lam: f64, dtype: DType) -> i64 {
    let max_iters = match dtype {
        DType::Int32 => i32::MAX as i64,
        DType::Int64 => i64::MAX,
        DType::Int8 => i8::MAX as i64,
        DType::Int16 => i16::MAX as i64,
        _ => i32::MAX as i64,
    };
    let mut rng = key;
    let mut log_prod = 0.0f64;
    let mut k: i64 = 0;
    let mut iteration: i64 = 0;
    while log_prod > -lam && iteration < max_iters {
        let (next_rng, subkey) = split_pair(rng);
        rng = next_rng;
        if log_prod > -lam {
            k += 1;
        }
        let u = uniform_scalar(subkey, DType::Float32);
        log_prod += u.ln();
        iteration += 1;
    }
    k - 1
}

/// `_poisson_rejection`: Hormann's transformed rejection.
fn poisson_rejection(key: [u32; 2], lam: f64, dtype: DType) -> i64 {
    let log_lam = lam.ln();
    let b = 0.931 + 2.53 * lam.sqrt();
    let a = -0.059 + 0.02483 * b;
    let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    let v_r = 0.9277 - 3.6224 / (b - 2.0);
    let max_iters = match dtype {
        DType::Int32 => i32::MAX as i64,
        DType::Int64 => i64::MAX,
        DType::Int8 => i8::MAX as i64,
        DType::Int16 => i16::MAX as i64,
        _ => i32::MAX as i64,
    };
    let mut key = key;
    let mut iteration = 0i64;
    loop {
        if iteration >= max_iters {
            return -1;
        }
        let (next_key, subkey_0, subkey_1) = split_triple(key);
        key = next_key;
        let u = uniform_scalar(subkey_0, DType::Float32) - 0.5;
        let v = uniform_scalar(subkey_1, DType::Float32);
        let u_shifted = 0.5 - u.abs();
        let k = ((2.0 * a / u_shifted + b) * u + lam + 0.43).floor();
        let s = (v * inv_alpha / (a / (u_shifted * u_shifted) + b)).ln();
        let t = -lam + k * log_lam - lgamma_f32((k + 1.0) as f32);
        let accept1 = u_shifted >= 0.07 && v <= v_r;
        let reject = k < 0.0 || (u_shifted < 0.013 && v > u_shifted);
        let accept = accept1 || (!reject && s <= t);
        iteration += 1;
        if accept {
            return k as i64;
        }
    }
}

/// `random.poisson` (`method="exact"`): Knuth for `lam < 10`, Hormann
/// rejection above it, and zero for `lam == 0`.
pub fn poisson(
    key: &CoreIrValue,
    lam: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let bits = dtype_bits(dtype).ok_or_else(|| {
        type_error(format!(
            "random_poisson requires an integer dtype, got {dtype}"
        ))
    })?;
    if !bits.1 {
        return Err(type_error(format!(
            "random_poisson requires an integer dtype, got {dtype}"
        )));
    }
    // `_poisson` converts `lam` to float32.
    let lam = lam as f32 as f64;
    let size: usize = shape.iter().product();
    let keys = crate::random::split(key, &[size])?;
    let key_values = fry::check_key(&keys)?;
    let mut samples = Vec::with_capacity(size);
    for index in 0..size {
        let sample_key = [key_values[2 * index], key_values[2 * index + 1]];
        let value = if lam == 0.0 {
            0
        } else if !lam.is_finite() || lam < 10.0 {
            poisson_knuth(sample_key, lam, dtype)
        } else {
            poisson_rejection(sample_key, lam, dtype)
        };
        samples.push(value);
    }
    let array = match dtype {
        DType::Int8 => NdArrayValue::from_vec_i8(samples.iter().map(|&v| v as i8).collect()),
        DType::Int16 => NdArrayValue::from_vec_i16(samples.iter().map(|&v| v as i16).collect()),
        DType::Int32 => NdArrayValue::from_vec_i32(samples.iter().map(|&v| v as i32).collect()),
        _ => NdArrayValue::from_vec_i64(samples),
    };
    reshape(array, shape)
}

/// `_shuffle`: repeated random-key stable sorts along `axis`, with
/// tjablin@'s round count.
pub fn shuffle(
    key: &CoreIrValue,
    x: &CoreIrValue,
    axis: usize,
) -> Result<CoreIrValue, CoreIrError> {
    let array = host(x)?.clone();
    let shape = array.shape().to_vec();
    let size = array.size();
    let axis_len = shape[axis];
    let rest: usize = size.checked_div(axis_len).unwrap_or(0);
    let keys = fry::check_key(key)?;
    let mut key = [keys[0], keys[1]];

    // Move `axis` to the front and collapse the remaining axes so each
    // "column" is an independent slice along `axis`.
    let mut order: Vec<usize> = vec![axis];
    order.extend((0..shape.len()).filter(|&dim| dim != axis));
    let mut inverse = vec![0usize; shape.len()];
    for (position, &dim) in order.iter().enumerate() {
        inverse[dim] = position;
    }
    let mut front = array
        .transpose(Some(&order))
        .map_err(|error| value_error(error.to_string()))?
        .reshape(&[axis_len as isize, rest as isize])
        .map_err(|error| value_error(error.to_string()))?;

    let exponent = 3.0;
    let uint32max = u32::MAX as f64;
    let num_rounds = ((exponent * (size.max(1) as f64).ln()) / uint32max.ln())
        .ceil()
        .max(0.0) as usize;
    for _ in 0..num_rounds {
        let (next_key, subkey) = split_pair(key);
        key = next_key;
        let bits = fry::random_bits(&key_value(subkey), 32, &[axis_len, rest])?;
        let sort_keys = match host(&bits).map(|host| host.storage().clone()) {
            Ok(NdArrayStorage::U32(values)) => values,
            other => panic!("random_bits returned unexpected storage {other:?}"),
        };
        let mut columns = Vec::with_capacity(rest);
        for column_index in 0..rest {
            let column = front
                .take(&[column_index as i64], 1)
                .map_err(|error| value_error(error.to_string()))?;
            let mut indices: Vec<usize> = (0..axis_len).collect();
            indices.sort_by_key(|&position| sort_keys[position * rest + column_index]);
            let indices: Vec<i64> = indices.into_iter().map(|index| index as i64).collect();
            columns.push(
                column
                    .take(&indices, 0)
                    .map_err(|error| value_error(error.to_string()))?,
            );
        }
        front =
            NdArrayValue::concatenate(&columns, 1).map_err(|error| value_error(error.to_string()))?;
    }

    let mut restored_shape = vec![axis_len];
    restored_shape.extend(
        shape
            .iter()
            .enumerate()
            .filter(|(dim, _)| *dim != axis)
            .map(|(_, &dim)| dim),
    );
    let restored = front
        .reshape(
            &restored_shape
                .iter()
                .map(|&dim| dim as isize)
                .collect::<Vec<_>>(),
        )
        .map_err(|error| value_error(error.to_string()))?
        .transpose(Some(&inverse))
        .map_err(|error| value_error(error.to_string()))?;
    Ok(Arc::new(restored) as CoreIrValue)
}

/// `random.permutation`.
pub fn permutation(
    key: &CoreIrValue,
    x: &CoreIrValue,
    axis: usize,
    independent: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let array = host(x)?;
    let ndim = array.shape().len();
    if axis >= ndim {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("axis {axis} is out of bounds for array of dimension {ndim}"),
        )));
    }
    if independent || ndim == 1 {
        return shuffle(key, x, axis);
    }
    let length = array.shape()[axis];
    let arange: CoreIrValue = Arc::new(NdArrayValue::from_vec_i32(
        (0..length).map(|index| index as i32).collect(),
    ));
    let shuffled = shuffle(key, &arange, 0)?;
    let indices: Vec<i64> = match host(&shuffled).map(|host| host.storage().clone()) {
        Ok(NdArrayStorage::I32(values)) => values.iter().map(|&value| value as i64).collect(),
        other => panic!("arange shuffle returned unexpected storage {other:?}"),
    };
    let result = array
        .take(&indices, axis)
        .map_err(|error| value_error(error.to_string()))?;
    Ok(Arc::new(result) as CoreIrValue)
}

fn i32_data(array: &NdArrayValue) -> Vec<i64> {
    match array.storage() {
        NdArrayStorage::I32(values) => values.iter().map(|&value| value as i64).collect(),
        NdArrayStorage::I64(values) => values.clone(),
        other => panic!("expected integer storage, got {other:?}"),
    }
}

/// `random.choice` returning the drawn values (or indices when `population` is
/// `None`).
///
/// `population` is the array to sample from (`a` when it is an array);
/// `n_inputs` is its size along `axis` (or the integer `a`). `shape` is the
/// number of draws, `p` an optional probability vector.
pub fn choice(
    key: &CoreIrValue,
    population: Option<&CoreIrValue>,
    n_inputs: usize,
    shape: &[usize],
    replace: bool,
    p: Option<&[f64]>,
    mode: &str,
) -> Result<CoreIrValue, CoreIrError> {
    let dtype = jax_numpy_int();
    let n_draws: usize = shape.iter().product();
    if n_draws == 0 {
        if let Some(pop) = population {
            let pop_h = host(pop)?;
            let mut out_shape = shape.to_vec();
            if !pop_h.shape().is_empty() {
                out_shape.extend_from_slice(&pop_h.shape()[1..]);
            }
            let empty_storage = crate::_src::ndarray_host::nums_to_storage(&[], pop_h.dtype());
            let arr = NdArrayValue::from_storage(out_shape, empty_storage)
                .map_err(|error| value_error(error.to_string()))?;
            return Ok(Arc::new(arr) as CoreIrValue);
        }
        return reshape(NdArrayValue::from_vec_i32(Vec::new()), shape);
    }
    if n_inputs == 0 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "a must be greater than 0 unless no samples are taken",
        )));
    }
    if !replace && n_draws > n_inputs {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "Cannot take a larger sample (size {n_draws}) than population (size {n_inputs}) \
                 when 'replace=False'"
            ),
        )));
    }

    let indices: Vec<i64> = match p {
        None => {
            if replace {
                let drawn = randint(key, 0, n_inputs as i64, shape, dtype)?;
                i32_data(host(&drawn)?)
            } else {
                let arange: CoreIrValue = Arc::new(NdArrayValue::from_vec_i32(
                    (0..n_inputs).map(|index| index as i32).collect(),
                ));
                let permuted = permutation(key, &arange, 0, false)?;
                i32_data(host(&permuted)?)[..n_draws].to_vec()
            }
        }
        Some(probabilities) => {
            if probabilities.len() != n_inputs {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "p must be None or a 1D vector with the same size as a.shape[axis]. \
                         p has shape ({},) and a.shape[axis] is {n_inputs}.",
                        probabilities.len()
                    ),
                )));
            }
            if replace {
                let mut cumulative = Vec::with_capacity(n_inputs);
                let mut total = 0.0;
                for &probability in probabilities {
                    total += probability;
                    cumulative.push(total);
                }
                let uniforms = uniform_values(key, 0.0, 1.0, shape, DType::Float64)?;
                uniforms
                    .into_iter()
                    .map(|value| {
                        let target = total * (1.0 - value);
                        // `jnp.searchsorted` default side is "left".
                        cumulative.partition_point(|&entry| entry < target) as i64
                    })
                    .collect()
            } else {
                let g = gumbel(key, &[n_inputs], DType::Float64, mode)?;
                let gumbel_values = f64_values_of(&g);
                let mut scores: Vec<(f64, usize)> = gumbel_values
                    .iter()
                    .zip(probabilities.iter())
                    .enumerate()
                    .map(|(index, (&gumbel, &probability))| (gumbel + probability.ln(), index))
                    .collect();
                scores.sort_by(|left, right| {
                    right
                        .0
                        .partial_cmp(&left.0)
                        .expect("gumbel scores are finite")
                });
                scores[..n_draws]
                    .iter()
                    .map(|&(_, index)| index as i64)
                    .collect()
            }
        }
    };

    match population {
        None => reshape(
            NdArrayValue::from_vec_i32(indices.iter().map(|&index| index as i32).collect()),
            shape,
        ),
        Some(population) => {
            let population_host = host(population)?;
            let mut out_shape = shape.to_vec();
            out_shape.extend_from_slice(&population_host.shape()[1..]);
            let taken = population_host
                .take(&indices, 0)
                .map_err(|error| value_error(error.to_string()))?;
            reshape(taken, &out_shape)
        }
    }
}

fn jax_numpy_int() -> DType {
    DType::Int32
}

fn f64_values_of(value: &CoreIrValue) -> Vec<f64> {
    match host(value).map(|host| host.storage().clone()) {
        Ok(NdArrayStorage::F32(values)) => values.iter().map(|&value| value as f64).collect(),
        Ok(NdArrayStorage::F64(values)) => values,
        other => panic!("expected float storage, got {other:?}"),
    }
}

/// Flat index into an operand whose batch shape broadcasts against `batch`.
fn broadcast_index(flat: usize, batch: &[usize], operand: &[usize]) -> usize {
    if operand.is_empty() {
        return 0;
    }
    let mut remaining = flat;
    let mut indices = vec![0usize; batch.len()];
    for position in (0..batch.len()).rev() {
        let dim = batch[position];
        indices[position] = if dim == 0 { 0 } else { remaining % dim };
        remaining /= dim.max(1);
    }
    let mut operand_index = 0usize;
    let offset = batch.len() - operand.len();
    for (position, &dim) in operand.iter().enumerate() {
        let index = if dim == 1 {
            0
        } else {
            indices[offset + position]
        };
        operand_index = operand_index * dim.max(1) + index;
    }
    operand_index
}

fn cholesky(matrix: &[f64], n: usize) -> Vec<f64> {
    let mut lower = vec![0.0; n * n];
    for row in 0..n {
        for column in 0..=row {
            let mut sum = matrix[row * n + column];
            for k in 0..column {
                sum -= lower[row * n + k] * lower[column * n + k];
            }
            if row == column {
                lower[row * n + column] = sum.max(0.0).sqrt();
            } else {
                let pivot = lower[column * n + column];
                lower[row * n + column] = if pivot == 0.0 { 0.0 } else { sum / pivot };
            }
        }
    }
    lower
}

/// `random.multivariate_normal` supporting `cholesky`, `svd`, and `eigh`.
pub fn multivariate_normal(
    key: &CoreIrValue,
    mean: &CoreIrValue,
    cov: &CoreIrValue,
    shape: Option<&[usize]>,
    dtype: DType,
    method: &str,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("multivariate_normal", dtype)?;
    if !matches!(method, "svd" | "eigh" | "cholesky") {
        return Err(value_error(
            "method must be one of {'svd', 'eigh', 'cholesky'}",
        ));
    }
    let mean_host = host(mean)?;
    let cov_host = host(cov)?;
    let mean_shape = mean_host.shape().to_vec();
    let cov_shape = cov_host.shape().to_vec();
    if mean_shape.is_empty() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "multivariate_normal requires mean.ndim >= 1, got mean.ndim == {}",
                mean_shape.len()
            ),
        )));
    }
    if cov_shape.len() < 2 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "multivariate_normal requires cov.ndim >= 2, got cov.ndim == {}",
                cov_shape.len()
            ),
        )));
    }
    let n = *mean_shape.last().expect("non-empty mean shape");
    if cov_shape[cov_shape.len() - 2..] != [n, n] {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "multivariate_normal requires cov.shape == (..., n, n) for n={n}, but got \
                 cov.shape == {cov_shape:?}."
            ),
        )));
    }
    let mean_batch: Vec<usize> = mean_shape[..mean_shape.len() - 1].to_vec();
    let cov_batch: Vec<usize> = cov_shape[..cov_shape.len() - 2].to_vec();
    let batch_shape = match shape {
        Some(shape) => shape.to_vec(),
        None => crate::_src::ndarray_host::broadcast_shapes(&mean_batch, &cov_batch)
            .map_err(|error| value_error(error.to_string()))?,
    };
    // `_check_shape` requires the requested shape to broadcast with the
    // parameter batch shapes, not to equal them.
    let parameter_batch = crate::_src::ndarray_host::broadcast_shapes(&mean_batch, &cov_batch)
        .map_err(|error| value_error(error.to_string()))?;
    let combined = crate::_src::ndarray_host::broadcast_shapes(&batch_shape, &parameter_batch)
        .map_err(|error| value_error(error.to_string()))?;
    if combined != batch_shape {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "normal got parameter shape {parameter_batch:?}, but requested shape \
                 {batch_shape:?}"
            ),
        )));
    }

    let batch: usize = batch_shape.iter().product();
    let mean_values = f64_values_of(mean);
    let cov_values = f64_values_of(cov);
    let mean_count = mean_values.len() / n;
    let cov_count = cov_values.len() / (n * n);

    let mut out_shape = batch_shape.clone();
    out_shape.push(n);
    let normals = normal(key, &out_shape, dtype)?;
    let normal_values = f64_values_of(&normals);

    let _ = (mean_count, cov_count);
    let mut samples = Vec::with_capacity(batch * n);
    for index in 0..batch {
        let mean_index = broadcast_index(index, &batch_shape, &mean_batch);
        let cov_index = broadcast_index(index, &batch_shape, &cov_batch);
        let mu = &mean_values[mean_index * n..mean_index * n + n];
        let matrix = &cov_values[cov_index * n * n..cov_index * n * n + n * n];
        let factor = match method {
            "svd" => {
                let (u, s, _) = crate::_src::linalg_adapter::thin_svd(matrix, n, n)
                    .expect("faer thin_svd converges");
                let mut f = vec![0.0; n * n];
                for r in 0..n {
                    for c in 0..n {
                        f[r * n + c] = u[r * n + c] * s[c].max(0.0).sqrt();
                    }
                }
                f
            }
            "eigh" => {
                let (w, v) = crate::_src::linalg_adapter::self_adjoint_eigen(matrix, n)
                    .expect("faer self_adjoint_eigen converges");
                let mut f = vec![0.0; n * n];
                for r in 0..n {
                    for c in 0..n {
                        f[r * n + c] = v[r * n + c] * w[c].max(0.0).sqrt();
                    }
                }
                f
            }
            _ => cholesky(matrix, n),
        };
        let z = &normal_values[index * n..index * n + n];
        for row in 0..n {
            let mut value = mu[row];
            let cols = if method == "cholesky" { row + 1 } else { n };
            for column in 0..cols {
                value += factor[row * n + column] * z[column];
            }
            samples.push(value);
        }
    }
    reshape(float_array(samples, dtype), &out_shape)
}

fn int_or_float_array(values: Vec<f64>, dtype: DType, name: &str) -> Result<NdArrayValue, CoreIrError> {
    Ok(match dtype {
        DType::Float32 => NdArrayValue::from_vec_f32(values.into_iter().map(|v| v as f32).collect()),
        DType::Float64 => NdArrayValue::from_vec_f64(values),
        DType::Int8 => NdArrayValue::from_vec_i8(values.into_iter().map(|v| v as i8).collect()),
        DType::Int16 => NdArrayValue::from_vec_i16(values.into_iter().map(|v| v as i16).collect()),
        DType::Int32 => NdArrayValue::from_vec_i32(values.into_iter().map(|v| v as i32).collect()),
        DType::Int64 => NdArrayValue::from_vec_i64(values.into_iter().map(|v| v as i64).collect()),
        other => {
            return Err(value_error(format!(
                "dtype argument to `{name}` must be a float or signed int dtype, got {other}"
            )));
        }
    })
}

/// `random.categorical`: Gumbel-max sampling along `axis` of `logits`.
pub fn categorical(
    key: &CoreIrValue,
    logits: &CoreIrValue,
    axis: isize,
    shape: Option<&[usize]>,
) -> Result<CoreIrValue, CoreIrError> {
    let logits_host = host(logits)?;
    let logits_shape = logits_host.shape();
    let ndim = logits_shape.len();
    if ndim == 0 {
        return Err(value_error("categorical requires logits.ndim >= 1"));
    }
    let ax_signed = if axis < 0 { ndim as isize + axis } else { axis };
    if ax_signed < 0 || ax_signed >= ndim as isize {
        return Err(value_error(format!(
            "axis {axis} is out of bounds for logits of dimension {ndim}"
        )));
    }
    let ax = ax_signed as usize;
    let num_categories = logits_shape[ax];
    if num_categories == 0 {
        return Err(value_error(
            "categorical requires a non-empty category axis",
        ));
    }
    let mut batch_shape: Vec<usize> = logits_shape
        .iter()
        .enumerate()
        .filter(|&(dim, _)| dim != ax)
        .map(|(_, &size)| size)
        .collect();
    let out_shape = match shape {
        None => batch_shape.clone(),
        Some(requested) => {
            let combined = crate::_src::ndarray_host::broadcast_shapes(requested, &batch_shape)
                .map_err(|e| value_error(e.to_string()))?;
            if combined != requested {
                return Err(value_error(format!(
                    "categorical got logits batch shape {batch_shape:?}, which cannot broadcast to requested shape {requested:?}"
                )));
            }
            requested.to_vec()
        }
    };
    let mut perm: Vec<usize> = (0..ndim).filter(|&dim| dim != ax).collect();
    perm.push(ax);
    let moved = logits_host
        .transpose(Some(&perm))
        .map_err(|e| value_error(e.to_string()))?;
    let logits_vals: Vec<f64> = crate::_src::ndarray_host::storage_to_nums(moved.storage())
        .into_iter()
        .map(crate::_src::ndarray_host::num_to_f64)
        .collect();
    let mut gumbel_shape = out_shape.clone();
    gumbel_shape.push(num_categories);
    let g = gumbel(key, &gumbel_shape, DType::Float64, "low")?;
    let g_vals = f64_values_of(&g);
    let out_size: usize = out_shape.iter().product();
    let mut indices = Vec::with_capacity(out_size);
    if batch_shape.is_empty() {
        batch_shape.push(1);
    }
    for flat in 0..out_size {
        let b_idx = if logits_shape.len() == 1 {
            0
        } else {
            broadcast_index(flat, &out_shape, &batch_shape)
        };
        let l_slice = &logits_vals[b_idx * num_categories..(b_idx + 1) * num_categories];
        let g_slice = &g_vals[flat * num_categories..(flat + 1) * num_categories];
        let mut best_idx = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for c in 0..num_categories {
            let score = l_slice[c] + g_slice[c];
            if score > best_val {
                best_val = score;
                best_idx = c;
            }
        }
        indices.push(best_idx as i32);
    }
    reshape(NdArrayValue::from_vec_i32(indices), &out_shape)
}

/// `random.weibull_min`: `scale * (-ln(1 - U))^(1 / concentration)`.
pub fn weibull_min(
    key: &CoreIrValue,
    scale: f64,
    concentration: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("weibull_min", dtype)?;
    let inv_c = 1.0 / concentration;
    let values = uniform_values(key, 0.0, 1.0, shape, dtype)?
        .into_iter()
        .map(|u| scale * (-f64::ln_1p(-u)).powf(inv_c))
        .collect();
    reshape(float_array(values, dtype), shape)
}

/// `random.rayleigh`: `scale * sqrt(-2 * ln(1 - U))`.
pub fn rayleigh(
    key: &CoreIrValue,
    scale: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("rayleigh", dtype)?;
    let values = uniform_values(key, 0.0, 1.0, shape, dtype)?
        .into_iter()
        .map(|u| scale * (-2.0 * f64::ln_1p(-u)).sqrt())
        .collect();
    reshape(float_array(values, dtype), shape)
}

/// `random.lognormal`: `exp(sigma * normal(key, shape, dtype))`.
pub fn lognormal(
    key: &CoreIrValue,
    sigma: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("lognormal", dtype)?;
    let z = normal(key, shape, dtype)?;
    let values = f64_values_of(&z)
        .into_iter()
        .map(|v| (sigma * v).exp())
        .collect();
    reshape(float_array(values, dtype), shape)
}

/// `random.geometric`: 1-based geometric trials via inverse CDF `floor(ln(1 - U) / ln(1 - p)) + 1`.
pub fn geometric(
    key: &CoreIrValue,
    p: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let bits = dtype_bits(dtype).ok_or_else(|| {
        type_error(format!(
            "dtype argument to `geometric` must be an integer dtype, got {dtype}"
        ))
    })?;
    if !bits.1 {
        return Err(type_error(format!(
            "dtype argument to `geometric` must be a signed integer dtype, got {dtype}"
        )));
    }
    if !(p > 0.0 && p <= 1.0) {
        return Err(value_error(format!(
            "geometric requires 0 < p <= 1, got p={p}"
        )));
    }
    let size: usize = shape.iter().product();
    let samples: Vec<i64> = if p == 1.0 {
        let _ = single_key(key)?;
        vec![1i64; size]
    } else {
        let denom = f64::ln_1p(-p);
        uniform_values(key, 0.0, 1.0, shape, DType::Float64)?
            .into_iter()
            .map(|u| (f64::ln_1p(-u) / denom).floor() as i64 + 1)
            .collect()
    };
    let array = match dtype {
        DType::Int8 => NdArrayValue::from_vec_i8(samples.iter().map(|&v| v as i8).collect()),
        DType::Int16 => NdArrayValue::from_vec_i16(samples.iter().map(|&v| v as i16).collect()),
        DType::Int32 => NdArrayValue::from_vec_i32(samples.iter().map(|&v| v as i32).collect()),
        _ => NdArrayValue::from_vec_i64(samples),
    };
    reshape(array, shape)
}

/// Exact single Binomial(n, p) draw: BINV for `n * p < 10`, Hormann BTRS for `n * p >= 10`.
fn binomial_one(key: [u32; 2], n: f64, p: f64) -> f64 {
    let n = n.floor();
    if n <= 0.0 || p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return n;
    }
    let flipped = p > 0.5;
    let p_eff = if flipped { 1.0 - p } else { p };
    let draw = if n * p_eff < 10.0 {
        let q = 1.0 - p_eff;
        let r = p_eff / q;
        let g = (n + 1.0) * r;
        let mut u = uniform_scalar(key, DType::Float64);
        let mut f = q.powf(n);
        let mut k = 0.0_f64;
        while u > f && k < n {
            u -= f;
            k += 1.0;
            f *= g / k - r;
            if f <= 0.0 {
                break;
            }
        }
        k
    } else {
        use statrs::function::gamma::ln_gamma;
        let spq = (n * p_eff * (1.0 - p_eff)).sqrt();
        let b = 1.15 + 2.53 * spq;
        let a = -0.0873 + 0.0248 * b + 0.01 * p_eff;
        let c = n * p_eff + 0.5;
        let v_r = 0.92 - 4.2 / b;
        let alpha = (2.83 + 5.1 / b) * spq;
        let lpq = (p_eff / (1.0 - p_eff)).ln();
        let m = ((n + 1.0) * p_eff).floor();
        let h = ln_gamma(m + 1.0) + ln_gamma(n - m + 1.0);
        let mut rng = key;
        loop {
            let (next_rng, k_u, k_v) = split_triple(rng);
            rng = next_rng;
            let u = uniform_scalar(k_u, DType::Float64) - 0.5;
            let v = uniform_scalar(k_v, DType::Float64);
            let us = 0.5 - u.abs();
            let k = ((2.0 * a / us + b) * u + c).floor();
            if k < 0.0 || k > n {
                continue;
            }
            if us >= 0.07 && v <= v_r {
                break k;
            }
            let lhs = (v * alpha / (a / (us * us) + b)).ln();
            let rhs = h - ln_gamma(k + 1.0) - ln_gamma(n - k + 1.0) + (k - m) * lpq;
            if lhs <= rhs {
                break k;
            }
        }
    };
    if flipped { n - draw } else { draw }
}

/// `random.binomial`: exact Binomial(n, p) sampler (BINV + Hormann BTRS).
pub fn binomial(
    key: &CoreIrValue,
    n: f64,
    p: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    if !(0.0..=1.0).contains(&p) || n < 0.0 || !n.is_finite() {
        return Err(value_error(format!(
            "binomial requires finite n >= 0 and 0 <= p <= 1, got n={n}, p={p}"
        )));
    }
    let size: usize = shape.iter().product();
    let keys = crate::random::split(key, &[size])?;
    let key_values = fry::check_key(&keys)?;
    let mut samples = Vec::with_capacity(size);
    for index in 0..size {
        let sk = [key_values[2 * index], key_values[2 * index + 1]];
        samples.push(binomial_one(sk, n, p));
    }
    let array = int_or_float_array(samples, dtype, "binomial")?;
    reshape(array, shape)
}

/// `random.multinomial`: conditional binomial stick-breaking sampler.
/// `shape` specifies the optional batch shape; output shape is `batch_shape + [k]`.
pub fn multinomial(
    key: &CoreIrValue,
    n: i64,
    p: &CoreIrValue,
    shape: Option<&[usize]>,
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    if n < 0 {
        return Err(value_error(format!(
            "multinomial requires n >= 0, got n={n}"
        )));
    }
    let p_host = host(p)?;
    let p_shape = p_host.shape();
    if p_shape.is_empty() {
        return Err(value_error("multinomial requires p.ndim >= 1"));
    }
    let k = *p_shape.last().expect("non-empty p shape");
    if k == 0 {
        return Err(value_error(
            "multinomial requires a non-empty probability vector",
        ));
    }
    let p_batch = &p_shape[..p_shape.len() - 1];
    let batch_shape = match shape {
        None => p_batch.to_vec(),
        Some(requested) => {
            let combined = crate::_src::ndarray_host::broadcast_shapes(requested, p_batch)
                .map_err(|e| value_error(e.to_string()))?;
            if combined != requested {
                return Err(value_error(format!(
                    "multinomial got p batch shape {p_batch:?}, which cannot broadcast to requested shape {requested:?}"
                )));
            }
            requested.to_vec()
        }
    };
    let p_vals: Vec<f64> = crate::_src::ndarray_host::storage_to_nums(p_host.storage())
        .into_iter()
        .map(crate::_src::ndarray_host::num_to_f64)
        .collect();
    let batch: usize = batch_shape.iter().product();
    let mut out_shape = batch_shape.clone();
    out_shape.push(k);
    let keys = crate::random::split(key, &[batch])?;
    let key_values = fry::check_key(&keys)?;
    let mut out = Vec::with_capacity(batch * k);
    for b in 0..batch {
        let p_idx = broadcast_index(b, &batch_shape, p_batch);
        let probs = &p_vals[p_idx * k..(p_idx + 1) * k];
        let mut rng = [key_values[2 * b], key_values[2 * b + 1]];
        let mut rem_n = n as f64;
        for j in 0..k - 1 {
            let rem_p: f64 = probs[j..].iter().sum();
            let count = if rem_n <= 0.0 || rem_p <= 0.0 {
                0.0
            } else {
                let (next_rng, sk) = split_pair(rng);
                rng = next_rng;
                let cond_p = (probs[j] / rem_p).clamp(0.0, 1.0);
                binomial_one(sk, rem_n, cond_p)
            };
            out.push(count);
            rem_n -= count;
        }
        out.push(rem_n.max(0.0));
    }
    let array = int_or_float_array(out, dtype, "multinomial")?;
    reshape(array, &out_shape)
}

/// `random.orthogonal`: Haar-uniform orthogonal matrices via Mezzadri (2007) QR sign correction.
pub fn orthogonal(
    key: &CoreIrValue,
    n: usize,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("orthogonal", dtype)?;
    let mut out_shape = shape.to_vec();
    out_shape.push(n);
    out_shape.push(n);
    let batch: usize = shape.iter().product();
    if batch == 0 || n == 0 {
        let _ = single_key(key)?;
        return reshape(float_array(Vec::new(), dtype), &out_shape);
    }
    let z = normal(key, &out_shape, dtype)?;
    let z_vals = f64_values_of(&z);
    let mut out = Vec::with_capacity(batch * n * n);
    for b in 0..batch {
        let base = b * n * n;
        let (q, r_diag) =
            crate::_src::linalg_adapter::qr_q_and_r_diag(&z_vals[base..base + n * n], n);
        let signs: Vec<f64> = r_diag
            .iter()
            .map(|&d| if d >= 0.0 { 1.0 } else { -1.0 })
            .collect();
        for row in 0..n {
            for col in 0..n {
                out.push(q[row * n + col] * signs[col]);
            }
        }
    }
    reshape(float_array(out, dtype), &out_shape)
}

/// `random.ball`: uniform samples in the `L_p` unit ball in `R^d` (Barthe et al. 2005).
pub fn ball(
    key: &CoreIrValue,
    d: usize,
    p: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("ball", dtype)?;
    if !(p > 0.0) {
        return Err(value_error(format!("ball requires p > 0, got p={p}")));
    }
    let mut out_shape = shape.to_vec();
    out_shape.push(d);
    let batch: usize = shape.iter().product();
    if batch == 0 || d == 0 {
        let _ = single_key(key)?;
        return reshape(float_array(Vec::new(), dtype), &out_shape);
    }
    if p.is_infinite() {
        return uniform(key, -1.0, 1.0, &out_shape, dtype);
    }
    let k_pair = single_key(key)?;
    let (key_g, key_r, key_s) = split_triple(k_pair);
    let radii: Vec<f64> = uniform_values(&key_value(key_r), 0.0, 1.0, shape, DType::Float64)?
        .into_iter()
        .map(|u| u.powf(1.0 / d as f64))
        .collect();
    let mut out = Vec::with_capacity(batch * d);
    if (p - 2.0).abs() <= f64::EPSILON {
        let g = normal(&key_value(key_g), &out_shape, DType::Float64)?;
        let g_vals = f64_values_of(&g);
        for b in 0..batch {
            let slice = &g_vals[b * d..(b + 1) * d];
            let norm: f64 = slice.iter().map(|&v| v * v).sum::<f64>().sqrt();
            let scale = if norm == 0.0 { 0.0 } else { radii[b] / norm };
            for &v in slice {
                out.push(v * scale);
            }
        }
    } else {
        let inv_p = 1.0 / p;
        let alpha = Arc::new(float_array(vec![inv_p], DType::Float64)) as CoreIrValue;
        let g_gamma = gamma(&key_value(key_g), &alpha, &out_shape, DType::Float64)?;
        let g_vals = f64_values_of(&g_gamma);
        let signs_arr = rademacher(&key_value(key_s), &out_shape, DType::Int32)?;
        let signs = i32_data(host(&signs_arr)?);
        for b in 0..batch {
            let slice = &g_vals[b * d..(b + 1) * d];
            let sign_slice = &signs[b * d..(b + 1) * d];
            let norm_p = slice.iter().sum::<f64>().powf(inv_p);
            let scale = if norm_p == 0.0 { 0.0 } else { radii[b] / norm_p };
            for (&gv, &sv) in slice.iter().zip(sign_slice.iter()) {
                out.push((sv as f64) * gv.powf(inv_p) * scale);
            }
        }
    }
    reshape(float_array(out, dtype), &out_shape)
}

use super::prng::PrngKey;
use super::threefry2x32::threefry_2x32;

/// Generates `n` uniform `f64` samples in `[minval, maxval)`.
pub fn uniform_f64(key: PrngKey, n: usize, minval: f64, maxval: f64) -> Vec<f64> {
    let scale = (maxval - minval) / (u32::MAX as f64 + 1.0);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let pair = threefry_2x32(key.0, [0, (i / 2) as u32]);
        let bits = pair[i % 2];
        out.push(minval + (bits as f64) * scale);
    }
    out
}

/// Generates `n` Bernoulli booleans with probability `p`.
pub fn bernoulli_f64(key: PrngKey, n: usize, p: f64) -> Vec<bool> {
    uniform_f64(key, n, 0.0, 1.0)
        .into_iter()
        .map(|u| u < p)
        .collect()
}
