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


mod distributions;

pub use self::distributions::*;
use self::distributions::f64_values_of;
