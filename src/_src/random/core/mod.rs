//! Samplers from `jax/_src/random/core.py`.

use crate::_src::api::{jit, JaxCallable};
use crate::_src::core::type_error;
use crate::_src::lax::lax;
use crate::_src::lax::other::scalar_of_dtype;
use crate::_src::numpy::lax_numpy as jnp;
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
    check_float("uniform", dtype)?;
    uniform_between(key, &scalar_of_dtype(minval, dtype)?, &scalar_of_dtype(maxval, dtype)?, shape, dtype)
}

fn uniform_between(
    key: &CoreIrValue,
    minval: &CoreIrValue,
    maxval: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let (nbits, nmant, _, _) = check_float("uniform", dtype)?;
    jit(|args: &[CoreIrValue]| {
        let bits = fry::random_bits(&args[0], nbits, shape)?;
        let (shift, one) = if nbits == 32 {
            (jnp::asarray(nbits - nmant)?, jnp::asarray(1.0_f32.to_bits())?)
        } else {
            (jnp::asarray(u64::from(nbits - nmant))?, jnp::asarray(1.0_f64.to_bits())?)
        };
        let mantissa = lax::shift_right_logical(&bits, &shift)?;
        let encoded = lax::bitwise_or(&mantissa, &one)?;
        let scalar = |v| scalar_of_dtype(v, dtype);
        let floats = lax::sub(&crate::lax::bitcast_convert_type(&encoded, dtype)?, &scalar(1.0)?)?;
        let range = lax::sub(&args[2], &args[1])?;
        let scaled = lax::add(&lax::mul(&floats, &range)?, &args[1])?;
        Ok(vec![lax::max(&args[1], &scaled)?])
    }).call_values(&[key.clone(), minval.clone(), maxval.clone()]).map(|mut out| out.remove(0))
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

    let mut span = (maxval.wrapping_sub(minval) as u64) & mask;
    if maxval <= minval {
        span = 1;
    }
    if maxval_out_of_range && maxval > minval {
        span = span.wrapping_add(1) & mask;
    }
    jit(|args: &[CoreIrValue]| {
        let keys = fry::split(&args[0], &[2])?;
        let draw = |i: usize| {
            let row = lax::slice(&keys, &[i, 0], &[i + 1, 2], None)?;
            fry::random_bits(&lax::reshape(&row, &[2])?, nbits, shape)
        };
        let higher = draw(0)?;
        let lower = draw(1)?;
        let unsigned = |v: u64| if nbits == 32 { jnp::asarray(v as u32) } else { jnp::asarray(v) };
        let span = unsigned(span)?;
        let rem = |x: &CoreIrValue| lax::rem(x, &span);
        let half = rem(&unsigned(1_u64 << (nbits / 2))?)?;
        let multiplier = rem(&lax::mul(&half, &half)?)?;
        let offset = rem(&lax::add(&lax::mul(&rem(&higher)?, &multiplier)?, &rem(&lower)?)?)?;
        let min = lax::convert_element_type(&unsigned(minval as u64)?, dtype)?;
        Ok(vec![lax::add(&min, &lax::convert_element_type(&offset, dtype)?)?])
    }).call_values(std::slice::from_ref(key)).map(|mut out| out.remove(0))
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
    // (bits, nmant, tiny, eps)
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
    let u = uniform(key, 0.0, 1.0, shape, dtype)?;
    lax::neg(&lax::log1p(&lax::neg(&u)?)?)
}

/// `random.laplace`: `sign(u) * log1p(-|u|)` with `u ~ U(-1 + epsneg, 1)`.
pub fn laplace(
    key: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let (_, _, _, eps) = check_float("laplace", dtype)?;
    let u = uniform(key, -1.0 + eps / 2.0, 1.0, shape, dtype)?;
    lax::mul(&lax::sign(&u)?, &lax::log1p(&lax::neg(&lax::abs(&u)?)?)?)
}

/// `random.logistic`: `log(x) - log1p(-x)` with `x ~ U(tiny, 1)`.
pub fn logistic(
    key: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let (_, _, tiny, _) = check_float("logistic", dtype)?;
    let x = uniform(key, tiny, 1.0, shape, dtype)?;
    lax::sub(&lax::log(&x)?, &lax::log1p(&lax::neg(&x)?)?)
}

/// `random.cauchy`: `tan(pi * (u - 0.5))` with `u ~ U(eps, 1)`.
pub fn cauchy(
    key: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let (_, _, _, eps) = check_float("cauchy", dtype)?;
    let u = uniform(key, eps, 1.0, shape, dtype)?;
    let centered = lax::sub(&u, &scalar_of_dtype(0.5, dtype)?)?;
    lax::tan(&lax::mul(&scalar_of_dtype(std::f64::consts::PI, dtype)?, &centered)?)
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
            let u = uniform(key, tiny, 1.0, shape, dtype)?;
            lax::neg(&lax::log(&lax::neg(&lax::log(&u)?)?)?)
        }
        "high" => {
            let mut doubled = vec![2];
            doubled.extend_from_slice(shape);
            let samples = uniform(key, 0.0, 1.0, &doubled, dtype)?;
            let parts = jnp::unstack(&samples, 0)?;
            let (high, low) = (&parts[0], &parts[1]);
            let scalar = |v| scalar_of_dtype(v, dtype);
            let n = nmant as i32;
            let correction = lax::mul(&scalar(2f64.powi(-n))?, low)?;
            let floor = scalar(2f64.powi(-2 * n - 1).max(tiny))?;
            let adjusted = lax::add(&lax::add(high, &correction)?, &floor)?;
            let x = lax::select(&lax::ge(high, &scalar(0.5)?)?, high, &adjusted)?;
            lax::neg(&lax::log(&lax::neg(&lax::log1p(&lax::neg(&x)?)?)?)?)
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
    lax::exp(&lax::div(&exponential, &scalar_of_dtype(b, dtype)?)?)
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
    let u = uniform(key, 0.0, 1.0, shape, uniform_dtype)?;
    lax::lt(&u, &scalar_of_dtype(p, uniform_dtype)?)
}

/// `random.rademacher`: `2 * bernoulli(0.5) - 1` in the output dtype.
pub fn rademacher(
    key: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    if !matches!(dtype, DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64) {
        return Err(value_error(format!(
            "dtype argument to `rademacher` must be an int dtype, got {dtype}"
        )));
    }
    let draws = bernoulli(key, 0.5, shape, DType::Bool)?;
    let values = lax::convert_element_type(&draws, dtype)?;
    let doubled = lax::mul(&scalar_of_dtype(2.0, dtype)?, &values)?;
    lax::sub(&doubled, &scalar_of_dtype(1.0, dtype)?)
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
        let keys = jnp::unstack(&fry::split(key, &[2])?, 0)?;
        let re = normal(&keys[0], shape, real_dtype)?;
        let im = normal(&keys[1], shape, real_dtype)?;
        let sqrt2 = scalar_of_dtype(std::f64::consts::SQRT_2, dtype)?;
        return lax::div(&lax::complex(&re, &im)?, &sqrt2);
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
    let u = uniform(key, lo, 1.0, shape, dtype)?;
    let inverse = crate::scipy::special::erfinv(&u)?;
    lax::mul(&scalar_of_dtype(std::f64::consts::SQRT_2, dtype)?, &inverse)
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
    crate::_src::numpy::linalg::norm(&normals, None, Some(&[-1]), false)
}

/// `random.truncated_normal` with scalar bounds.
pub fn truncated_normal(
    key: &CoreIrValue,
    lower: f64,
    upper: f64,
    shape: &[usize],
    dtype: DType,
    mode: &str,
) -> Result<CoreIrValue, CoreIrError> {
    if !matches!(mode, "low" | "high") {
        return Err(value_error(format!(
            "Must provide valid mode for truncated_normal, got: {mode}"
        )));
    }
    check_float("truncated_normal", dtype)?;
    let sqrt2 = std::f64::consts::SQRT_2;
    let (min_out, max_out) = match dtype {
        DType::Float32 => {
            let lower = lower as f32;
            let upper = upper as f32;
            (lower.next_up() as f64, upper.next_down() as f64)
        }
        _ => (lower.next_up(), upper.next_down()),
    };
    let scalar = |v| scalar_of_dtype(v, dtype);
    if mode == "high" {
        use crate::_src::lax::erf::erf_inv_core;
        use crate::scipy::special::{erf, ndtr};
        use lax::{add, mul, neg, sub, select, lt};

        let (lo, hi, width, tiny) = if dtype == DType::Float32 {
            (lower as f32 as f64, upper as f32 as f64, 32, f32::MIN_POSITIVE as f64)
        } else {
            (lower, upper, 64, f64::MIN_POSITIVE)
        };
        let valid = min_out <= max_out;
        let dl = if valid && lo.is_finite() { 0.5 * (min_out - lo) } else { 0.0 };
        let dh = if valid && hi.is_finite() { -0.5 * (hi - max_out) } else { 0.0 };
        let flip = lo > -hi;
        let (a, da, b, db) = if flip { (-hi, -dh, -lo, -dl) } else { (lo, dl, hi, dh) };

        return jit(|args: &[CoreIrValue]| {
            let half = scalar(0.5)?;
            let one = scalar(1.0)?;
            let two = scalar(2.0)?;
            // _ndtr_and_erf_shifted preserves the half-ulp endpoint correction.
            let shifted = |x: f64, dx: f64| -> Result<_, CoreIrError> {
                let xf = scalar(if x.is_finite() { x } else { 0.0 })?;
                let dx = scalar(dx)?;
                let xm = add(&scalar(x)?, &dx)?;
                let rem = sub(&dx, &sub(&add(&xf, &dx)?, &xf)?)?;
                let density = lax::exp(&mul(&scalar(-0.5)?, &mul(&xm, &xm)?)?)?;
                let corr = mul(&mul(&rem, &scalar(std::f64::consts::FRAC_2_PI.sqrt())?)?, &density)?;
                Ok((
                    add(&mul(&two, &ndtr(&xm)?)?, &corr)?,
                    sub(&mul(&two, &ndtr(&neg(&xm)?)?)?, &corr)?,
                    add(&erf(&mul(&xm, &scalar(1.0 / sqrt2)?)?)?, &corr)?,
                ))
            };
            let (al, ar, ea) = shifted(a, da)?;
            let (bl, br, eb) = shifted(b, db)?;
            let delta = if b <= -1.0 { sub(&bl, &al)? } else { sub(&eb, &ea)? };

            // _signed_midpoint_and_complement computes both numerators before rounding.
            let bits = fry::random_bits(&args[0], width, shape)?;
            let uint = |v: u64| if width == 32 { jnp::asarray(v as u32) } else { jnp::asarray(v) };
            let sign = lax::bitwise_and(&bits, &uint(1 << (width - 1))?)?;
            let twice = lax::shift_left(&bits, &uint(1)?)?;
            let scale = scalar(2.0_f64.powi(-(width as i32)))?;
            let scaled = |v: &CoreIrValue| mul(&lax::convert_element_type(v, dtype)?, &scale);
            let abs_s = scaled(&lax::bitwise_or(&twice, &uint(1)?)?)?;
            let qs = scaled(&lax::not(&twice)?)?;
            let s = select(&lax::eq(&sign, &uint(0)?)?, &abs_s, &neg(&abs_s)?)?;
            let negative = lt(&s, &scalar(0.0)?)?;
            let step = mul(&mul(&half, &qs)?, &delta)?;
            let clip = |q: &CoreIrValue| lax::clamp(&scalar(tiny)?, q, &two);
            let ql = clip(&select(&negative, &add(&al, &step)?, &sub(&bl, &step)?)?)?;
            let qr = clip(&select(&negative, &sub(&ar, &step)?, &add(&br, &step)?)?)?;
            let end = select(&negative, &add(&ea, &step)?, &sub(&eb, &step)?)?;
            let center = add(&mul(&half, &add(&ea, &eb)?)?, &mul(&mul(&half, &s)?, &delta)?)?;
            let mid = select(&lt(&qs, &half)?, &end, &center)?;
            let x = select(&lt(&ql, &half)?, &sub(&ql, &one)?,
                &select(&lt(&qr, &half)?, &sub(&one, &qr)?, &mid)?)?;
            let z = erf_inv_core(&x, &lax::min(&ql, &qr)?)?;
            let out = if flip { neg(&z)? } else { z };
            Ok(vec![lax::clamp(&scalar(min_out)?, &out, &scalar(max_out)?)?])
        }).call_values(std::slice::from_ref(key)).map(|mut out| out.remove(0));
    }
    let sqrt2 = scalar(sqrt2)?;
    let bound = |v| crate::scipy::special::erf(&lax::div(&scalar(v)?, &sqrt2)?);
    let u = uniform_between(key, &bound(lower)?, &bound(upper)?, shape, dtype)?;
    let out = lax::mul(&sqrt2, &crate::scipy::special::erfinv(&u)?)?;
    lax::clamp(&scalar(min_out)?, &out, &scalar(max_out)?)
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

    let total_words = streams * if bit_width == 64 { 2 } else { 1 };
    let keys = if total_words == 2 {
        vec![key.clone()]
    } else {
        jnp::unstack(&fry::split(key, &[total_words / 2])?, 0)?
    };
    let mut out = Vec::with_capacity(streams);
    for subkey in keys {
        if bit_width == 64 {
            out.push(fry::random_bits(&subkey, 64, shape)?);
        } else {
            let (first, second) = fry::raw_bits(&subkey, shape)?;
            for word in [first, second] {
                out.push(if bit_width == 32 {
                    word
                } else {
                    lax::convert_element_type(&word, dtype)?
                });
            }
        }
    }
    Ok(out)
}

/// `random.key_data`: the physical `uint32` key buffer.
pub fn key_data(key: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    fry::key_shape(key)?;
    Ok(std::sync::Arc::clone(key))
}

/// `random.wrap_key_data`: validate a physical `uint32[..., 2]` buffer as a key.
pub fn wrap_key_data(data: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    fry::key_shape(data)?;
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
