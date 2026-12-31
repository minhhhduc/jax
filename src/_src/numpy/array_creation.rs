//! Array creation helpers from `jax/_src/numpy/array_creation.py`.

use num_bigint::BigInt;
use num_complex::{Complex32, Complex64};

use super::lax_numpy::{
    astype, binary, broadcast_to, device_put_core, is_dynamic_tracer, is_tracing,
    shape, shape_error, value_dtype, IntoArray,
};
use super::ufuncs::power;
use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::{DType, DTypeKind};
use crate::_src::lax::lax;
use crate::_src::literals::{TypedComplex, TypedFloat, TypedInt};

fn scalar_zero_or_one(dtype: DType, one: bool) -> Result<CoreIrValue, CoreIrError> {
    if is_tracing() {
        return Ok(match dtype {
            DType::Bool => std::sync::Arc::new(one) as CoreIrValue,
            DType::Int1
            | DType::Int2
            | DType::Int4
            | DType::Int8
            | DType::Int16
            | DType::Int32
            | DType::Int64
            | DType::Uint1
            | DType::Uint2
            | DType::Uint4
            | DType::Uint8
            | DType::Uint16
            | DType::Uint32
            | DType::Uint64 => {
                std::sync::Arc::new(TypedInt::new(BigInt::from(u8::from(one)), dtype))
                    as CoreIrValue
            }
            DType::Float16 | DType::Bfloat16 | DType::Float32 | DType::Float64 => {
                std::sync::Arc::new(TypedFloat::new(if one { 1.0 } else { 0.0 }, dtype))
                    as CoreIrValue
            }
            DType::Complex64 | DType::Complex128 => {
                std::sync::Arc::new(TypedComplex::new(if one { 1.0 } else { 0.0 }, 0.0, dtype))
                    as CoreIrValue
            }
            other => {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::TypeError,
                    format!("unsupported dtype for array creation: {other}"),
                )));
            }
        });
    }

    match dtype {
        DType::Bool => device_put_core(ndarray::arr0(one).into_dyn().view()),
        DType::Int8 => device_put_core(ndarray::arr0(i8::from(one)).into_dyn().view()),
        DType::Int16 => device_put_core(ndarray::arr0(i16::from(one)).into_dyn().view()),
        DType::Int32 => device_put_core(ndarray::arr0(i32::from(one)).into_dyn().view()),
        DType::Int64 => device_put_core(ndarray::arr0(i64::from(one)).into_dyn().view()),
        DType::Uint8 => device_put_core(ndarray::arr0(u8::from(one)).into_dyn().view()),
        DType::Uint16 => device_put_core(ndarray::arr0(u16::from(one)).into_dyn().view()),
        DType::Uint32 => device_put_core(ndarray::arr0(u32::from(one)).into_dyn().view()),
        DType::Uint64 => device_put_core(ndarray::arr0(u64::from(one)).into_dyn().view()),
        DType::Float32 => {
            device_put_core(ndarray::arr0(if one { 1.0_f32 } else { 0.0_f32 }).into_dyn().view())
        }
        DType::Float64 => {
            device_put_core(ndarray::arr0(if one { 1.0_f64 } else { 0.0_f64 }).into_dyn().view())
        }
        DType::Complex64 => device_put_core(
            ndarray::arr0(Complex32::new(if one { 1.0 } else { 0.0 }, 0.0))
                .into_dyn()
                .view(),
        ),
        DType::Complex128 => device_put_core(
            ndarray::arr0(Complex64::new(if one { 1.0 } else { 0.0 }, 0.0))
                .into_dyn()
                .view(),
        ),
        DType::Float16 | DType::Bfloat16 => {
            let base = device_put_core(
                ndarray::arr0(if one { 1.0_f32 } else { 0.0_f32 })
                    .into_dyn()
                    .view(),
            )?;
            astype(&base, dtype)
        }
        DType::Int1 | DType::Int2 | DType::Int4 => {
            let base = device_put_core(ndarray::arr0(i8::from(one)).into_dyn().view())?;
            astype(&base, dtype)
        }
        DType::Uint1 | DType::Uint2 | DType::Uint4 => {
            let base = device_put_core(ndarray::arr0(u8::from(one)).into_dyn().view())?;
            astype(&base, dtype)
        }
        other => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!("unsupported dtype for array creation: {other}"),
        ))),
    }
}

pub fn zeros(shape: &[usize], dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    super::util::checked_shape_size(shape)?;
    let scalar = scalar_zero_or_one(dtype, false)?;
    if shape.is_empty() && !is_tracing() {
        Ok(scalar)
    } else {
        lax::broadcast_in_dim(&scalar, shape, &[])
    }
}

pub fn ones(shape: &[usize], dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    super::util::checked_shape_size(shape)?;
    let scalar = scalar_zero_or_one(dtype, true)?;
    if shape.is_empty() && !is_tracing() {
        Ok(scalar)
    } else {
        lax::broadcast_in_dim(&scalar, shape, &[])
    }
}

pub fn full(shape: &[usize], value: impl IntoArray) -> Result<CoreIrValue, CoreIrError> {
    super::util::checked_shape_size(shape)?;
    let fill_value = value.into_jax_array()?;
    let in_shape = super::lax_numpy::shape(&fill_value)?;
    if in_shape == shape {
        if is_tracing() && !is_dynamic_tracer(&fill_value) {
            let dims: Vec<usize> = (0..shape.len()).collect();
            return lax::broadcast_in_dim(&fill_value, shape, &dims);
        }
        return Ok(fill_value);
    }
    broadcast_to(&fill_value, shape)
}

pub fn arange(start: f32, stop: f32, step: f32) -> Result<CoreIrValue, CoreIrError> {
    if !start.is_finite() || !stop.is_finite() || !step.is_finite() {
        return Err(shape_error("arange arguments must be finite"));
    }
    if step == 0.0 {
        return Err(shape_error("arange step must not be zero"));
    }
    // Upstream `jax/_src/numpy/lax_numpy.py::_arange`:
    // `size = max(0, int(np.ceil((stop - start) / step)))`
    // `lax.add(start, lax.mul(step, lax.broadcasted_iota(dtype, (size,), 0)))`
    let raw_count = ((stop - start) / step).ceil();
    if !raw_count.is_finite() {
        return Err(shape_error("arange size is not finite"));
    }
    let size = if raw_count <= 0.0 {
        0
    } else {
        raw_count as usize
    };
    if size == 0 {
        return zeros(&[0], DType::Float32);
    }
    let iota = lax::iota(DType::Float32, &[size], 0)?;
    let step_arr = full(&[size], step)?;
    let start_arr = full(&[size], start)?;
    lax::add(&start_arr, &lax::mul(&step_arr, &iota)?)
}

pub fn linspace(
    start: f64,
    stop: f64,
    num: usize,
    endpoint: bool,
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    if num == 0 {
        return zeros(&[0], dtype);
    }
    // Upstream `jax/_src/numpy/array_creation.py::_linspace`:
    // compute in an inexact real dtype using `lax.iota`, floor for integer
    // outputs, then convert to `dtype`.
    let use_f64 = matches!(
        dtype,
        DType::Float64 | DType::Int64 | DType::Uint64 | DType::Complex128
    );
    let mut out = if num == 1 {
        if use_f64 {
            full(&[1], start)?
        } else {
            full(&[1], start as f32)?
        }
    } else {
        let div = if endpoint { num - 1 } else { num };
        let body = if use_f64 {
            let div_f = div as f64;
            let iota = lax::iota(DType::Float64, &[div], 0)?;
            let step = lax::div(&iota, &full(&[div], div_f)?)?;
            let one_minus_step = lax::sub(&full(&[div], 1.0_f64)?, &step)?;
            let lhs = lax::mul(&full(&[div], start)?, &one_minus_step)?;
            let rhs = lax::mul(&full(&[div], stop / div_f)?, &iota)?;
            lax::add(&lhs, &rhs)?
        } else {
            let div_f = div as f32;
            let iota = lax::iota(DType::Float32, &[div], 0)?;
            let step = lax::div(&iota, &full(&[div], div_f)?)?;
            let one_minus_step = lax::sub(&full(&[div], 1.0_f32)?, &step)?;
            let lhs = lax::mul(&full(&[div], start as f32)?, &one_minus_step)?;
            let rhs = lax::mul(&full(&[div], (stop as f32) / div_f)?, &iota)?;
            lax::add(&lhs, &rhs)?
        };
        if endpoint {
            let end_val = if use_f64 {
                full(&[1], stop)?
            } else {
                full(&[1], stop as f32)?
            };
            lax::concatenate(&[body, end_val], 0)?
        } else {
            body
        }
    };
    let is_int = matches!(
        dtype.kind(),
        DTypeKind::SignedInteger | DTypeKind::UnsignedInteger
    );
    if is_int {
        out = lax::floor(&out)?;
    }
    if value_dtype(&out)? == dtype {
        Ok(out)
    } else {
        astype(&out, dtype)
    }
}

pub fn logspace(
    start: f64,
    stop: f64,
    num: usize,
    base: f64,
    endpoint: bool,
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let exponents = linspace(start, stop, num, endpoint, DType::Float64)?;
    if dtype == DType::Float64 {
        let base_array = full(&[], base)?;
        return binary(lax::pow_p(), &base_array, &exponents);
    }
    let exponent_array = astype(&exponents, DType::Float32)?;
    let base_array = full(&[], base as f32)?;
    let values = power(&base_array, &exponent_array)?;
    if dtype == DType::Float32 {
        Ok(values)
    } else {
        astype(&values, dtype)
    }
}

/// `jnp.zeros_like`: returns an array of zeros with the same shape and dtype as `a`.
pub fn zeros_like(a: &CoreIrValue, dtype: Option<DType>) -> Result<CoreIrValue, CoreIrError> {
    let shape = shape(a)?;
    let target = match dtype {
        Some(dt) => dt,
        None => value_dtype(a)?,
    };
    zeros(&shape, target)
}

/// `jnp.ones_like`: returns an array of ones with the same shape and dtype as `a`.
pub fn ones_like(a: &CoreIrValue, dtype: Option<DType>) -> Result<CoreIrValue, CoreIrError> {
    let shape = shape(a)?;
    let target = match dtype {
        Some(dt) => dt,
        None => value_dtype(a)?,
    };
    ones(&shape, target)
}

/// `jnp.full_like`: returns an array filled with `fill_value` matching `a`'s shape and dtype.
pub fn full_like(
    a: &CoreIrValue,
    fill_value: impl IntoArray,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = shape(a)?;
    let target = value_dtype(a)?;
    let val = fill_value.into_jax_array()?;
    let cast = if value_dtype(&val)? == target {
        val
    } else {
        astype(&val, target)?
    };
    let in_shape = super::lax_numpy::shape(&cast)?;
    if in_shape == shape {
        if is_tracing() && !is_dynamic_tracer(&cast) {
            let dims: Vec<usize> = (0..shape.len()).collect();
            return lax::broadcast_in_dim(&cast, &shape, &dims);
        }
        Ok(cast)
    } else {
        broadcast_to(&cast, &shape)
    }
}

/// `jnp.geomspace`: numbers spaced evenly on a log scale (geometric progression).
pub fn geomspace(
    start: f64,
    stop: f64,
    num: usize,
    endpoint: bool,
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    if start == 0.0 || stop == 0.0 {
        return Err(shape_error("Geometric sequence cannot include zero"));
    }
    if (start < 0.0) != (stop < 0.0) {
        if matches!(dtype, DType::Complex64 | DType::Complex128) {
            return Err(shape_error(
                "geomspace requires start and stop to have the same sign for real dtypes",
            ));
        }
        let nans = full(&[num], f64::NAN)?;
        return astype(&nans, dtype);
    }
    let sign = if start < 0.0 { -1.0 } else { 1.0 };
    let out = logspace(
        start.abs().log10(),
        stop.abs().log10(),
        num,
        10.0,
        endpoint,
        dtype,
    )?;
    if sign < 0.0 {
        let neg = full(&[], -1.0_f32)?;
        super::ufuncs::multiply(&neg, &out)
    } else {
        Ok(out)
    }
}

/// `jnp.identity`: returns the `n x n` identity matrix.
pub fn identity(n: usize, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    super::lax_numpy::eye(n, dtype)
}

/// `jnp.empty`: returns an array of `shape`/`dtype` via `lax.empty`.
pub fn empty(shape: &[usize], dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    super::util::checked_shape_size(shape)?;
    lax::empty(shape, dtype)
}

/// `jnp.empty_like`: returns an array matching `a`'s shape and optional `dtype` via `lax.empty`.
pub fn empty_like(a: &CoreIrValue, dtype: Option<DType>) -> Result<CoreIrValue, CoreIrError> {
    let shape = shape(a)?;
    let target = match dtype {
        Some(dt) => dt,
        None => value_dtype(a)?,
    };
    empty(&shape, target)
}

#[cfg(test)]
mod tests {
    use super::super::lax_numpy::device_to_ndarray;
    use super::*;

    #[test]
    fn linspace_and_logspace_preserve_f64_and_arange_avoids_drift() {
        let ls = linspace(0.0, 1.0, 3, true, DType::Float64).unwrap();
        let lv: Vec<f64> = device_to_ndarray::<f64>(&ls)
            .unwrap()
            .iter()
            .copied()
            .collect();
        assert_eq!(lv, vec![0.0, 0.5, 1.0]);

        let lg = logspace(0.0, 10.0, 2, 10.0, true, DType::Float64).unwrap();
        let gv: Vec<f64> = device_to_ndarray::<f64>(&lg)
            .unwrap()
            .iter()
            .copied()
            .collect();
        assert!((gv[1] - 1e10_f64).abs() < 1e-3);

        let ar = arange(0.0, 1.0, 0.2).unwrap();
        let av = device_to_ndarray::<f32>(&ar).unwrap();
        assert_eq!(av.len(), 5);
    }
}
