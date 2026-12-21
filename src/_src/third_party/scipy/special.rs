//! Front-end contract for `jax._src.third_party.scipy.special`.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::host_array::{HostArray, HostStorage, num_to_f64, storage_to_nums};

fn source_error(class: SourceErrorClass, message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(class, message))
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    source_error(SourceErrorClass::ValueError, message)
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    source_error(SourceErrorClass::NotImplementedError, message)
}

fn unsupported_dtype(dtype: crate::_src::dtypes::DType) -> CoreIrError {
    not_implemented(format!(
        "Support for {} dtype is not implemented yet.",
        dtype.name()
    ))
}

fn real_values(array: &HostArray) -> Result<Vec<f64>, CoreIrError> {
    match array.storage() {
        HostStorage::F32(_) | HostStorage::F64(_) => {}
        HostStorage::C64(_) | HostStorage::C128(_) => {
            return Err(not_implemented(
                "Support for complex-valued inputs is not implemented yet.",
            ));
        }
        _ => return Err(unsupported_dtype(array.dtype())),
    }
    Ok(storage_to_nums(array.storage())
        .into_iter()
        .map(num_to_f64)
        .collect())
}

fn promoted_real_values(
    array: &HostArray,
) -> Result<(Vec<f64>, crate::_src::dtypes::DType), CoreIrError> {
    let dtype = match array.storage() {
        HostStorage::F32(_) => crate::_src::dtypes::DType::Float32,
        HostStorage::F64(_) => crate::_src::dtypes::DType::Float64,
        HostStorage::I64(_) | HostStorage::U64(_) => crate::_src::dtypes::DType::Float64,
        HostStorage::Bool(_)
        | HostStorage::I8(_)
        | HostStorage::I16(_)
        | HostStorage::I32(_)
        | HostStorage::U8(_)
        | HostStorage::U16(_)
        | HostStorage::U32(_) => crate::_src::dtypes::DType::Float32,
        HostStorage::C64(_) | HostStorage::C128(_) => {
            return Err(not_implemented(
                "Support for complex-valued inputs is not implemented yet.",
            ));
        }
    };
    Ok((
        storage_to_nums(array.storage())
            .into_iter()
            .map(num_to_f64)
            .collect(),
        dtype,
    ))
}

fn real_output(
    values: Vec<f64>,
    shape: &[usize],
    dtype: &HostStorage,
) -> Result<CoreIrValue, CoreIrError> {
    let storage = match dtype {
        HostStorage::F32(_) => {
            HostStorage::F32(values.into_iter().map(|value| value as f32).collect())
        }
        HostStorage::F64(_) => HostStorage::F64(values),
        HostStorage::C64(_) | HostStorage::C128(_) => {
            return Err(not_implemented(
                "Support for complex-valued inputs is not implemented yet.",
            ));
        }
        _ => HostStorage::F64(values),
    };
    Ok(Arc::new(
        HostArray::from_storage(shape.to_vec(), storage)
            .map_err(|error| value_error(error.to_string()))?,
    ) as CoreIrValue)
}

/// Accurate scalar evaluation of `(sin(pi*x**2/2), cos(pi*x**2/2))`.
pub fn sincospisquaredhalf_f64(x: f64) -> (f64, f64) {
    let x = x.abs();
    let s = x.rem_euclid(2.0);
    let r = s * (x - s / 2.0);
    let angle = std::f64::consts::PI * r;
    (angle.sin(), angle.cos())
}

/// Scalar JVP from the source custom derivative rule.
pub fn _sincospisquaredhalf_jvp(x: f64, x_dot: f64) -> ((f64, f64), (f64, f64)) {
    let (sinpi, cospi) = sincospisquaredhalf_f64(x);
    let scale = std::f64::consts::PI * x * x_dot;
    ((sinpi, cospi), (cospi * scale, -sinpi * scale))
}

/// Host-array form of `sincospisquaredhalf`.
pub fn sincospisquaredhalf(x: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let array = (&**x as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| value_error("expected a host array"))?;
    let values = real_values(array)?;
    let (sin_values, cos_values): (Vec<_>, Vec<_>) =
        values.into_iter().map(sincospisquaredhalf_f64).unzip();
    Ok((
        real_output(sin_values, array.shape(), array.storage())?,
        real_output(cos_values, array.shape(), array.storage())?,
    ))
}

/// Fresnel integrals, using the approved `so-special` adaptive quadrature
/// helper for the finite interval and the standard asymptotic tail.
pub fn fresnel_f64(x: f64) -> (f64, f64) {
    if x.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if x.is_infinite() {
        return (x.signum() * 0.5, x.signum() * 0.5);
    }
    if x.abs() <= 10.0 {
        let s = so_special::quad_adaptive(
            |t| (0.5 * std::f64::consts::PI * t * t).sin(),
            0.0,
            x,
            1e-13,
            1e-13,
            256,
        )
        .0;
        let c = so_special::quad_adaptive(
            |t| (0.5 * std::f64::consts::PI * t * t).cos(),
            0.0,
            x,
            1e-13,
            1e-13,
            256,
        )
        .0;
        return (s, c);
    }
    let (sinpi, cospi) = sincospisquaredhalf_f64(x);
    let tail = std::f64::consts::PI * x.abs();
    let sign = x.signum();
    (sign * (0.5 - cospi / tail), sign * (0.5 + sinpi / tail))
}

/// Scalar JVP from the source Fresnel custom derivative rule.
pub fn _fresnel_jvp(x: f64, x_dot: f64) -> ((f64, f64), (f64, f64)) {
    let result = fresnel_f64(x);
    let (sinpi, cospi) = sincospisquaredhalf_f64(x);
    (result, (sinpi * x_dot, cospi * x_dot))
}

/// Host-array form of `fresnel`, returning `(S, C)` in source order.
pub fn fresnel(x: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let array = (&**x as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| value_error("expected a host array"))?;
    let (values, dtype) = promoted_real_values(array)?;
    let (s_values, c_values): (Vec<_>, Vec<_>) = values.into_iter().map(fresnel_f64).unzip();
    Ok((
        real_output(
            s_values,
            array.shape(),
            &match dtype {
                crate::_src::dtypes::DType::Float32 => HostStorage::F32(Vec::new()),
                _ => HostStorage::F64(Vec::new()),
            },
        )?,
        real_output(
            c_values,
            array.shape(),
            &match dtype {
                crate::_src::dtypes::DType::Float32 => HostStorage::F32(Vec::new()),
                _ => HostStorage::F64(Vec::new()),
            },
        )?,
    ))
}

pub use crate::scipy::special::*;
