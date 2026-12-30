//! Reduction helpers from jax/_src/numpy/reductions.py.

use super::lax_numpy::{
    astype, canonicalize_axis, host_shape, ravel, reshape, shape_error, value_dtype,
};
use crate::_src::abstract_arrays::dtype_config;
use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::dtypes::{self, DType};
use crate::_src::lax::lax;
use crate::_src::ndarray_host::{NdArrayScalar, NdArrayStorage, NdArrayValue};

fn canonical_dtype(dtype: DType) -> DType {
    dtypes::canonicalize_dtype(&dtype_config(), dtype)
}

fn format_py_axes(axes: &[isize]) -> String {
    if axes.len() == 1 {
        format!("({},)", axes[0])
    } else {
        let joined: Vec<String> = axes.iter().map(|a| a.to_string()).collect();
        format!("({})", joined.join(", "))
    }
}

fn validate_reduction_axes(
    shape: &[usize],
    axis: Option<&[isize]>,
) -> Result<(), CoreIrError> {
    let Some(axes) = axis else {
        return Ok(());
    };
    let mut seen = vec![false; shape.len()];
    for &ax in axes {
        let canonical = canonicalize_axis(ax, shape.len())?;
        if seen[canonical] {
            return Err(shape_error(format!(
                "duplicate value in 'axis': {}",
                format_py_axes(axes)
            )));
        }
        seen[canonical] = true;
    }
    Ok(())
}

fn canonical_reduction_axes(
    shape: &[usize],
    axis: Option<&[isize]>,
) -> Result<Vec<usize>, CoreIrError> {
    validate_reduction_axes(shape, axis)?;
    match axis {
        None => Ok((0..shape.len()).collect()),
        Some(axes) => {
            let mut out = Vec::with_capacity(axes.len());
            for &ax in axes {
                out.push(canonicalize_axis(ax, shape.len())?);
            }
            out.sort_unstable();
            Ok(out)
        }
    }
}

fn trace_reduce(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
    op: fn(&CoreIrValue, &[usize]) -> Result<CoreIrValue, CoreIrError>,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    let axes = canonical_reduction_axes(&shape, axis)?;
    if axes.is_empty() {
        return Ok(std::sync::Arc::clone(x));
    }
    let reduced = op(x, &axes)?;
    if keepdims {
        let keep_shape: Vec<isize> = shape
            .iter()
            .enumerate()
            .map(|(dim, &size)| if axes.contains(&dim) { 1 } else { size as isize })
            .collect();
        reshape(&reduced, &keep_shape)
    } else {
        Ok(reduced)
    }
}

fn reduction_out_shape(shape: &[usize], axes: &[usize], keepdims: bool) -> Vec<usize> {
    if keepdims {
        shape
            .iter()
            .enumerate()
            .map(|(dim, &size)| if axes.contains(&dim) { 1 } else { size })
            .collect()
    } else {
        shape
            .iter()
            .enumerate()
            .filter(|(dim, _)| !axes.contains(dim))
            .map(|(_, &size)| size)
            .collect()
    }
}

fn sum_prod_acc_dtype(in_dt: DType) -> DType {
    let raw = match in_dt {
        DType::Bool | DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64 => DType::Int64,
        DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64 => DType::Uint64,
        other => other,
    };
    if in_dt.is_x64() {
        raw
    } else {
        canonical_dtype(raw)
    }
}

fn mean_acc_dtype(in_dt: DType) -> DType {
    let raw = match in_dt {
        DType::Float32 => DType::Float32,
        DType::Complex64 => DType::Complex64,
        DType::Complex128 => DType::Complex128,
        _ => DType::Float64,
    };
    if in_dt.is_x64() {
        raw
    } else {
        canonical_dtype(raw)
    }
}

fn var_out_dtype(in_dt: DType) -> DType {
    match in_dt {
        DType::Float32 | DType::Complex64 => DType::Float32,
        DType::Float64 | DType::Complex128 | DType::Int64 | DType::Uint64 => DType::Float64,
        _ => DType::Float32,
    }
}

fn scalar_of(dt: DType, value: f64) -> Result<CoreIrValue, CoreIrError> {
    let storage = match dt {
        DType::Float64 => NdArrayStorage::F64(vec![value]),
        DType::Int32 => NdArrayStorage::I32(vec![value as i32]),
        DType::Int64 => NdArrayStorage::I64(vec![value as i64]),
        DType::Complex64 => {
            NdArrayStorage::C64(vec![num_complex::Complex32::new(value as f32, 0.0)])
        }
        DType::Complex128 => NdArrayStorage::C128(vec![num_complex::Complex64::new(value, 0.0)]),
        _ => NdArrayStorage::F32(vec![value as f32]),
    };
    let arr =
        NdArrayValue::from_storage(Vec::new(), storage).map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

pub fn sum(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    let axes = canonical_reduction_axes(&shape, axis)?;
    let in_dt = value_dtype(x)?;
    let acc_dt = sum_prod_acc_dtype(in_dt);
    if axes.iter().any(|&d| shape[d] == 0) {
        return super::array_creation::zeros(&reduction_out_shape(&shape, &axes, keepdims), acc_dt);
    }
    let prepared = if in_dt == acc_dt {
        std::sync::Arc::clone(x)
    } else {
        astype(x, acc_dt)?
    };
    trace_reduce(&prepared, axis, keepdims, lax::reduce_sum)
}

pub fn prod(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    let axes = canonical_reduction_axes(&shape, axis)?;
    let in_dt = value_dtype(x)?;
    let acc_dt = sum_prod_acc_dtype(in_dt);
    if axes.iter().any(|&d| shape[d] == 0) {
        return super::array_creation::ones(&reduction_out_shape(&shape, &axes, keepdims), acc_dt);
    }
    let prepared = if in_dt == acc_dt {
        std::sync::Arc::clone(x)
    } else {
        astype(x, acc_dt)?
    };
    trace_reduce(&prepared, axis, keepdims, lax::reduce_prod)
}

pub fn max(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    let axes = canonical_reduction_axes(&shape, axis)?;
    if axes.iter().any(|&d| shape[d] == 0) {
        return Err(shape_error(
            "zero-size array to reduction operation maximum which has no identity",
        ));
    }
    trace_reduce(x, axis, keepdims, lax::reduce_max)
}

pub fn min(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    let axes = canonical_reduction_axes(&shape, axis)?;
    if axes.iter().any(|&d| shape[d] == 0) {
        return Err(shape_error(
            "zero-size array to reduction operation minimum which has no identity",
        ));
    }
    trace_reduce(x, axis, keepdims, lax::reduce_min)
}

pub fn mean(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    let axes = canonical_reduction_axes(&shape, axis)?;
    let in_dt = value_dtype(x)?;
    let acc_dt = mean_acc_dtype(in_dt);
    let count: usize = axes.iter().map(|&d| shape[d]).product();
    if count == 0 {
        let out_shape = reduction_out_shape(&shape, &axes, keepdims);
        let nan = scalar_of(acc_dt, f64::NAN)?;
        return if out_shape.is_empty() {
            Ok(nan)
        } else {
            lax::broadcast_in_dim(&nan, &out_shape, &[])
        };
    }
    let prepared = if in_dt == acc_dt {
        std::sync::Arc::clone(x)
    } else {
        astype(x, acc_dt)?
    };
    let total = trace_reduce(&prepared, axis, keepdims, lax::reduce_sum)?;
    let out_shape = host_shape(&total)?;
    let denom = scalar_of(acc_dt, count as f64)?;
    let denom_b = if out_shape.is_empty() {
        denom
    } else {
        lax::broadcast_in_dim(&denom, &out_shape, &[])?
    };
    lax::div(&total, &denom_b)
}

pub fn any(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    let axes = canonical_reduction_axes(&shape, axis)?;
    if axes.iter().any(|&d| shape[d] == 0) {
        return super::array_creation::zeros(
            &reduction_out_shape(&shape, &axes, keepdims),
            DType::Bool,
        );
    }
    let as_bool = if value_dtype(x)? == DType::Bool {
        std::sync::Arc::clone(x)
    } else {
        astype(x, DType::Bool)?
    };
    trace_reduce(&as_bool, axis, keepdims, lax::reduce_or)
}

pub fn all(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    let axes = canonical_reduction_axes(&shape, axis)?;
    if axes.iter().any(|&d| shape[d] == 0) {
        return super::array_creation::ones(
            &reduction_out_shape(&shape, &axes, keepdims),
            DType::Bool,
        );
    }
    let as_bool = if value_dtype(x)? == DType::Bool {
        std::sync::Arc::clone(x)
    } else {
        astype(x, DType::Bool)?
    };
    trace_reduce(&as_bool, axis, keepdims, lax::reduce_and)
}

fn cumulative(
    x: &CoreIrValue,
    axis: Option<isize>,
    dtype: Option<DType>,
    op: crate::_src::ndarray_host::CumulativeOp,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::ndarray_host::{CumulativeOp, NdArrayValue};
    use crate::_src::lax::lax;
    let source = match axis {
        Some(_) => x.clone(),
        None => ravel(x)?,
    };
    // Python: an integer/bool operand accumulates in the platform integer (`dtypes.int_`),
    // i.e. int32 with x64 off and int64 with x64 on; a bool input is not accumulated as bool.
    let source_dt = value_dtype(&source)?;
    let dtype = dtype.or_else(|| {
        (source_dt == DType::Bool).then(|| {
            crate::_src::dtypes::default_int_dtype(
                &crate::_src::abstract_arrays::dtype_config(),
            )
        })
    });
    let source = match dtype {
        Some(target) if target != source_dt => astype(&source, target)?,
        _ => source,
    };
    let in_shape = host_shape(&source)?;
    let rank = in_shape.len();
    let axis_index = match axis {
        Some(axis) => canonicalize_axis(axis, rank)?,
        None => 0,
    };
    let n = in_shape[axis_index];
    let rest: usize = in_shape.iter().product::<usize>() / n.max(1);
    let dtype = value_dtype(&source)?;
    // Move the scanned axis to the front and view the array as `(n, rest)`.
    let mut perm: Vec<usize> = vec![axis_index];
    perm.extend((0..rank).filter(|&dim| dim != axis_index));
    let moved = lax::transpose(&source, &perm)?;
    let flat = super::lax_numpy::reshape(&moved, &[n as isize, rest as isize])?;
    let aval_i = crate::_src::core::ShapedArray::new(
        Vec::new(),
        DType::Int32,
        false,
    );
    let aval_acc = crate::_src::core::ShapedArray::new(
        vec![num_bigint::BigInt::from(rest)],
        dtype,
        false,
    );
    let aval_out = crate::_src::core::ShapedArray::new(
        vec![
            num_bigint::BigInt::from(n),
            num_bigint::BigInt::from(rest),
        ],
        dtype,
        false,
    );
    let aval_flat = crate::_src::core::ShapedArray::new(
        vec![
            num_bigint::BigInt::from(n),
            num_bigint::BigInt::from(rest),
        ],
        dtype,
        false,
    );
    let length = n as i64;
    // `cond`: `i < n`
    let (cond_jaxpr, _) = crate::_src::api::trace_to_jaxpr(
        move |args| {
            let bound: CoreIrValue = std::sync::Arc::new(
                NdArrayValue::from_vec_i32(vec![length as i32])
                    .reshape(&[])
                    .map_err(|error| shape_error(error.to_string()))?,
            );
            Ok(vec![super::lax_numpy::binary(lax::lt_p(), &args[0], &bound)?])
        },
        &[aval_i.clone(), aval_acc.clone(), aval_out.clone(), aval_flat.clone()],
    )?;
    // `body`: acc = acc (+|*) flat[i]; out[i] = acc; return (i + 1, acc, out, flat)
    let (body_jaxpr, _) = crate::_src::api::trace_to_jaxpr(
        move |args| {
            let index = super::lax_numpy::reshape(&args[0], &[1, 1])?;
            let row = lax::gather(
                &args[3],
                &index,
                lax::GatherDimensionNumbers {
                    offset_dims: vec![1],
                    collapsed_slice_dims: vec![0],
                    start_index_map: vec![0],
                    operand_batching_dims: Vec::new(),
                    start_indices_batching_dims: Vec::new(),
                },
                &[1, rest],
                lax::GatherScatterMode::PromiseInBounds,
            )?;
            let row = super::lax_numpy::reshape(&row, &[rest as isize])?;
            let updated = super::lax_numpy::binary(
                match op {
                    CumulativeOp::Sum => lax::add_p(),
                    CumulativeOp::Prod => lax::mul_p(),
                },
                &args[1],
                &row,
            )?;
            let next = lax::scatter(
                &args[2],
                &index,
                &super::lax_numpy::reshape(&updated, &[1, rest as isize])?,
                &lax::ScatterDimensionNumbers {
                    update_window_dims: vec![1],
                    inserted_window_dims: vec![0],
                    scatter_dims_to_operand_dims: vec![0],
                    operand_batching_dims: Vec::new(),
                    scatter_indices_batching_dims: Vec::new(),
                },
                lax::GatherScatterMode::PromiseInBounds,
            )?;
            let one: CoreIrValue = std::sync::Arc::new(
                NdArrayValue::from_vec_i32(vec![1])
                    .reshape(&[])
                    .map_err(|error| shape_error(error.to_string()))?,
            );
            let counter = super::lax_numpy::binary(lax::add_p(), &args[0], &one)?;
            Ok(vec![
                counter,
                updated,
                next,
                CoreIrValue::clone(&args[3]),
            ])
        },
        &[aval_i, aval_acc.clone(), aval_out.clone(), aval_flat],
    )?;
    let initial_counter: CoreIrValue = std::sync::Arc::new(
        NdArrayValue::from_vec_i32(vec![0])
            .reshape(&[])
            .map_err(|error| shape_error(error.to_string()))?,
    );
    // The scan identity: 0 for a sum, 1 for a product.
    let initial_acc = match op {
        CumulativeOp::Sum => super::array_creation::zeros(&[rest], dtype)?,
        CumulativeOp::Prod => super::array_creation::ones(&[rest], dtype)?,
    };
    let initial_out = super::array_creation::zeros(&[n, rest], dtype)?;
    let outs = lax::while_loop(
        &cond_jaxpr,
        &body_jaxpr,
        0,
        0,
        &[initial_counter, initial_acc, initial_out, flat],
    )?;
    let scanned = outs
        .into_iter()
        .nth(2)
        .ok_or_else(|| crate::_src::core::value_error("cumulative scan lost its output"))?;
    let mut scanned_shape: Vec<isize> = perm.iter().map(|&dim| in_shape[dim] as isize).collect();
    scanned_shape[0] = n as isize;
    let reshaped = super::lax_numpy::reshape(&scanned, &scanned_shape)?;
    let mut inverse = vec![0usize; rank];
    for (position, &dim) in perm.iter().enumerate() {
        inverse[dim] = position;
    }
    lax::transpose(&reshaped, &inverse)
}

pub fn cumsum(
    x: &CoreIrValue,
    axis: Option<isize>,
    dtype: Option<DType>,
) -> Result<CoreIrValue, CoreIrError> {
    cumulative(x, axis, dtype, crate::_src::ndarray_host::CumulativeOp::Sum)
}

pub fn cumprod(
    x: &CoreIrValue,
    axis: Option<isize>,
    dtype: Option<DType>,
) -> Result<CoreIrValue, CoreIrError> {
    cumulative(x, axis, dtype, crate::_src::ndarray_host::CumulativeOp::Prod)
}

/// `jnp.var`: variance along `axis` composed over `lax` primitives.
pub fn var(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    ddof: f64,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    let axes = canonical_reduction_axes(&shape, axis)?;
    let in_dt = value_dtype(x)?;
    let out_dt = var_out_dtype(in_dt);
    let count: usize = axes.iter().map(|&d| shape[d]).product();
    let divisor = (count as f64) - ddof;
    let out_shape = reduction_out_shape(&shape, &axes, keepdims);
    if count == 0 || divisor <= 0.0 {
        let nan = scalar_of(out_dt, f64::NAN)?;
        return if out_shape.is_empty() {
            Ok(nan)
        } else {
            lax::broadcast_in_dim(&nan, &out_shape, &[])
        };
    }
    let work_dt = match in_dt {
        DType::Complex64 => DType::Complex64,
        DType::Complex128 => DType::Complex128,
        _ => out_dt,
    };
    let x_work = if in_dt == work_dt {
        std::sync::Arc::clone(x)
    } else {
        astype(x, work_dt)?
    };
    let mu = mean(&x_work, axis, true)?;
    let dims: Vec<usize> = (0..shape.len()).collect();
    let mu_b = if shape == host_shape(&mu)? {
        mu
    } else {
        lax::broadcast_in_dim(&mu, &shape, &dims)?
    };
    let diff = lax::sub(&x_work, &mu_b)?;
    let sq = if matches!(work_dt, DType::Complex64 | DType::Complex128) {
        let dr = lax::real(&diff)?;
        let di = lax::imag(&diff)?;
        lax::add(&lax::mul(&dr, &dr)?, &lax::mul(&di, &di)?)?
    } else {
        lax::mul(&diff, &diff)?
    };
    let total = trace_reduce(&sq, axis, keepdims, lax::reduce_sum)?;
    let div_s = scalar_of(out_dt, divisor)?;
    let div_b = if out_shape.is_empty() {
        div_s
    } else {
        lax::broadcast_in_dim(&div_s, &out_shape, &[])?
    };
    lax::div(&total, &div_b)
}

/// `jnp.std`.
pub fn std(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    ddof: f64,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    lax::sqrt(&var(x, axis, ddof, keepdims)?)
}

/// `jnp.ptp`: range of values (`maximum - minimum`) along an axis.
pub fn ptp(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let hi = max(x, axis, keepdims)?;
    let lo = min(x, axis, keepdims)?;
    super::ufuncs::subtract(&hi, &lo)
}

fn nan_scalar_for(x: &CoreIrValue, value: f64) -> Result<CoreIrValue, CoreIrError> {
    let scalar = if matches!(value_dtype(x)?, DType::Float64 | DType::Complex128) {
        NdArrayScalar::F64(value)
    } else {
        NdArrayScalar::F32(value as f32)
    };
    super::array_creation::full(&[], scalar)
}

fn replace_nan(x: &CoreIrValue, replacement: f64) -> Result<CoreIrValue, CoreIrError> {
    if !matches!(
        value_dtype(x)?,
        DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
    ) {
        return Ok(x.clone());
    }
    let mask = super::ufuncs::isnan(x)?;
    let fill = nan_scalar_for(x, replacement)?;
    super::lax_numpy::where_(&mask, &fill, x)
}

fn nan_minmax(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
    is_max: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let dt = value_dtype(x)?;
    if !matches!(dt, DType::Float32 | DType::Float64) {
        return if is_max {
            max(x, axis, keepdims)
        } else {
            min(x, axis, keepdims)
        };
    }
    let is_nan = super::ufuncs::isnan(x)?;
    let all_nan = all(&is_nan, axis, keepdims)?;
    let init = if is_max { f64::NEG_INFINITY } else { f64::INFINITY };
    let replaced = replace_nan(x, init)?;
    let res = if is_max {
        max(&replaced, axis, keepdims)?
    } else {
        min(&replaced, axis, keepdims)?
    };
    let nan = nan_scalar_for(x, f64::NAN)?;
    super::lax_numpy::where_(&all_nan, &nan, &res)
}

/// `jnp.nansum`: sum of array elements over a given axis treating NaNs as zero.
pub fn nansum(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    sum(&replace_nan(x, 0.0)?, axis, keepdims)
}

/// `jnp.nanprod`: product of array elements over a given axis treating NaNs as ones.
pub fn nanprod(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    prod(&replace_nan(x, 1.0)?, axis, keepdims)
}

/// `jnp.nanmin`: minimum of array elements over a given axis ignoring NaNs.
pub fn nanmin(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    nan_minmax(x, axis, keepdims, false)
}

/// `jnp.nanmax`: maximum of array elements over a given axis ignoring NaNs.
pub fn nanmax(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    nan_minmax(x, axis, keepdims, true)
}

/// `jnp.nanmean`: arithmetic mean along the specified axis ignoring NaNs.
pub fn nanmean(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let mask = super::ufuncs::isnan(x)?;
    let valid = super::lax_numpy::where_(
        &mask,
        &nan_scalar_for(x, 0.0)?,
        &nan_scalar_for(x, 1.0)?,
    )?;
    let total = nansum(x, axis, keepdims)?;
    let count = sum(&valid, axis, keepdims)?;
    super::ufuncs::true_divide(&total, &count)
}

/// `jnp.nanvar`: variance along the specified axis ignoring NaNs.
pub fn nanvar(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    ddof: f64,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    let axes = canonical_reduction_axes(&shape, axis)?;
    let in_dt = value_dtype(x)?;
    let out_dt = var_out_dtype(in_dt);
    let out_shape = reduction_out_shape(&shape, &axes, keepdims);
    if axes.iter().any(|&d| shape[d] == 0) {
        let nan = scalar_of(out_dt, f64::NAN)?;
        return if out_shape.is_empty() {
            Ok(nan)
        } else {
            lax::broadcast_in_dim(&nan, &out_shape, &[])
        };
    }
    let work_dt = match in_dt {
        DType::Complex64 => DType::Complex64,
        DType::Complex128 => DType::Complex128,
        _ => out_dt,
    };
    let x_work = if in_dt == work_dt {
        std::sync::Arc::clone(x)
    } else {
        astype(x, work_dt)?
    };
    let is_nan = super::ufuncs::isnan(&x_work)?;
    let valid_f = super::lax_numpy::where_(
        &is_nan,
        &scalar_of(out_dt, 0.0)?,
        &scalar_of(out_dt, 1.0)?,
    )?;
    let count_keep = trace_reduce(&valid_f, axis, true, lax::reduce_sum)?;
    let count_out = if keepdims {
        std::sync::Arc::clone(&count_keep)
    } else {
        trace_reduce(&valid_f, axis, false, lax::reduce_sum)?
    };
    let zero_w = scalar_of(work_dt, 0.0)?;
    let x_clean = super::lax_numpy::where_(&is_nan, &zero_w, &x_work)?;
    let sum_keep = trace_reduce(&x_clean, axis, true, lax::reduce_sum)?;
    let count_keep_w = if work_dt == out_dt {
        count_keep
    } else {
        astype(&count_keep, work_dt)?
    };
    let mu = lax::div(&sum_keep, &count_keep_w)?;
    let dims: Vec<usize> = (0..shape.len()).collect();
    let mu_b = if shape == host_shape(&mu)? {
        mu
    } else {
        lax::broadcast_in_dim(&mu, &shape, &dims)?
    };
    let diff = lax::sub(&x_clean, &mu_b)?;
    let sq_raw = if matches!(work_dt, DType::Complex64 | DType::Complex128) {
        let dr = lax::real(&diff)?;
        let di = lax::imag(&diff)?;
        lax::add(&lax::mul(&dr, &dr)?, &lax::mul(&di, &di)?)?
    } else {
        lax::mul(&diff, &diff)?
    };
    let sq = super::lax_numpy::where_(&is_nan, &scalar_of(out_dt, 0.0)?, &sq_raw)?;
    let total = trace_reduce(&sq, axis, keepdims, lax::reduce_sum)?;
    let ddof_s = scalar_of(out_dt, ddof)?;
    let ddof_b = if out_shape.is_empty() {
        ddof_s
    } else {
        lax::broadcast_in_dim(&ddof_s, &out_shape, &[])?
    };
    let divisor = lax::sub(&count_out, &ddof_b)?;
    let zero_o = scalar_of(out_dt, 0.0)?;
    let zero_b = if out_shape.is_empty() {
        zero_o
    } else {
        lax::broadcast_in_dim(&zero_o, &out_shape, &[])?
    };
    let invalid = lax::bitwise_or(&lax::eq(&count_out, &zero_b)?, &lax::le(&divisor, &zero_b)?)?;
    let ratio = lax::div(&total, &divisor)?;
    let nan = scalar_of(out_dt, f64::NAN)?;
    let nan_b = if out_shape.is_empty() {
        nan
    } else {
        lax::broadcast_in_dim(&nan, &out_shape, &[])?
    };
    lax::select(&invalid, &nan_b, &ratio)
}

/// `jnp.nanstd`: standard deviation along the specified axis ignoring NaNs.
pub fn nanstd(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    ddof: f64,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    lax::sqrt(&nanvar(x, axis, ddof, keepdims)?)
}

/// `jnp.nancumsum`: cumulative sum treating NaNs as zero.
pub fn nancumsum(x: &CoreIrValue, axis: Option<isize>) -> Result<CoreIrValue, CoreIrError> {
    cumsum(&replace_nan(x, 0.0)?, axis, None)
}

/// `jnp.nancumprod`: cumulative product treating NaNs as ones.
pub fn nancumprod(x: &CoreIrValue, axis: Option<isize>) -> Result<CoreIrValue, CoreIrError> {
    cumprod(&replace_nan(x, 1.0)?, axis, None)
}

/// `jnp.quantile`: compute the `q`-th quantile of the flattened data (linear interpolation).
/// Matches JAX's gather-index clamping for out-of-range `q` and returns NaN for `q = NaN`.
pub fn quantile(x: &CoreIrValue, q: f64, skip_nan: bool) -> Result<CoreIrValue, CoreIrError> {
    let in_dtype = value_dtype(x)?;
    if matches!(in_dtype, DType::Complex64 | DType::Complex128) {
        return Err(shape_error(
            "quantile does not support complex input, as the operation is poorly defined.",
        ));
    }
    let out_dtype = match in_dtype {
        DType::Float64 | DType::Int64 | DType::Uint64 => DType::Float64,
        _ => DType::Float32,
    };
    let n: usize = host_shape(x)?.iter().product();
    if q.is_nan() || n == 0 {
        return scalar_of(out_dtype, f64::NAN);
    }
    let flat = ravel(x)?;
    let casted = if in_dtype == out_dtype {
        flat
    } else {
        astype(&flat, out_dtype)?
    };
    // `lax::sort` uses total order with NaNs placed at the end.
    let sorted = super::sorting::sort(&casted, Some(0), true, false)?;
    let nan_s = scalar_of(out_dtype, f64::NAN)?;
    if !skip_nan {
        let last = reshape(&lax::slice(&sorted, &[n - 1], &[n], None)?, &[])?;
        let any_nan = super::ufuncs::isnan(&last)?;
        let max_idx = (n - 1) as f64;
        let idx = (q * max_idx).clamp(0.0, max_idx);
        let lo = idx.floor() as usize;
        let hi = idx.ceil() as usize;
        let v_lo = reshape(&lax::slice(&sorted, &[lo], &[lo + 1], None)?, &[])?;
        let interp = if lo == hi {
            v_lo
        } else {
            let v_hi = reshape(&lax::slice(&sorted, &[hi], &[hi + 1], None)?, &[])?;
            let frac = idx - lo as f64;
            lax::add(
                &lax::mul(&scalar_of(out_dtype, 1.0 - frac)?, &v_lo)?,
                &lax::mul(&scalar_of(out_dtype, frac)?, &v_hi)?,
            )?
        };
        return lax::select(&any_nan, &nan_s, &interp);
    }
    let valid = lax::not(&super::ufuncs::isnan(&sorted)?)?;
    let valid_i = astype(&valid, DType::Int32)?;
    let n_valid = lax::reduce_sum(&valid_i, &[0])?;
    let zero_i = scalar_of(DType::Int32, 0.0)?;
    let one_i = scalar_of(DType::Int32, 1.0)?;
    let is_empty = lax::eq(&n_valid, &zero_i)?;
    let max_i = lax::max(&lax::sub(&n_valid, &one_i)?, &zero_i)?;
    let max_f = lax::convert_element_type(&max_i, out_dtype)?;
    let zero_f = scalar_of(out_dtype, 0.0)?;
    let one_f = scalar_of(out_dtype, 1.0)?;
    let q_f = scalar_of(out_dtype, q)?;
    let idx = lax::clamp(&zero_f, &lax::mul(&q_f, &max_f)?, &max_f)?;
    let lo_f = lax::floor(&idx)?;
    let hi_f = lax::ceil(&idx)?;
    let frac = lax::sub(&idx, &lo_f)?;
    let lo_i = lax::convert_element_type(&lo_f, DType::Int32)?;
    let hi_i = lax::convert_element_type(&hi_f, DType::Int32)?;
    let dyn_at = |i: &CoreIrValue| -> Result<CoreIrValue, CoreIrError> {
        let params = lax::host_params(vec![("slice_sizes", lax::usizes(&[1]))]);
        let sliced = super::lax_numpy::apply(
            lax::dynamic_slice_p(),
            &[std::sync::Arc::clone(&sorted), std::sync::Arc::clone(i)],
            params,
        )?;
        reshape(&sliced, &[])
    };
    let v_lo = dyn_at(&lo_i)?;
    let v_hi = dyn_at(&hi_i)?;
    let interp = lax::add(
        &lax::mul(&lax::sub(&one_f, &frac)?, &v_lo)?,
        &lax::mul(&frac, &v_hi)?,
    )?;
    lax::select(&is_empty, &nan_s, &interp)
}

/// `jnp.percentile`: compute the `q`-th percentile (0.0 <= q <= 100.0) of the flattened data.
pub fn percentile(x: &CoreIrValue, q: f64, skip_nan: bool) -> Result<CoreIrValue, CoreIrError> {
    quantile(x, q / 100.0, skip_nan)
}

/// `jnp.median`: compute the median of the flattened data.
pub fn median(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    quantile(x, 0.5, false)
}

/// `jnp.nanmedian`: compute the median of the flattened data ignoring NaNs.
pub fn nanmedian(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    quantile(x, 0.5, true)
}

/// `jnp.count_nonzero`: count the number of non-zero values in the array.
pub fn count_nonzero(
    a: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let zero = super::array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(0.0))?;
    let nz = super::ufuncs::not_equal(a, &zero)?;
    sum(&nz, axis, keepdims)
}

#[cfg(test)]
mod tests {
    use super::super::lax_numpy::ndarray_host;
    use super::*;
    use crate::_src::ndarray_host::NdArrayStorage;
    use num_complex::Complex32;

    #[test]
    fn nanminmax_complex_var_and_quantile_semantics() {
        let nans = std::sync::Arc::new(NdArrayValue::from_vec_f32(vec![f32::NAN, f32::NAN])) as CoreIrValue;
        let lo_out = nanmin(&nans, None, false).unwrap();
        let lo_h = ndarray_host(&lo_out).unwrap();
        let NdArrayStorage::F32(lo) = lo_h.storage() else { panic!() };
        let hi_out = nanmax(&nans, None, false).unwrap();
        let hi_h = ndarray_host(&hi_out).unwrap();
        let NdArrayStorage::F32(hi) = hi_h.storage() else { panic!() };
        assert!(lo[0].is_nan());
        assert!(hi[0].is_nan());

        let c = std::sync::Arc::new(
            NdArrayValue::from_storage(
                vec![2],
                NdArrayStorage::C64(vec![Complex32::new(1.0, 0.0), Complex32::new(1.0, 2.0)]),
            )
            .unwrap(),
        ) as CoreIrValue;
        let v_out = var(&c, None, 0.0, false).unwrap();
        let v_h = ndarray_host(&v_out).unwrap();
        let NdArrayStorage::F32(v) = v_h.storage() else { panic!() };
        assert!((v[0] - 1.0).abs() < 1e-6);

        let one = std::sync::Arc::new(NdArrayValue::from_vec_f64(vec![1.0])) as CoreIrValue;
        let vn_out = var(&one, None, 2.0, false).unwrap();
        let vn_h = ndarray_host(&vn_out).unwrap();
        let NdArrayStorage::F64(vn) = vn_h.storage() else { panic!() };
        assert!(vn[0].is_nan());

        let q_empty = quantile(
            &(std::sync::Arc::new(NdArrayValue::from_vec_f64(vec![])) as CoreIrValue),
            0.5,
            false,
        )
        .unwrap();
        let qh = ndarray_host(&q_empty).unwrap();
        assert_eq!(qh.shape(), &[] as &[usize]);
        assert_eq!(qh.dtype(), DType::Float64);
    }
}
