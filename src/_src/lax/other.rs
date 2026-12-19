//! Port of `jax/_src/lax/other.py`: convolution patches/unshared convolution,
//! `_wrap_between` and the overflow-free `logaddexp`/`logaddexp2` helpers with
//! their source JVP rules.
//!
//! The convolution helpers compose the translated `lax` primitives over the
//! host-array execution seam (`lax::conv_general_dilated`,
//! `lax::dot_general`), mirroring the primitive composition in the source.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::{DType, DTypeKind, isdtype};
use crate::_src::host_array::{HostArray, HostArrayError, Num, nums_to_storage};

use super::convolution::{
    ConvDimensionNumbersSpec, PaddingSpec, conv_dimension_numbers, conv_general_dilated,
};
use super::eval::value_as_host_array;
use super::lax::{self, PrecisionLike};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn assertion_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::AssertionError, message))
}

fn host_error(error: HostArrayError) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, error.to_string()))
}

fn dtype_of(value: &CoreIrValue) -> Result<DType, CoreIrError> {
    value_as_host_array(value).map(|array| array.dtype())
}

fn shape_of(value: &CoreIrValue) -> Result<Vec<usize>, CoreIrError> {
    value_as_host_array(value).map(|array| array.shape().to_vec())
}

fn canonicalize_axis(axis: isize, rank: usize) -> Result<usize, CoreIrError> {
    let resolved = if axis < 0 { axis + rank as isize } else { axis };
    if resolved < 0 || resolved >= rank as isize {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::IndexError,
            format!("axis {axis} is out of bounds for array of dimension {rank}"),
        )));
    }
    Ok(resolved as usize)
}

/// Source `lax._const`: a scalar constant in `example`'s dtype.
fn const_scalar(example: &CoreIrValue, value: f64) -> Result<CoreIrValue, CoreIrError> {
    let dtype = dtype_of(example)?;
    let storage = nums_to_storage(&[Num::F(value)], dtype);
    let array = HostArray::from_storage(Vec::new(), storage).map_err(host_error)?;
    Ok(Arc::new(array) as CoreIrValue)
}

/// Source `util.moveaxis` over translated arrays (`transpose` composition).
fn moveaxis_axes(
    value: &CoreIrValue,
    source: &[isize],
    destination: &[isize],
) -> Result<CoreIrValue, CoreIrError> {
    if source == destination {
        return Ok(value.clone());
    }
    let rank = shape_of(value)?.len();
    let source: Vec<usize> = source
        .iter()
        .map(|&axis| canonicalize_axis(axis, rank))
        .collect::<Result<_, _>>()?;
    let destination: Vec<usize> = destination
        .iter()
        .map(|&axis| canonicalize_axis(axis, rank))
        .collect::<Result<_, _>>()?;
    let mut permutation: Vec<usize> = (0..rank)
        .filter(|axis| !source.contains(axis))
        .collect();
    let mut pairs: Vec<(usize, usize)> = destination
        .iter()
        .copied()
        .zip(source.iter().copied())
        .collect();
    pairs.sort_unstable();
    for (destination, source) in pairs {
        permutation.insert(destination, source);
    }
    if permutation == (0..rank).collect::<Vec<_>>() {
        return Ok(value.clone());
    }
    lax::transpose(value, &permutation)
}

/// Source `lax._eye(dtype, (size, size))`: identity matrix in `dtype`.
fn eye(dtype: DType, size: usize) -> Result<CoreIrValue, CoreIrError> {
    let rows = lax::iota(DType::Int32, &[size, size], 0)?;
    let columns = lax::iota(DType::Int32, &[size, size], 1)?;
    let equal = lax::eq(&rows, &columns)?;
    lax::convert_element_type(&equal, dtype)
}

/// `conv_general_dilated_patches`: unshared convolution patches in the output
/// channel dimension.
///
/// `precision` is accepted for signature parity; the host-array kernel is
/// exact `f64`, so CPU precision modes have no effect (as upstream documents
/// for CPU backends).
#[allow(clippy::too_many_arguments)]
pub fn conv_general_dilated_patches(
    lhs: &CoreIrValue,
    filter_shape: &[usize],
    window_strides: &[usize],
    padding: &PaddingSpec<'_>,
    lhs_dilation: Option<&[usize]>,
    rhs_dilation: Option<&[usize]>,
    dimension_numbers: Option<&ConvDimensionNumbersSpec<'_>>,
    precision: Option<&PrecisionLike>,
    preferred_element_type: Option<DType>,
) -> Result<CoreIrValue, CoreIrError> {
    // Source normalizes `None` to `(precision, Precision.DEFAULT)`.
    let _ = lax::canonicalize_precision(precision).map_err(CoreIrError::Source)?;
    let lhs_array = lhs.clone();
    let lhs_shape = shape_of(&lhs_array)?;
    let mut rhs_operand_shape = vec![1usize, 1];
    rhs_operand_shape.extend_from_slice(filter_shape);
    let numbers = conv_dimension_numbers(&lhs_shape, &rhs_operand_shape, dimension_numbers)?;

    let spatial_size: usize = filter_shape.iter().product();
    let n_channels = *lhs_shape
        .get(numbers.lhs_spec[1])
        .ok_or_else(|| value_error("lhs_spec feature axis is out of bounds"))?;

    // Move separate `lhs` spatial locations into separate `rhs` channels.
    let mut rhs = eye(dtype_of(&lhs_array)?, spatial_size)?;
    rhs = lax::broadcast_in_dim(
        &rhs,
        &[n_channels, spatial_size, spatial_size],
        &[1, 2],
    )?;
    let mut patch_shape: Vec<isize> = vec![
        (n_channels * spatial_size) as isize,
        1,
    ];
    patch_shape.extend(filter_shape.iter().map(|&dim| dim as isize));
    rhs = lax::reshape(&rhs, &patch_shape)?;
    rhs = moveaxis_axes(
        &rhs,
        &[0, 1],
        &[numbers.rhs_spec[0] as isize, numbers.rhs_spec[1] as isize],
    )?;

    conv_general_dilated(
        &lhs_array,
        &rhs,
        window_strides,
        padding,
        lhs_dilation,
        rhs_dilation,
        Some(&ConvDimensionNumbersSpec::Permutations(&numbers)),
        n_channels,
        1,
        preferred_element_type,
    )
}

/// `conv_general_dilated_local`: locally connected (unshared) convolution.
#[allow(clippy::too_many_arguments)]
pub fn conv_general_dilated_local(
    lhs: &CoreIrValue,
    rhs: &CoreIrValue,
    window_strides: &[usize],
    padding: &PaddingSpec<'_>,
    filter_shape: &[usize],
    lhs_dilation: Option<&[usize]>,
    rhs_dilation: Option<&[usize]>,
    dimension_numbers: Option<&ConvDimensionNumbersSpec<'_>>,
    precision: Option<&PrecisionLike>,
) -> Result<CoreIrValue, CoreIrError> {
    let lhs_array = lhs.clone();
    let canonical = lax::canonicalize_precision(precision).map_err(CoreIrError::Source)?;
    let lhs_precision = match canonical {
        None => None,
        Some((lhs_precision, _)) => Some(PrecisionLike::Single(lhs_precision)),
    };

    let patches = conv_general_dilated_patches(
        &lhs_array,
        filter_shape,
        window_strides,
        padding,
        lhs_dilation,
        rhs_dilation,
        dimension_numbers,
        lhs_precision.as_ref(),
        None,
    )?;

    let lhs_shape = shape_of(&lhs_array)?;
    let mut rhs_operand_shape = vec![1usize, 1];
    rhs_operand_shape.extend_from_slice(filter_shape);
    let numbers = conv_dimension_numbers(&lhs_shape, &rhs_operand_shape, dimension_numbers)?;

    let lhs_c_dims = vec![numbers.out_spec[1]];
    let rhs_c_dims = vec![numbers.rhs_spec[1]];

    let mut lhs_b_dims: Vec<usize> = numbers.out_spec[2..].to_vec();
    let mut rhs_b_dims: Vec<usize> = numbers.rhs_spec[2..].to_vec();
    let mut order: Vec<usize> = (0..rhs_b_dims.len()).collect();
    order.sort_by_key(|&index| lhs_b_dims[index]);
    rhs_b_dims = order.iter().map(|&index| rhs_b_dims[index]).collect();
    lhs_b_dims.sort_unstable();

    let dimension_numbers = ((lhs_c_dims, rhs_c_dims), (lhs_b_dims, rhs_b_dims));
    let out = lax::dot_general(&patches, rhs, &dimension_numbers)?;
    moveaxis_axes(
        &out,
        &[-2, -1],
        &[numbers.out_spec[0] as isize, numbers.out_spec[1] as isize],
    )
}

/// Source `_wrap_between`: wrap `x` into `[-a, a]`.
fn wrap_between(x: &CoreIrValue, bound: f64) -> Result<CoreIrValue, CoreIrError> {
    let a = const_scalar(x, bound)?;
    let two_a = const_scalar(x, 2.0 * bound)?;
    let zero = const_scalar(x, 0.0)?;
    let rem = lax::rem(&lax::add(x, &a)?, &two_a)?;
    let rem = lax::select(&lax::lt(&rem, &zero)?, &lax::add(&rem, &two_a)?, &rem)?;
    lax::sub(&rem, &a)
}

fn assert_same_dtype(x1: &CoreIrValue, x2: &CoreIrValue) -> Result<(), CoreIrError> {
    if dtype_of(x1)? != dtype_of(x2)? {
        return Err(assertion_error(""));
    }
    Ok(())
}

/// `logaddexp`: `log(exp(x1) + exp(x2))` without overflow.
pub fn logaddexp(x1: &CoreIrValue, x2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    assert_same_dtype(x1, x2)?;
    let dtype = dtype_of(x1)?;
    let amax = lax::max(x1, x2)?;
    if isdtype(dtype, DTypeKind::RealFloating) {
        let delta = lax::sub(x1, x2)?;
        let both = lax::add(x1, x2)?;
        let isnan = lax::ne(&delta, &delta)?;
        let stable = lax::add(
            &amax,
            &lax::log1p(&lax::exp(&lax::neg(&lax::abs(&delta)?)?)?)?,
        )?;
        lax::select(&isnan, &both, &stable)
    } else if isdtype(dtype, DTypeKind::ComplexFloating) {
        let twice_amax = lax::mul(&amax, &const_scalar(&amax, 2.0)?)?;
        let delta = lax::sub(&lax::add(x1, x2)?, &twice_amax)?;
        let out = lax::add(&amax, &lax::log1p(&lax::exp(&delta)?)?)?;
        let wrapped = wrap_between(&lax::imag(&out)?, std::f64::consts::PI)?;
        lax::complex(&lax::real(&out)?, &wrapped)
    } else {
        Err(value_error(format!(
            "logaddexp requires floating-point or complex inputs; got {dtype:?}"
        )))
    }
}

/// Source `_logaddexp_jvp`.
pub fn logaddexp_jvp(
    primals: (&CoreIrValue, &CoreIrValue),
    tangents: (&CoreIrValue, &CoreIrValue),
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let (x1, x2) = primals;
    let (t1, t2) = tangents;
    let primal_out = logaddexp(x1, x2)?;
    let tangent_out = lax::add(
        &lax::mul(t1, &lax::logistic(&lax::sub(x1, x2)?)?)?,
        &lax::mul(t2, &lax::logistic(&lax::sub(x2, x1)?)?)?,
    )?;
    Ok((primal_out, tangent_out))
}

/// `logaddexp2`: `log2(exp2(x1) + exp2(x2))` without overflow.
pub fn logaddexp2(x1: &CoreIrValue, x2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    assert_same_dtype(x1, x2)?;
    let dtype = dtype_of(x1)?;
    let amax = lax::max(x1, x2)?;
    let ln2 = std::f64::consts::LN_2;
    let invln2 = const_scalar(&amax, 1.0 / ln2)?;
    if isdtype(dtype, DTypeKind::RealFloating) {
        let delta = lax::sub(x1, x2)?;
        let both = lax::add(x1, x2)?;
        let isnan = lax::ne(&delta, &delta)?;
        let stable = lax::add(
            &amax,
            &lax::mul(
                &invln2,
                &lax::log1p(&lax::exp2(&lax::neg(&lax::abs(&delta)?)?)?)?,
            )?,
        )?;
        lax::select(&isnan, &both, &stable)
    } else if isdtype(dtype, DTypeKind::ComplexFloating) {
        let twice_amax = lax::mul(&amax, &const_scalar(&amax, 2.0)?)?;
        let delta = lax::sub(&lax::add(x1, x2)?, &twice_amax)?;
        let out = lax::add(
            &amax,
            &lax::mul(&invln2, &lax::log1p(&lax::exp2(&delta)?)?)?,
        )?;
        let wrapped = wrap_between(&lax::imag(&out)?, std::f64::consts::PI / ln2)?;
        lax::complex(&lax::real(&out)?, &wrapped)
    } else {
        Err(value_error(format!(
            "logaddexp2 requires floating-point or complex inputs; got {dtype:?}"
        )))
    }
}

/// Source `_logaddexp2_jvp`.
pub fn logaddexp2_jvp(
    primals: (&CoreIrValue, &CoreIrValue),
    tangents: (&CoreIrValue, &CoreIrValue),
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let (x1, x2) = primals;
    let (t1, t2) = tangents;
    let primal_out = logaddexp2(x1, x2)?;
    let ln2 = const_scalar(x1, std::f64::consts::LN_2)?;
    let tangent_out = lax::add(
        &lax::mul(
            t1,
            &lax::logistic(&lax::mul(&lax::sub(x1, x2)?, &ln2)?)?,
        )?,
        &lax::mul(
            t2,
            &lax::logistic(&lax::mul(&lax::sub(x2, x1)?, &ln2)?)?,
        )?,
    )?;
    Ok((primal_out, tangent_out))
}
