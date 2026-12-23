//! Port of `jax/_src/lax/convolution.py`.
//!
//! Scope: dimension-number canonicalization, padding resolution and the
//! `conv_general_dilated` entry point over the host-array execution seam, plus
//! the dilated output-length helper.
//!
//! Provider boundary: `batch_group_count != 1` is not implemented by the host
//! convolution kernel; it reports an explicit `NotImplementedError` rather than
//! silently computing the ungrouped convolution.

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

use super::eval::value_as_host_array;
use super::lax;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::NotImplementedError, message))
}

/// Compute 1-D dilated convolution output length (`VALID` / `SAME` / explicit).
pub fn conv_output_length(
    input_size: usize,
    filter_size: usize,
    stride: usize,
    pad_low: usize,
    pad_high: usize,
    lhs_dilation: usize,
    rhs_dilation: usize,
) -> Result<usize, CoreIrError> {
    if stride == 0 || lhs_dilation == 0 || rhs_dilation == 0 {
        return Err(value_error("stride and dilations must be positive"));
    }
    let eff_input = if input_size == 0 {
        0
    } else {
        (input_size - 1) * lhs_dilation + 1
    };
    let eff_filter = if filter_size == 0 {
        0
    } else {
        (filter_size - 1) * rhs_dilation + 1
    };
    let padded = eff_input + pad_low + pad_high;
    if padded < eff_filter {
        return Ok(0);
    }
    Ok((padded - eff_filter) / stride + 1)
}

/// Source `ConvDimensionNumbers`: per-operand dimension permutations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConvDimensionNumbers {
    /// `(batch, feature, spatial...)` axis indices of `lhs`.
    pub lhs_spec: Vec<usize>,
    /// `(output feature, input feature, spatial...)` axis indices of `rhs`.
    pub rhs_spec: Vec<usize>,
    /// `(batch, feature, spatial...)` axis indices of the output.
    pub out_spec: Vec<usize>,
}

/// Source `ConvGeneralDilatedDimensionNumbers` argument forms.
#[derive(Clone, Copy, Debug)]
pub enum ConvDimensionNumbersSpec<'a> {
    /// The 3-tuple `(lhs_spec, rhs_spec, out_spec)` of character strings.
    Strings {
        /// `lhs` dimension spec.
        lhs_spec: &'a str,
        /// `rhs` dimension spec.
        rhs_spec: &'a str,
        /// Output dimension spec.
        out_spec: &'a str,
    },
    /// An already-canonicalized `ConvDimensionNumbers`.
    Permutations(&'a ConvDimensionNumbers),
}

/// Source `PaddingType` argument forms of `conv_general_dilated`.
#[derive(Clone, Copy, Debug)]
pub enum PaddingSpec<'a> {
    /// `'VALID'`, `'SAME'` or `'SAME_LOWER'`.
    Type(lax::PaddingType),
    /// Per-spatial-dimension `(low, high)` pairs.
    Explicit(&'a [(isize, isize)]),
}

impl PaddingSpec<'_> {
    fn is_type(&self) -> bool {
        matches!(self, PaddingSpec::Type(_))
    }
}

fn python_tuple(values: &[usize]) -> String {
    match values {
        [] => "()".to_owned(),
        [single] => format!("({single},)"),
        values => format!(
            "({})",
            values
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn take_permutation(shape: &[usize], permutation: &[usize]) -> Vec<usize> {
    permutation
        .iter()
        .filter_map(|&axis| shape.get(axis).copied())
        .collect()
}

/// Source `conv_general_permutations`.
pub fn conv_general_permutations(
    lhs_spec: &str,
    rhs_spec: &str,
    out_spec: &str,
) -> Result<ConvDimensionNumbers, CoreIrError> {
    let specs = [lhs_spec, rhs_spec, out_spec];
    let charpairs = [('N', 'C'), ('O', 'I'), ('N', 'C')];
    for (index, (first, second)) in charpairs.iter().enumerate() {
        let spec = specs[index];
        if spec.matches(*first).count() != 1 || spec.matches(*second).count() != 1 {
            return Err(type_error(format!(
                "convolution dimension_numbers[{index}] must contain the characters '{first}' and \
                 '{second}' exactly once, got {spec}."
            )));
        }
        let mut chars: Vec<char> = spec.chars().collect();
        chars.sort_unstable();
        chars.dedup();
        if chars.len() != spec.chars().count() {
            return Err(type_error(format!(
                "convolution dimension_numbers[{index}] cannot have duplicate characters, got \
                 {spec}."
            )));
        }
    }
    let spatial_set = |spec: &str, pair: (char, char)| -> Vec<char> {
        let mut chars: Vec<char> = spec.chars().filter(|c| *c != pair.0 && *c != pair.1).collect();
        chars.sort_unstable();
        chars
    };
    if spatial_set(lhs_spec, charpairs[0]) != spatial_set(rhs_spec, charpairs[1])
        || spatial_set(lhs_spec, charpairs[0]) != spatial_set(out_spec, charpairs[2])
    {
        return Err(type_error(format!(
            "convolution dimension_numbers elements must each have the same set of spatial \
             characters, got ({lhs_spec}, {rhs_spec}, {out_spec})."
        )));
    }
    let getperm = |spec: &str, pair: (char, char), sort_by_rhs: bool| -> Vec<usize> {
        let mut spatial: Vec<usize> = spec
            .chars()
            .enumerate()
            .filter(|(_, c)| *c != pair.0 && *c != pair.1)
            .map(|(index, _)| index)
            .collect();
        if sort_by_rhs {
            let rhs_chars: Vec<char> = rhs_spec.chars().collect();
            spatial.sort_by_key(|&index| {
                rhs_chars
                    .iter()
                    .position(|c| *c == spec.chars().nth(index).expect("axis character exists"))
                    .unwrap_or(usize::MAX)
            });
        }
        let mut permutation = vec![
            spec.find(pair.0).expect("batch character exists"),
            spec.find(pair.1).expect("feature character exists"),
        ];
        permutation.extend(spatial);
        permutation
    };
    Ok(ConvDimensionNumbers {
        lhs_spec: getperm(lhs_spec, charpairs[0], true),
        rhs_spec: getperm(rhs_spec, charpairs[1], false),
        out_spec: getperm(out_spec, charpairs[2], true),
    })
}

/// Source `conv_dimension_numbers`.
pub fn conv_dimension_numbers(
    lhs_shape: &[usize],
    rhs_shape: &[usize],
    dimension_numbers: Option<&ConvDimensionNumbersSpec<'_>>,
) -> Result<ConvDimensionNumbers, CoreIrError> {
    if let Some(ConvDimensionNumbersSpec::Permutations(numbers)) = dimension_numbers {
        return Ok((*numbers).clone());
    }
    if lhs_shape.len() != rhs_shape.len() {
        return Err(type_error(format!(
            "convolution requires lhs and rhs ndim to be equal, got {} and {}.",
            lhs_shape.len(),
            rhs_shape.len()
        )));
    }
    match dimension_numbers {
        None => {
            let iota: Vec<usize> = (0..lhs_shape.len()).collect();
            Ok(ConvDimensionNumbers {
                lhs_spec: iota.clone(),
                rhs_spec: iota.clone(),
                out_spec: iota,
            })
        }
        Some(ConvDimensionNumbersSpec::Strings {
            lhs_spec,
            rhs_spec,
            out_spec,
        }) => {
            for (index, spec) in [lhs_spec, rhs_spec, out_spec].iter().enumerate() {
                if spec.chars().count() != lhs_shape.len() {
                    return Err(type_error(format!(
                        "convolution dimension_numbers[{index}] must have len equal to the ndim of \
                         lhs and rhs, got {} for lhs and rhs shapes {} and {}.",
                        spec.chars().count(),
                        python_tuple(lhs_shape),
                        python_tuple(rhs_shape)
                    )));
                }
            }
            conv_general_permutations(lhs_spec, rhs_spec, out_spec)
        }
        Some(ConvDimensionNumbersSpec::Permutations(_)) => unreachable!("handled above"),
    }
}

/// Render a dimension permutation as the role-string form used by
/// [`super::lax::conv_general_dilated`] and the host convolution kernel.
///
/// `lhs`/output permutations use `('N', 'C')`; the `rhs` permutation uses
/// `('O', 'I')`. Spatial axes become the digits `0..9` in `rhs_spec` order.
pub fn spec_roles(permutation: &[usize], batch: char, feature: char) -> String {
    let mut roles = vec!['?'; permutation.len()];
    if let Some(&batch_axis) = permutation.first() {
        if let Some(slot) = roles.get_mut(batch_axis) {
            *slot = batch;
        }
    }
    if let Some(&feature_axis) = permutation.get(1) {
        if let Some(slot) = roles.get_mut(feature_axis) {
            *slot = feature;
        }
    }
    for (spatial, &axis) in permutation.iter().enumerate().skip(2) {
        if let Some(slot) = roles.get_mut(axis) {
            *slot = char::from_digit((spatial - 2) as u32, 10).unwrap_or('0');
        }
    }
    roles.into_iter().collect()
}

fn shape_of(value: &CoreIrValue) -> Result<Vec<usize>, CoreIrError> {
    value_as_host_array(value).map(|array| array.shape().to_vec())
}

/// Source `conv_general_dilated`: resolve the dimension numbers and padding,
/// then bind the convolution primitive.
#[allow(clippy::too_many_arguments)]
pub fn conv_general_dilated(
    lhs: &CoreIrValue,
    rhs: &CoreIrValue,
    window_strides: &[usize],
    padding: &PaddingSpec<'_>,
    lhs_dilation: Option<&[usize]>,
    rhs_dilation: Option<&[usize]>,
    dimension_numbers: Option<&ConvDimensionNumbersSpec<'_>>,
    feature_group_count: usize,
    batch_group_count: usize,
    preferred_element_type: Option<DType>,
) -> Result<CoreIrValue, CoreIrError> {
    let lhs_shape = shape_of(lhs)?;
    let rhs_shape = shape_of(rhs)?;
    let numbers = conv_dimension_numbers(&lhs_shape, &rhs_shape, dimension_numbers)?;

    let lhs_rank = lhs_shape.len().saturating_sub(2);
    let rhs_rank = rhs_shape.len().saturating_sub(2);
    let lhs_dilation = match lhs_dilation {
        None => vec![1usize; lhs_rank],
        Some(values) => {
            if padding.is_type() && values.iter().any(|&factor| factor != 1) {
                return Err(value_error(
                    "String padding is not implemented for transposed convolution using this op. \
                     Please either exactly specify the required padding or use conv_transpose.",
                ));
            }
            values.to_vec()
        }
    };
    let rhs_dilation = match rhs_dilation {
        None => vec![1usize; rhs_rank],
        Some(values) => values.to_vec(),
    };

    let resolved_padding: Vec<(isize, isize)> =
        match padding {
            PaddingSpec::Type(kind) => {
                let lhs_spatial = take_permutation(&lhs_shape, &numbers.lhs_spec[2..]);
                let rhs_spatial = take_permutation(&rhs_shape, &numbers.rhs_spec[2..]);
                let effective: Result<Vec<num_bigint::BigInt>, SourceError> =
                    lax::dilate_shape(
                        &rhs_spatial
                            .iter()
                            .map(|&dim| num_bigint::BigInt::from(dim))
                            .collect::<Vec<_>>(),
                        &rhs_dilation
                            .iter()
                            .map(|&factor| num_bigint::BigInt::from(factor))
                            .collect::<Vec<_>>(),
                    );
                let patches = lax::padtype_to_pads(
                    &lhs_spatial
                        .iter()
                        .map(|&dim| num_bigint::BigInt::from(dim))
                        .collect::<Vec<_>>(),
                    &effective.map_err(CoreIrError::Source)?,
                    &window_strides
                        .iter()
                        .map(|&stride| num_bigint::BigInt::from(stride))
                        .collect::<Vec<_>>(),
                    *kind,
                )
                .map_err(CoreIrError::Source)?;
                patches
                    .into_iter()
                    .map(|(low, high)| {
                        (
                            low.to_string().parse::<isize>().unwrap_or(0),
                            high.to_string().parse::<isize>().unwrap_or(0),
                        )
                    })
                    .collect()
            }
            PaddingSpec::Explicit(pairs) => pairs.to_vec(),
        };

    if batch_group_count != 1 {
        return Err(not_implemented(
            "conv_general_dilated with batch_group_count != 1 has no host-array kernel in this \
             port; use the native backend",
        ));
    }
    let output = lax::conv_general_dilated(
        lhs,
        rhs,
        &spec_roles(&numbers.lhs_spec, 'N', 'C'),
        &spec_roles(&numbers.rhs_spec, 'O', 'I'),
        &spec_roles(&numbers.out_spec, 'N', 'C'),
        window_strides,
        &resolved_padding,
        &lhs_dilation,
        &rhs_dilation,
        feature_group_count,
    )?;
    match preferred_element_type {
        None => Ok(output),
        Some(dtype) => {
            if value_as_host_array(&output)?.dtype() == dtype {
                Ok(output)
            } else {
                lax::convert_element_type(&output, dtype)
            }
        }
    }
}

/// Source `_conv_general_vjp_lhs_padding`: padding that turns a convolution
/// into the transposed-convolution window reduction.
pub fn conv_vjp_lhs_padding(
    in_shape: &[usize],
    window_dimensions: &[usize],
    window_strides: &[usize],
    out_shape: &[usize],
    padding: &[(isize, isize)],
    lhs_dilation: &[usize],
    rhs_dilation: &[usize],
) -> Vec<(isize, isize)> {
    let dilate = |shape: &[usize], dilation: &[usize]| -> Vec<isize> {
        let factors: Vec<usize> = std::iter::repeat_n(1usize, shape.len().saturating_sub(dilation.len()))
            .chain(dilation.iter().copied())
            .collect();
        shape
            .iter()
            .zip(factors.iter())
            .map(|(&dim, &factor)| {
                if factor == 1 {
                    dim as isize
                } else {
                    ((dim as isize - 1) * factor as isize + 1).max(0)
                }
            })
            .collect()
    };
    let lhs_dilated_shape = dilate(in_shape, lhs_dilation);
    let rhs_dilated_shape = dilate(window_dimensions, rhs_dilation);
    let out_dilated_shape = dilate(out_shape, window_strides);
    let mut pads = Vec::with_capacity(in_shape.len());
    for index in 0..in_shape.len() {
        let low = padding.get(index).copied().unwrap_or((0, 0)).0;
        let pad_before = rhs_dilated_shape[index] - low - 1;
        let pad_after = lhs_dilated_shape[index] + rhs_dilated_shape[index] - 1
            - out_dilated_shape[index]
            - pad_before;
        pads.push((pad_before, pad_after));
    }
    pads
}
