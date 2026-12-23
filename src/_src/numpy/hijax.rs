//! Frontend contracts from `jax/_src/numpy/hijax.py`.

use std::collections::{BTreeMap, BTreeSet};

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::{DType, DTypeKind};

use super::lax_numpy::host_array;

pub use crate::_src::hijax::HiPrimitiveSpec;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Methods accepted by the source `SearchSorted` primitive.
pub const SEARCH_SORTED_METHODS: &[&str] = &["compare_all", "scan", "scan_unrolled", "sort"];

/// Validated parameter and shape descriptor for `SearchSorted`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchSortedContract {
    pub side: String,
    pub dimension: usize,
    pub batch_dims: usize,
    pub method: String,
    pub out_dtype: DType,
    pub out_shape: Vec<usize>,
}

impl SearchSortedContract {
    pub fn new(
        sorted_arr: &CoreIrValue,
        query: &CoreIrValue,
        side: &str,
        dimension: isize,
        batch_dims: isize,
        method: &str,
        out_dtype: DType,
    ) -> Result<Self, CoreIrError> {
        let sorted = host_array(sorted_arr)?;
        let query = host_array(query)?;
        if sorted.dtype() != query.dtype() {
            return Err(value_error(format!(
                "dtypes of sorted_arr and query must match; got {} and {}",
                sorted.dtype().name(),
                query.dtype().name()
            )));
        }
        if !matches!(side, "left" | "right") {
            return Err(value_error(format!(
                "invalid argument side='{side}', expected 'left' or 'right'"
            )));
        }
        if !SEARCH_SORTED_METHODS.contains(&method) {
            return Err(value_error(format!(
                "invalid argument method='{method}', expected one of {SEARCH_SORTED_METHODS:?}"
            )));
        }
        if !matches!(
            out_dtype.kind(),
            DTypeKind::SignedInteger | DTypeKind::UnsignedInteger
        ) {
            return Err(value_error(format!(
                "out_dtype should be an integer type; got {}",
                out_dtype.name()
            )));
        }

        let sorted_shape = sorted.shape();
        let query_shape = query.shape();
        if batch_dims < 0 || batch_dims as usize >= sorted_shape.len() {
            return Err(value_error(format!(
                "batch_dims={batch_dims} must be in range [0, {})",
                sorted_shape.len()
            )));
        }
        if dimension < batch_dims || dimension < 0 || dimension as usize >= sorted_shape.len() {
            return Err(value_error(format!(
                "dimension={dimension} must be in range [{batch_dims}, {})",
                sorted_shape.len()
            )));
        }
        let batch_dims = batch_dims as usize;
        let dimension = dimension as usize;
        let sorted_batch = &sorted_shape[..batch_dims];
        let query_batch = query_shape.get(..batch_dims).unwrap_or(query_shape);
        if query_shape.len() < batch_dims || sorted_batch != query_batch {
            return Err(value_error(format!(
                "batch dimension sizes must match; got {sorted_batch:?} != {query_batch:?}"
            )));
        }

        let mut out_shape = Vec::with_capacity(sorted_shape.len() + query_shape.len());
        out_shape.extend_from_slice(&sorted_shape[..dimension]);
        out_shape.extend_from_slice(&sorted_shape[dimension + 1..]);
        out_shape.extend_from_slice(&query_shape[batch_dims..]);
        Ok(Self {
            side: side.to_owned(),
            dimension,
            batch_dims,
            method: method.to_owned(),
            out_dtype,
            out_shape,
        })
    }
}

/// Validated parameter and output-shape descriptor for `Nonzero`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NonzeroContract {
    pub size: usize,
    pub axes: Vec<usize>,
    pub out_dtype: DType,
    pub out_shape: Vec<usize>,
    pub fill_value_count: usize,
}

impl NonzeroContract {
    pub fn new(
        a: &CoreIrValue,
        size: isize,
        axes: Option<&[isize]>,
        fill_values: &[&CoreIrValue],
        out_dtype: DType,
    ) -> Result<Self, CoreIrError> {
        let array = host_array(a)?;
        if size < 0 {
            return Err(value_error(format!("size must be a positive integer; got size={size}")));
        }
        let axes: Vec<usize> = match axes {
            Some(axes) => axes
                .iter()
                .map(|&axis| {
                    super::util::canonicalize_axis(axis, array.ndim())
                        .map_err(value_error)
                })
                .collect::<Result<_, _>>()?,
            None => (0..array.ndim()).collect(),
        };
        let mut seen = BTreeSet::new();
        if axes.iter().any(|axis| !seen.insert(*axis)) {
            return Err(value_error(format!("duplicate axes are not allowed: {axes:?}")));
        }
        if !fill_values.is_empty() && fill_values.len() != axes.len() {
            return Err(value_error(format!(
                "Expected {} fill values, got {}",
                axes.len(),
                fill_values.len()
            )));
        }
        for fill_value in fill_values {
            let fill = host_array(fill_value)?;
            if !fill.shape().is_empty() {
                return Err(value_error("fill_value must be a scalar or tuple of scalars"));
            }
            if fill.dtype() != out_dtype {
                return Err(value_error(format!(
                    "Expected fill values to have dtype {}, got {}",
                    out_dtype.name(),
                    fill.dtype().name()
                )));
            }
        }
        let batch_shape: Vec<usize> = array
            .shape()
            .iter()
            .enumerate()
            .filter_map(|(axis, &size)| (!axes.contains(&axis)).then_some(size))
            .collect();
        let mut out_shape = batch_shape;
        out_shape.push(size as usize);
        Ok(Self {
            size: size as usize,
            axes,
            out_dtype,
            out_shape,
            fill_value_count: fill_values.len(),
        })
    }
}

/// Optimization choices accepted by the source `Einsum` primitive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EinsumOptimize {
    Auto,
    Optimal,
    Unoptimized,
    Path(Vec<Vec<usize>>),
}

impl Default for EinsumOptimize {
    fn default() -> Self {
        Self::Auto
    }
}

/// Normalized einsum parameters handed to the existing einsum implementation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EinsumContract {
    pub subscripts: String,
    pub optimize: EinsumOptimize,
    pub precision: Option<String>,
    pub preferred_element_type: Option<DType>,
    pub operand_count: usize,
}

impl EinsumContract {
    pub fn new(
        subscripts: &str,
        operand_shapes: &[&[usize]],
        optimize: EinsumOptimize,
        precision: Option<&str>,
        preferred_element_type: Option<DType>,
    ) -> Result<Self, CoreIrError> {
        let compact: String = subscripts.chars().filter(|ch| !ch.is_whitespace()).collect();
        if compact.is_empty() {
            return Err(value_error("einsum subscripts must not be empty"));
        }
        let pieces: Vec<&str> = compact.split("->").collect();
        if pieces.len() > 2 {
            return Err(value_error(format!("invalid einsum subscripts {subscripts:?}")));
        }
        let inputs: Vec<&str> = pieces[0].split(',').collect();
        if inputs.len() != operand_shapes.len() || inputs.iter().any(|input| input.is_empty()) {
            return Err(value_error(format!(
                "einsum has {} inputs but received {} operands",
                inputs.len(),
                operand_shapes.len()
            )));
        }
        let mut dimensions = BTreeMap::new();
        for (input, shape) in inputs.iter().zip(operand_shapes.iter()) {
            validate_einsum_term(input, shape, &mut dimensions)?;
        }
        let output = match pieces.get(1).copied() {
            Some(output) => {
                validate_einsum_output(output, &dimensions)?;
                output.to_owned()
            }
            None => {
                let mut output = String::new();
                if compact.contains("...") {
                    output.push_str("...");
                }
                output.extend(
                    dimensions
                        .keys()
                        .filter(|label| {
                            inputs.iter().filter(|input| input.contains(**label)).count() == 1
                        })
                        .copied(),
                );
                output
            }
        };
        Ok(Self {
            subscripts: format!("{}->{output}", inputs.join(",")),
            optimize,
            precision: precision.map(str::to_owned),
            preferred_element_type,
            operand_count: operand_shapes.len(),
        })
    }

    /// Delegate numerical execution to the existing `ndarray-einsum` wrapper.
    pub fn execute_f64(
        &self,
        operands: &[(&[usize], &[f64])],
    ) -> Result<(Vec<usize>, Vec<f64>), CoreIrError> {
        if operands.len() != self.operand_count {
            return Err(value_error(format!(
                "einsum has {} inputs but received {} operands",
                self.operand_count,
                operands.len()
            )));
        }
        super::einsum::einsum(&self.subscripts, operands)
    }
}

fn validate_einsum_term(
    term: &str,
    shape: &[usize],
    dimensions: &mut BTreeMap<char, usize>,
) -> Result<(), CoreIrError> {
    let ellipsis = term.matches("...").count();
    let labels = term.replace("...", "");
    if labels.contains('.') || ellipsis > 1 || (ellipsis == 0 && labels.chars().count() != shape.len())
    {
        return Err(value_error(format!("invalid einsum term {term:?}")));
    }
    if ellipsis > 0 && labels.chars().count() > shape.len() {
        return Err(value_error(format!("einsum term {term:?} has too many labels")));
    }
    for (label, &size) in labels.chars().zip(shape.iter().rev().take(labels.chars().count()).rev()) {
        if !label.is_ascii_alphabetic() {
            return Err(value_error(format!("invalid einsum label {label:?}")));
        }
        if let Some(previous) = dimensions.insert(label, size) {
            if previous != size {
                return Err(value_error(format!(
                    "einsum label {label:?} has inconsistent sizes {previous} and {size}"
                )));
            }
        }
    }
    Ok(())
}

fn validate_einsum_output(output: &str, dimensions: &BTreeMap<char, usize>) -> Result<(), CoreIrError> {
    let labels = output.replace("...", "");
    if labels.contains('.') || output.matches("...").count() > 1 {
        return Err(value_error(format!("invalid einsum output {output:?}")));
    }
    let mut seen = BTreeSet::new();
    for label in labels.chars() {
        if !label.is_ascii_alphabetic() || !seen.insert(label) {
            return Err(value_error(format!("invalid einsum output label {label:?}")));
        }
        if !dimensions.contains_key(&label) {
            return Err(value_error(format!("output label {label:?} does not occur in inputs")));
        }
    }
    Ok(())
}
