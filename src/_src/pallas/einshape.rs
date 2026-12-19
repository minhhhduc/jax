//! Port of `jax/_src/pallas/einshape.py` (equation parser and transform specs).

use std::collections::BTreeMap;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
pub use crate::_src::pallas::utils::cdiv;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Source `SplitDims`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitDims {
    pub index: usize,
    pub sizes: Vec<usize>,
}

impl SplitDims {
    pub fn transform_shape(&self, shape: &[usize]) -> Vec<usize> {
        let mut out = Vec::with_capacity(shape.len() - 1 + self.sizes.len());
        out.extend_from_slice(&shape[..self.index]);
        out.extend_from_slice(&self.sizes);
        out.extend_from_slice(&shape[self.index + 1..]);
        out
    }
}

/// Source `MergeDims`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MergeDims {
    pub index: usize,
    pub count: usize,
}

impl MergeDims {
    pub fn transform_shape(&self, shape: &[usize]) -> Vec<usize> {
        let merged: usize = shape[self.index..self.index + self.count].iter().product();
        let mut out = Vec::with_capacity(shape.len() + 1 - self.count);
        out.extend_from_slice(&shape[..self.index]);
        out.push(merged);
        out.extend_from_slice(&shape[self.index + self.count..]);
        out
    }
}

/// Source `Transpose`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transpose {
    pub permutation: Vec<usize>,
}

impl Transpose {
    pub fn transform_shape(&self, shape: &[usize]) -> Vec<usize> {
        self.permutation.iter().map(|&i| shape[i]).collect()
    }
}

/// Source `Transform = SplitDims | MergeDims | Transpose`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Transform {
    Split(SplitDims),
    Merge(MergeDims),
    Transpose(Transpose),
}

impl Transform {
    pub fn transform_shape(&self, shape: &[usize]) -> Vec<usize> {
        match self {
            Self::Split(s) => s.transform_shape(shape),
            Self::Merge(m) => m.transform_shape(shape),
            Self::Transpose(t) => t.transform_shape(shape),
        }
    }
}

/// Validates an `"lhs->rhs"` einshape specification contains both sides.
pub fn validate_einshape_spec(spec: &str) -> Result<(&str, &str), &'static str> {
    let mut parts = spec.split("->");
    let lhs = parts.next().map(str::trim).unwrap_or("");
    let rhs = parts.next().map(str::trim).ok_or("einshape spec missing '->'")?;
    if parts.next().is_some() {
        return Err("einshape spec must contain exactly one '->'");
    }
    if lhs.is_empty() || rhs.is_empty() {
        return Err("einshape lhs and rhs must be non-empty");
    }
    Ok((lhs, rhs))
}

/// Exact translation of `_parse_side`.
pub fn parse_side(raw: &str) -> Result<Vec<Vec<char>>, CoreIrError> {
    let s: String = raw.chars().filter(|&c| c != ' ').collect();
    let chars: Vec<char> = s.chars().collect();
    let mut groups = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '(' {
            let mut j = i + 1;
            while j < chars.len() && chars[j] != ')' {
                j += 1;
            }
            if j == chars.len() {
                return Err(value_error(format!("Unmatched parenthesis in '{s}'")));
            }
            groups.push(chars[i + 1..j].to_vec());
            i = j + 1;
        } else if chars[i] == ')' {
            return Err(value_error(format!("Unmatched parenthesis in '{s}'")));
        } else {
            groups.push(vec![chars[i]]);
            i += 1;
        }
    }
    Ok(groups)
}

/// Exact translation of `_parse_equation`.
pub fn parse_equation(equation: &str) -> Result<(Vec<Vec<char>>, Vec<Vec<char>>), CoreIrError> {
    if equation.matches("->").count() != 1 {
        return Err(value_error("Equation must contain exactly one '->'"));
    }
    let (lhs, rhs) = equation.split_once("->").unwrap();
    Ok((parse_side(lhs)?, parse_side(rhs)?))
}

/// Exact translation of `_get_einshape_dims` for LHS dim inference.
pub fn get_einshape_dims(
    parsed_side: &[Vec<char>],
    shape: &[usize],
    sizes: &BTreeMap<char, usize>,
) -> Result<BTreeMap<char, usize>, CoreIrError> {
    let mut dim_sizes = BTreeMap::new();
    for (i, group) in parsed_side.iter().enumerate() {
        let shape_val = shape[i];
        if group.len() == 1 {
            let name = group[0];
            if let Some(&prev) = dim_sizes.get(&name)
                && prev != shape_val
            {
                return Err(value_error(format!(
                    "Inconsistent size for {name}: {prev} vs {shape_val}"
                )));
            }
            dim_sizes.insert(name, shape_val);
        } else {
            let mut known_product = 1_usize;
            let mut unknown = Vec::new();
            for &name in group {
                if let Some(&sz) = sizes.get(&name) {
                    dim_sizes.insert(name, sz);
                    known_product *= sz;
                } else if let Some(&sz) = dim_sizes.get(&name) {
                    known_product *= sz;
                } else {
                    unknown.push(name);
                }
            }
            if unknown.is_empty() {
                if known_product != shape_val {
                    return Err(value_error(format!(
                        "Size mismatch for group {group:?}: expected {shape_val}, got {known_product}"
                    )));
                }
            } else if unknown.len() == 1 {
                if known_product == 0 || !shape_val.is_multiple_of(known_product) {
                    return Err(value_error(format!(
                        "Cannot split size {shape_val} with known sizes {known_product}"
                    )));
                }
                dim_sizes.insert(unknown[0], shape_val / known_product);
            } else {
                return Err(value_error(format!(
                    "Multiple unknown dimensions {unknown:?} in group {group:?}"
                )));
            }
        }
    }
    Ok(dim_sizes)
}
