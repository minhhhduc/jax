//! Port of `jax/_src/pallas/einshape.py` (equation parser and transform specs).

use std::collections::BTreeMap;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
pub use crate::_src::pallas::utils::cdiv;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn overflow_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, message))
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

    pub fn try_transform_shape(&self, shape: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        match self {
            Self::Split(split) => {
                if split.index >= shape.len() {
                    return Err(value_error(format!(
                        "SplitDims index {} is out of bounds for shape {:?}",
                        split.index, shape
                    )));
                }
                Ok(split.transform_shape(shape))
            }
            Self::Merge(merge) => {
                let end = merge.index.checked_add(merge.count).ok_or_else(|| {
                    overflow_error("MergeDims index and count overflowed the shape rank")
                })?;
                if merge.count == 0 || end > shape.len() {
                    return Err(value_error(format!(
                        "MergeDims ({}, {}) is out of bounds for shape {:?}",
                        merge.index, merge.count, shape
                    )));
                }
                let merged = shape[merge.index..end]
                    .iter()
                    .try_fold(1usize, |product, &dim| product.checked_mul(dim))
                    .ok_or_else(|| overflow_error("einshape merged dimension exceeds usize"))?;
                let mut out = Vec::with_capacity(shape.len() + 1 - merge.count);
                out.extend_from_slice(&shape[..merge.index]);
                out.push(merged);
                out.extend_from_slice(&shape[end..]);
                Ok(out)
            }
            Self::Transpose(transpose) => {
                let mut out = Vec::with_capacity(transpose.permutation.len());
                for &index in &transpose.permutation {
                    let Some(&dim) = shape.get(index) else {
                        return Err(value_error(format!(
                            "Transpose index {index} is out of bounds for shape {:?}",
                            shape
                        )));
                    };
                    out.push(dim);
                }
                Ok(out)
            }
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
    if parsed_side.len() != shape.len() {
        return Err(value_error(format!(
            "Einshape side has {} groups but input has {} dims",
            parsed_side.len(),
            shape.len()
        )));
    }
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
                    known_product = known_product
                        .checked_mul(sz)
                        .ok_or_else(|| overflow_error("einshape split dimension exceeds usize"))?;
                } else if let Some(&sz) = dim_sizes.get(&name) {
                    known_product = known_product
                        .checked_mul(sz)
                        .ok_or_else(|| overflow_error("einshape split dimension exceeds usize"))?;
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
                let group_repr: Vec<String> = group
                    .iter()
                    .map(|name| format!("'{name}'"))
                    .collect();
                let unknown_repr: Vec<String> = unknown
                    .iter()
                    .map(|name| format!("'{name}'"))
                    .collect();
                return Err(value_error(format!(
                    "Ambiguous split for [{}] with size {shape_val}. Unknowns: [{}]. Provide \
                     sizes via kwargs.",
                    group_repr.join(", "),
                    unknown_repr.join(", ")
                )));
            }
        }
    }
    Ok(dim_sizes)
}

fn format_groups(groups: &[Vec<char>]) -> String {
    let inner: Vec<String> = groups
        .iter()
        .map(|group| {
            let names: Vec<String> = group
                .iter()
                .map(|name| format!("'{name}'"))
                .collect();
            format!("[{}]", names.join(", "))
        })
        .collect();
    format!("[{}]", inner.join(", "))
}

fn format_shape_usize(shape: &[usize]) -> String {
    let items: Vec<String> = shape.iter().map(ToString::to_string).collect();
    if items.len() == 1 {
        format!("({},)", items[0])
    } else {
        format!("({})", items.join(", "))
    }
}

/// Source `get_einshape_transforms`: parse an equation into split/transpose/
/// merge transforms for `input_shape`.
pub fn get_einshape_transforms(
    equation: &str,
    input_shape: &[usize],
    sizes: &BTreeMap<char, usize>,
) -> Result<Vec<Transform>, CoreIrError> {
    let (lhs, rhs) = parse_equation(equation)?;
    if lhs.len() != input_shape.len() {
        return Err(value_error(format!(
            "Equation LHS has {} groups but input has {} dims. LHS: {}, Input shape: {}",
            lhs.len(),
            input_shape.len(),
            format_groups(&lhs),
            format_shape_usize(input_shape)
        )));
    }
    let mut dim_sizes = get_einshape_dims(&lhs, input_shape, sizes)?;
    let flat_rhs: Vec<char> = rhs.iter().flatten().copied().collect();
    for name in flat_rhs {
        if !dim_sizes.contains_key(&name) {
            match sizes.get(&name) {
                Some(size) => {
                    dim_sizes.insert(name, *size);
                }
                None => {
                    return Err(value_error(format!("Unknown dimension {name} in RHS")));
                }
            }
        }
    }
    let mut ops: Vec<Transform> = Vec::new();
    // 1. Decompose LHS.
    let mut current_idx = 0usize;
    for group in &lhs {
        if group.len() > 1 {
            let atomic_sizes: Vec<usize> = group
                .iter()
                .map(|name| dim_sizes[name])
                .collect();
            ops.push(Transform::Split(SplitDims {
                index: current_idx,
                sizes: atomic_sizes,
            }));
            current_idx += group.len();
        } else {
            current_idx += 1;
        }
    }
    // 2. Transpose.
    let lhs_atomic: Vec<char> = lhs.iter().flatten().copied().collect();
    let rhs_atomic: Vec<char> = rhs.iter().flatten().copied().collect();
    let lhs_set: std::collections::BTreeSet<char> = lhs_atomic.iter().copied().collect();
    let rhs_set: std::collections::BTreeSet<char> = rhs_atomic.iter().copied().collect();
    if lhs_set != rhs_set {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "Only reordering/splitting/merging supported (no broadcast yet).",
        )));
    }
    if lhs_atomic != rhs_atomic {
        let permutation: Vec<usize> = rhs_atomic
            .iter()
            .map(|name| {
                lhs_atomic
                    .iter()
                    .position(|candidate| candidate == name)
                    .expect("names match by set equality")
            })
            .collect();
        ops.push(Transform::Transpose(Transpose { permutation }));
    }
    // 3. Compose RHS.
    let mut current_idx = 0usize;
    for group in &rhs {
        if group.len() > 1 {
            ops.push(Transform::Merge(MergeDims {
                index: current_idx,
                count: group.len(),
            }));
            current_idx += 1;
        } else {
            current_idx += 1;
        }
    }
    Ok(ops)
}

fn host_shape(value: &crate::_src::core::CoreIrValue) -> Result<Vec<usize>, CoreIrError> {
    crate::_src::lax::eval::value_as_host_array(value)
        .map(|array| array.shape().to_vec())
}

/// Source `_einshape`: reshape and transpose according to the equation.
pub fn einshape(
    equation: &str,
    value: &crate::_src::core::CoreIrValue,
    sizes: &BTreeMap<char, usize>,
) -> Result<crate::_src::core::CoreIrValue, CoreIrError> {
    let transforms = get_einshape_transforms(equation, &host_shape(value)?, sizes)?;
    let mut value = value.clone();
    for transform in transforms {
        match transform {
            Transform::Split(split) => {
                let new_shape =
                    Transform::Split(split).try_transform_shape(&host_shape(&value)?)?;
                let sizes: Vec<isize> = new_shape.iter().map(|&dim| dim as isize).collect();
                value = crate::_src::lax::lax::reshape(&value, &sizes)?;
            }
            Transform::Merge(merge) => {
                let new_shape =
                    Transform::Merge(merge).try_transform_shape(&host_shape(&value)?)?;
                let sizes: Vec<isize> = new_shape.iter().map(|&dim| dim as isize).collect();
                value = crate::_src::lax::lax::reshape(&value, &sizes)?;
            }
            Transform::Transpose(transpose) => {
                value = crate::_src::lax::lax::transpose(&value, &transpose.permutation)?;
            }
        }
    }
    Ok(value)
}

/// Source `_einshape_lo_abstract_eval`: the output aval of `einshape_lo`.
pub fn einshape_lo_abstract_eval(
    x_aval: &crate::_src::core::AbstractValueRef,
    equation: &str,
    sizes: &BTreeMap<char, usize>,
) -> Result<crate::_src::core::AbstractValueRef, CoreIrError> {
    let comparison = x_aval.comparison().ok_or_else(|| {
        value_error("einshape_lo requires a shaped operand")
    })?;
    let input_shape: Vec<usize> = comparison
        .shape
        .iter()
        .map(|dim| {
            dim.to_string().parse::<usize>().map_err(|_| {
                value_error(format!(
                    "einshape_lo requires concrete usize dimensions, got {dim}"
                ))
            })
        })
        .collect::<Result<_, _>>()?;
    let transforms = get_einshape_transforms(equation, &input_shape, sizes)?;
    let mut shape = input_shape;
    for transform in &transforms {
        shape = transform.try_transform_shape(&shape)?;
    }
    Ok(crate::_src::core::AbstractValueRef::new(
        crate::_src::core::ShapedArray::new(
            shape
                .iter()
                .map(|&dim| num_bigint::BigInt::from(dim))
                .collect(),
            comparison.dtype,
            comparison.weak_type,
        ),
    ))
}

/// Source `einshape_lo_p`.
pub fn einshape_lo_p() -> &'static crate::_src::core::PrimitiveRef {
    static EINSHAPE_LO_P: std::sync::LazyLock<crate::_src::core::PrimitiveRef> =
        std::sync::LazyLock::new(|| {
            let primitive = crate::_src::core::Primitive::new("einshape_lo");
            crate::_src::lax::lax::register_param_abstract_eval(&primitive, |avals, params| {
                let x_aval = avals.first().ok_or_else(|| {
                    SourceError::new(
                        SourceErrorClass::TypeError,
                        "einshape_lo requires one operand",
                    )
                })?;
                let equation = params
                    .read()
                    .expect("JaxprParams lock poisoned")
                    .get("equation")
                    .and_then(|value| {
                        (&**value as &dyn std::any::Any)
                            .downcast_ref::<String>()
                            .cloned()
                    })
                    .ok_or_else(|| {
                        SourceError::new(
                            SourceErrorClass::TypeError,
                            "einshape_lo requires an equation",
                        )
                    })?;
                let sizes: BTreeMap<char, usize> = params
                    .read()
                    .expect("JaxprParams lock poisoned")
                    .get("sizes")
                    .and_then(|value| {
                        (&**value as &dyn std::any::Any)
                            .downcast_ref::<BTreeMap<char, usize>>()
                            .cloned()
                    })
                    .unwrap_or_default();
                einshape_lo_abstract_eval(x_aval, &equation, &sizes).map_err(|error| match error {
                    CoreIrError::Source(error) => error,
                    other => SourceError::new(SourceErrorClass::TypeError, other.to_string()),
                })
            });
            crate::_src::core::PrimitiveRef::new(primitive)
        });
    &EINSHAPE_LO_P
}
