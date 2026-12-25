//! Port of `jax/_src/numpy/einsum.py` backed by `ndarray-einsum`.

use std::collections::HashMap;

use ndarray::{ArrayD, IxDyn};

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::host_array::row_major_strides;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn expand_ellipsis(
    subscripts: &str,
    operands: &[(&[usize], &[f64])],
) -> Result<(Vec<String>, String), CoreIrError> {
    let cleaned: String = subscripts.chars().filter(|c| !c.is_whitespace()).collect();
    let (lhs, explicit_rhs) = match cleaned.split_once("->") {
        Some((l, r)) => (l, Some(r)),
        None => (cleaned.as_str(), None),
    };
    let in_specs: Vec<&str> = if lhs.is_empty() && operands.len() == 1 {
        vec![""]
    } else {
        lhs.split(',').collect()
    };
    if in_specs.len() != operands.len() {
        return Err(value_error(format!(
            "einsum expected {} operands for subscripts {subscripts:?}, got {}",
            in_specs.len(),
            operands.len()
        )));
    }
    let used: Vec<char> = cleaned.chars().filter(|c| c.is_ascii_alphabetic()).collect();
    let mut avail: Vec<char> = ('a'..='z')
        .chain('A'..='Z')
        .filter(|c| !used.contains(c))
        .collect();
    let mut max_ellipsis = 0usize;
    for (&spec, &(shape, _)) in in_specs.iter().zip(operands.iter()) {
        if let Some(rest) = spec.split_once("...") {
            let named = rest.0.len() + rest.1.len();
            if shape.len() < named {
                return Err(value_error(format!(
                    "einsum operand shape {shape:?} has too few dims for {spec:?}"
                )));
            }
            max_ellipsis = max_ellipsis.max(shape.len() - named);
        }
    }
    if avail.len() < max_ellipsis {
        return Err(value_error("einsum ran out of label characters for ellipsis"));
    }
    let ell_chars: Vec<char> = avail.drain(..max_ellipsis).collect();
    let expanded_inputs: Vec<String> = in_specs
        .iter()
        .zip(operands.iter())
        .map(|(&spec, &(shape, _))| {
            if let Some((pre, post)) = spec.split_once("...") {
                let n = shape.len() - pre.len() - post.len();
                let mid: String = ell_chars[max_ellipsis - n..].iter().collect();
                format!("{pre}{mid}{post}")
            } else {
                spec.to_owned()
            }
        })
        .collect();
    let output_spec = match explicit_rhs {
        Some(rhs) => {
            if let Some((pre, post)) = rhs.split_once("...") {
                let mid: String = ell_chars.iter().collect();
                format!("{pre}{mid}{post}")
            } else {
                rhs.to_owned()
            }
        }
        None => {
            let mut counts: HashMap<char, usize> = HashMap::new();
            for spec in &expanded_inputs {
                for ch in spec.chars() {
                    *counts.entry(ch).or_insert(0) += 1;
                }
            }
            let mut out: Vec<char> = counts
                .into_iter()
                .filter_map(|(ch, cnt)| (cnt == 1).then_some(ch))
                .collect();
            out.sort();
            let ell_prefix: String = ell_chars
                .iter()
                .filter(|c| out.contains(c))
                .copied()
                .collect();
            let rest: String = out
                .into_iter()
                .filter(|c| !ell_chars.contains(c))
                .collect();
            format!("{ell_prefix}{rest}")
        }
    };
    Ok((expanded_inputs, output_spec))
}

fn eval_general_einsum(
    in_specs: &[String],
    out_spec: &str,
    operands: &[(&[usize], &[f64])],
) -> Result<(Vec<usize>, Vec<f64>), CoreIrError> {
    let mut dim_sizes: HashMap<char, usize> = HashMap::new();
    for (spec, &(shape, _)) in in_specs.iter().zip(operands.iter()) {
        if spec.len() != shape.len() {
            return Err(value_error(format!(
                "einsum operand shape {shape:?} does not match subscripts {spec:?}"
            )));
        }
        for (ch, &size) in spec.chars().zip(shape.iter()) {
            let entry = dim_sizes.entry(ch).or_insert(size);
            if *entry == 1 {
                *entry = size;
            } else if size != 1 && size != *entry {
                return Err(value_error(format!(
                    "einsum dimension mismatch for '{ch}': {} vs {}",
                    *entry, size
                )));
            }
        }
    }
    let out_chars: Vec<char> = out_spec.chars().collect();
    let out_shape: Vec<usize> = out_chars
        .iter()
        .map(|c| {
            dim_sizes
                .get(c)
                .copied()
                .ok_or_else(|| value_error(format!("output label '{c}' not in inputs")))
        })
        .collect::<Result<_, _>>()?;
    let mut all_labels: Vec<char> = out_chars.clone();
    for spec in in_specs {
        for ch in spec.chars() {
            if !all_labels.contains(&ch) {
                all_labels.push(ch);
            }
        }
    }
    let label_idx: HashMap<char, usize> = all_labels
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, i))
        .collect();
    let label_extents: Vec<usize> = all_labels.iter().map(|c| dim_sizes[c]).collect();
    let strides: Vec<Vec<usize>> = operands.iter().map(|&(s, _)| row_major_strides(s)).collect();
    let spec_indices: Vec<Vec<usize>> = in_specs
        .iter()
        .map(|s| s.chars().map(|c| label_idx[&c]).collect())
        .collect();
    let out_strides = row_major_strides(&out_shape);
    let out_size: usize = out_shape.iter().product();
    let mut out = vec![0.0_f64; out_size];
    let total_iters: usize = label_extents.iter().product();
    let mut coords = vec![0usize; all_labels.len()];
    for _ in 0..total_iters {
        let mut prod = 1.0_f64;
        for (op_i, &(_, data)) in operands.iter().enumerate() {
            let shape = operands[op_i].0;
            let mut offset = 0usize;
            for (axis, &li) in spec_indices[op_i].iter().enumerate() {
                let c = if shape[axis] == 1 { 0 } else { coords[li] };
                offset += c * strides[op_i][axis];
            }
            prod *= data[offset];
        }
        let mut out_off = 0usize;
        for (axis, _) in out_chars.iter().enumerate() {
            out_off += coords[axis] * out_strides[axis];
        }
        out[out_off] += prod;
        for d in (0..coords.len()).rev() {
            coords[d] += 1;
            if coords[d] < label_extents[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    Ok((out_shape, out))
}

/// Evaluate an Einstein summation over `f64` arrays.
pub fn einsum(
    subscripts: &str,
    operands: &[(&[usize], &[f64])],
) -> Result<(Vec<usize>, Vec<f64>), CoreIrError> {
    if operands.is_empty() {
        return Err(value_error("einsum requires at least one operand"));
    }
    let cleaned: String = subscripts.chars().filter(|c| !c.is_whitespace()).collect();
    if cleaned.is_empty() {
        if operands.len() == 1 && operands[0].0.is_empty() {
            return Ok((vec![], operands[0].1.to_vec()));
        }
        return Err(value_error("einsum subscripts must not be empty"));
    }
    let (in_specs, out_spec) = expand_ellipsis(&cleaned, operands)?;
    let needs_general = cleaned.contains("...")
        || !cleaned.contains("->")
        || in_specs.iter().any(|s| {
            let mut chars: Vec<char> = s.chars().collect();
            chars.sort();
            chars.windows(2).any(|w| w[0] == w[1])
        })
        || {
            let mut dims: HashMap<char, usize> = HashMap::new();
            in_specs.iter().zip(operands.iter()).any(|(s, &(sh, _))| {
                s.chars().zip(sh.iter()).any(|(c, &sz)| {
                    if let Some(&prev) = dims.get(&c) {
                        prev != sz
                    } else {
                        dims.insert(c, sz);
                        false
                    }
                })
            })
        };
    if needs_general {
        return eval_general_einsum(&in_specs, &out_spec, operands);
    }
    let mut arrays: Vec<ArrayD<f64>> = Vec::with_capacity(operands.len());
    for &(shape, data) in operands {
        let arr = ArrayD::from_shape_vec(IxDyn(shape), data.to_vec())
            .map_err(|e| value_error(format!("invalid operand shape {shape:?}: {e}")))?;
        arrays.push(arr);
    }
    let refs: Vec<&dyn ndarray_einsum::ArrayLike<f64>> = arrays
        .iter()
        .map(|a| a as &dyn ndarray_einsum::ArrayLike<f64>)
        .collect();
    let result = ndarray_einsum::einsum(&cleaned, &refs)
        .map_err(|e| value_error(format!("einsum failed for {subscripts:?}: {e}")))?;
    let out_shape = result.shape().to_vec();
    let out_data: Vec<f64> = result.iter().copied().collect();
    Ok((out_shape, out_data))
}
