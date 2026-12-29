//! Port of `jax/_src/numpy/einsum.py` backed by `ndarray-einsum`.

use std::collections::HashMap;

use ndarray::{ArrayD, IxDyn};

use crate::_src::core::{value_error, CoreIrError};
use crate::_src::ndarray_host::row_major_strides;


fn expand_ellipsis_shapes(
    subscripts: &str,
    shapes: &[&[usize]],
) -> Result<(Vec<String>, String), CoreIrError> {
    let cleaned: String = subscripts.chars().filter(|c| !c.is_whitespace()).collect();
    let (lhs, explicit_rhs) = match cleaned.split_once("->") {
        Some((l, r)) => (l, Some(r)),
        None => (cleaned.as_str(), None),
    };
    let in_specs: Vec<&str> = if lhs.is_empty() && shapes.len() == 1 {
        vec![""]
    } else {
        lhs.split(',').collect()
    };
    if in_specs.len() != shapes.len() {
        return Err(value_error(format!(
            "einsum expected {} operands for subscripts {subscripts:?}, got {}",
            in_specs.len(),
            shapes.len()
        )));
    }
    let used: Vec<char> = cleaned.chars().filter(|c| c.is_ascii_alphabetic()).collect();
    let mut avail: Vec<char> = ('a'..='z')
        .chain('A'..='Z')
        .filter(|c| !used.contains(c))
        .collect();
    let mut max_ellipsis = 0usize;
    for (&spec, &shape) in in_specs.iter().zip(shapes.iter()) {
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
        .zip(shapes.iter())
        .map(|(&spec, &shape)| {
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

fn expand_ellipsis(
    subscripts: &str,
    operands: &[(&[usize], &[f64])],
) -> Result<(Vec<String>, String), CoreIrError> {
    let shapes: Vec<&[usize]> = operands.iter().map(|&(s, _)| s).collect();
    expand_ellipsis_shapes(subscripts, &shapes)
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

/// Evaluate an Einstein summation by composing `lax` primitives (no host download).
pub fn einsum_values(
    subscripts: &str,
    operands: &[crate::_src::core::CoreIrValue],
) -> Result<crate::_src::core::CoreIrValue, CoreIrError> {
    use crate::_src::core::{type_error, CoreIrValue};
    use crate::_src::dtypes::{
        canonicalize_dtype, lattice_builtin_result_type, ArrayDType, DType, DTypeInput,
    };
    use crate::_src::lax::{eval::host_shape, lax};
    use crate::_src::numpy::{lax_numpy, ufuncs};

    if operands.is_empty() {
        return Err(value_error("einsum requires at least one operand"));
    }
    let shapes: Vec<Vec<usize>> = operands
        .iter()
        .map(host_shape)
        .collect::<Result<Vec<_>, _>>()?;
    let shape_refs: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    let cleaned: String = subscripts.chars().filter(|c| !c.is_whitespace()).collect();
    if cleaned.is_empty() {
        if operands.len() == 1 && shapes[0].is_empty() {
            return Ok(operands[0].clone());
        }
        return Err(value_error("einsum subscripts must not be empty"));
    }
    let (in_specs, out_spec) = expand_ellipsis_shapes(&cleaned, &shape_refs)?;
    let mut dim_sizes: HashMap<char, usize> = HashMap::new();
    for (spec, shape) in in_specs.iter().zip(shapes.iter()) {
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
    for &c in &out_chars {
        if !dim_sizes.contains_key(&c) {
            return Err(value_error(format!("output label '{c}' not in inputs")));
        }
    }

    let dtypes_in: Vec<DTypeInput> = operands
        .iter()
        .map(|op| Ok(DTypeInput::Array(ArrayDType::strong(lax_numpy::value_dtype(op)?))))
        .collect::<Result<Vec<_>, CoreIrError>>()?;
    let cfg = crate::_src::abstract_arrays::dtype_config();
    let (dt, _) = lattice_builtin_result_type(&cfg, &dtypes_in)
        .map_err(|e| type_error(e.to_string()))?;
    let out_dtype = canonicalize_dtype(&cfg, dt);
    let cast_ops: Vec<CoreIrValue> = operands
        .iter()
        .map(|op| {
            if lax_numpy::value_dtype(op)? == out_dtype {
                Ok(op.clone())
            } else {
                lax::convert_element_type(op, out_dtype)
            }
        })
        .collect::<Result<Vec<_>, CoreIrError>>()?;

    let has_unique_labels = |spec: &str| {
        let mut chars: Vec<char> = spec.chars().collect();
        chars.sort_unstable();
        chars.windows(2).all(|w| w[0] != w[1])
    };
    let same_non_broadcast = |spec: &str, shape: &[usize]| {
        spec.chars().zip(shape.iter()).all(|(c, &s)| dim_sizes[&c] == s)
    };

    // Fast path: 2-operand contraction with unique labels lowers directly to `dot_general`.
    if cast_ops.len() == 2
        && has_unique_labels(&in_specs[0])
        && has_unique_labels(&in_specs[1])
        && has_unique_labels(&out_spec)
        && same_non_broadcast(&in_specs[0], &shapes[0])
        && same_non_broadcast(&in_specs[1], &shapes[1])
    {
        // Match `jax/_src/numpy/einsum.py:541-600`: sum_uniques before dot_general,
        // order batch_names by result_names, compute remaining names via remove_chars,
        // and try (rhs, lhs) first to avoid an explicit transpose.
        let remove_chars = |names: &[char], del: &[char]| -> Vec<char> {
            names.iter().copied().filter(|c| !del.contains(c)).collect()
        };
        let sum_uniques = |mut arr: CoreIrValue,
                           names: Vec<char>,
                           other: &[char]|
         -> Result<(CoreIrValue, Vec<char>), CoreIrError> {
            let uniques: Vec<usize> = names
                .iter()
                .enumerate()
                .filter_map(|(i, c)| (!other.contains(c) && !out_chars.contains(c)).then_some(i))
                .collect();
            if uniques.is_empty() {
                return Ok((arr, names));
            }
            arr = lax::reduce_sum(&arr, &uniques)?;
            let kept = names
                .into_iter()
                .enumerate()
                .filter_map(|(i, c)| (!uniques.contains(&i)).then_some(c))
                .collect();
            Ok((arr, kept))
        };
        let (lhs, lhs_names) = sum_uniques(cast_ops[0].clone(), in_specs[0].chars().collect(), &in_specs[1].chars().collect::<Vec<_>>())?;
        let (rhs, rhs_names) = sum_uniques(cast_ops[1].clone(), in_specs[1].chars().collect(), &lhs_names)?;
        let batch_names: Vec<char> = out_chars
            .iter()
            .copied()
            .filter(|c| lhs_names.contains(c) && rhs_names.contains(c))
            .collect();
        let contracted_names: Vec<char> = lhs_names
            .iter()
            .copied()
            .filter(|c| rhs_names.contains(c) && !batch_names.contains(c))
            .collect();
        let lhs_batch: Vec<usize> = batch_names
            .iter()
            .map(|c| lhs_names.iter().position(|n| n == c).expect("batch label"))
            .collect();
        let rhs_batch: Vec<usize> = batch_names
            .iter()
            .map(|c| rhs_names.iter().position(|n| n == c).expect("batch label"))
            .collect();
        let lhs_cont: Vec<usize> = contracted_names
            .iter()
            .map(|c| lhs_names.iter().position(|n| n == c).expect("contracted label"))
            .collect();
        let rhs_cont: Vec<usize> = contracted_names
            .iter()
            .map(|c| rhs_names.iter().position(|n| n == c).expect("contracted label"))
            .collect();
        let mut deleted_names = batch_names.clone();
        deleted_names.extend_from_slice(&contracted_names);
        let remaining_lhs_names = remove_chars(&lhs_names, &deleted_names);
        let remaining_rhs_names = remove_chars(&rhs_names, &deleted_names);
        let swapped_names: Vec<char> = batch_names
            .iter()
            .chain(remaining_rhs_names.iter())
            .chain(remaining_lhs_names.iter())
            .copied()
            .collect();
        let (mut out, cur_labels) = if swapped_names == out_chars {
            let o = lax::dot_general(&rhs, &lhs, &((rhs_cont, lhs_cont), (rhs_batch, lhs_batch)))?;
            (o, swapped_names)
        } else {
            let names: Vec<char> = batch_names
                .iter()
                .chain(remaining_lhs_names.iter())
                .chain(remaining_rhs_names.iter())
                .copied()
                .collect();
            let o = lax::dot_general(&lhs, &rhs, &((lhs_cont, rhs_cont), (lhs_batch, rhs_batch)))?;
            (o, names)
        };
        if cur_labels != out_chars {
            let perm: Vec<usize> = out_chars
                .iter()
                .map(|c| cur_labels.iter().position(|lc| lc == c).expect("label present"))
                .collect();
            out = lax::transpose(&out, &perm)?;
        }
        return Ok(out);
    }

    // General path: collapse repeated labels via diagonal mask + reduce_sum, broadcast to unified
    // label space, multiply, and reduce non-output axes.
    let mut all_labels: Vec<char> = out_chars.clone();
    for spec in &in_specs {
        for ch in spec.chars() {
            if !all_labels.contains(&ch) {
                all_labels.push(ch);
            }
        }
    }
    let full_shape: Vec<usize> = all_labels.iter().map(|c| dim_sizes[c]).collect();
    let mut acc: Option<CoreIrValue> = None;
    for (op, (spec, shape)) in cast_ops.into_iter().zip(in_specs.iter().zip(shapes.iter())) {
        let mut cur = op;
        let mut cur_labels: Vec<char> = spec.chars().collect();
        let mut cur_shape = shape.clone();
        // Collapse duplicate labels on this operand (e.g. "ii->i" or "ii->").
        let mut i = 0;
        while i < cur_labels.len() {
            let c = cur_labels[i];
            if let Some(j) = cur_labels[i + 1..].iter().position(|&x| x == c).map(|off| off + i + 1) {
                let ia = lax::iota(DType::Int32, &cur_shape, i)?;
                let ib = lax::iota(DType::Int32, &cur_shape, j)?;
                let mask = ufuncs::equal(&ia, &ib)?;
                let zero = crate::_src::numpy::array_creation::zeros(&[], out_dtype)?;
                let zero_b = lax::broadcast_in_dim(&zero, &cur_shape, &[])?;
                cur = lax_numpy::where_(&mask, &cur, &zero_b)?;
                cur = lax::reduce_sum(&cur, &[j])?;
                cur_labels.remove(j);
                cur_shape.remove(j);
                continue;
            }
            i += 1;
        }
        let bcast_dims: Vec<usize> = cur_labels
            .iter()
            .map(|c| all_labels.iter().position(|x| x == c).expect("label present"))
            .collect();
        let expanded = lax::broadcast_in_dim(&cur, &full_shape, &bcast_dims)?;
        acc = Some(match acc {
            None => expanded,
            Some(prev) => ufuncs::multiply(&prev, &expanded)?,
        });
    }
    let product = acc.expect("operands is non-empty");
    let reduce_axes: Vec<usize> = (out_chars.len()..all_labels.len()).collect();
    if reduce_axes.is_empty() {
        Ok(product)
    } else {
        lax::reduce_sum(&product, &reduce_axes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn einsum_values_covers_contraction_diagonal_and_free_drop() {
        let a = crate::numpy::array([[1.0_f32, 2.0], [3.0, 4.0]]);
        let b = crate::numpy::array([[5.0_f32, 6.0], [7.0, 8.0]]);
        let ac = a.to_core().unwrap();
        let bc = b.to_core().unwrap();

        let mat = crate::Array::from_core(einsum_values("ij,jk->ik", &[ac.clone(), bc.clone()]).unwrap()).unwrap();
        assert_eq!(mat.shape(), &[2, 2]);
        assert_eq!(mat.as_f32_vec().unwrap(), vec![19.0, 22.0, 43.0, 50.0]);

        let dropped = crate::Array::from_core(einsum_values("ij,jk->k", &[ac.clone(), bc]).unwrap()).unwrap();
        assert_eq!(dropped.shape(), &[2]);
        assert_eq!(dropped.as_f32_vec().unwrap(), vec![62.0, 72.0]);

        let tr = crate::Array::from_core(einsum_values("ii->", std::slice::from_ref(&ac)).unwrap()).unwrap();
        assert_eq!(tr.as_f32_vec().unwrap(), vec![5.0]);

        let diag = crate::Array::from_core(einsum_values("ii->i", std::slice::from_ref(&ac)).unwrap()).unwrap();
        assert_eq!(diag.shape(), &[2]);
        assert_eq!(diag.as_f32_vec().unwrap(), vec![1.0, 4.0]);

        let t = crate::Array::from_core(einsum_values("ij->ji", std::slice::from_ref(&ac)).unwrap()).unwrap();
        assert_eq!(t.as_f32_vec().unwrap(), vec![1.0, 3.0, 2.0, 4.0]);
    }
}
