//! Port of `jax/_src/numpy/einsum.py` over `lax` primitives.

use std::collections::HashMap;

use crate::_src::core::{value_error, CoreIrError};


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

/// Evaluate an Einstein summation over `f64` arrays by delegating to `einsum_values`.
pub fn einsum(
    subscripts: &str,
    operands: &[(&[usize], &[f64])],
) -> Result<(Vec<usize>, Vec<f64>), CoreIrError> {
    use crate::_src::core::CoreIrValue;
    use crate::_src::dtypes::DType;

    if operands.is_empty() {
        return Err(value_error("einsum requires at least one operand"));
    }
    let mut core_ops: Vec<CoreIrValue> = Vec::with_capacity(operands.len());
    for &(shape, data) in operands {
        let view = ndarray::ArrayView1::from(data).into_dyn();
        core_ops.push(crate::_src::numpy::lax_numpy::array_from_f64(view, shape)?);
    }
    let out = einsum_values(subscripts, &core_ops)?;
    let arr = crate::Array::from_core(out)?;
    let out_shape = arr.shape().to_vec();
    let out_data = match arr.dtype() {
        DType::Float64 => arr.as_f64_vec()?,
        DType::Float32 => arr.as_f32_vec()?.into_iter().map(f64::from).collect(),
        other => {
            return Err(value_error(format!(
                "einsum expected floating-point output, got {other}"
            )));
        }
    };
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
    use crate::_src::lax::lax;
    use crate::_src::numpy::lax_numpy::host_shape;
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
    // label space (surviving labels only, so dropped repeated labels aren't summed twice),
    // multiply, and reduce non-output axes.
    let mut reduced_ops: Vec<(CoreIrValue, Vec<char>)> = Vec::with_capacity(cast_ops.len());
    let mut all_labels: Vec<char> = out_chars.clone();
    for (op, (spec, shape)) in cast_ops.into_iter().zip(in_specs.iter().zip(shapes.iter())) {
        let mut cur = op;
        let mut cur_labels: Vec<char> = spec.chars().collect();
        let mut cur_shape = shape.clone();
        // Collapse duplicate labels on this operand matching `jax/_src/numpy/einsum.py:475-486`
        // (`sum_repeats`: mask full diagonal, reduce `axes[:-1]` if kept or all `axes` if dropped).
        let mut i = 0;
        while i < cur_labels.len() {
            let c = cur_labels[i];
            let axes: Vec<usize> = cur_labels
                .iter()
                .enumerate()
                .filter_map(|(k, &x)| (x == c).then_some(k))
                .collect();
            if axes.len() > 1 {
                let base = lax::iota(DType::Int32, &cur_shape, axes[0])?;
                let mut mask = ufuncs::equal(&base, &lax::iota(DType::Int32, &cur_shape, axes[1])?)?;
                for &ax in &axes[2..] {
                    let eq_ax = ufuncs::equal(&base, &lax::iota(DType::Int32, &cur_shape, ax)?)?;
                    mask = lax::bitwise_and(&mask, &eq_ax)?;
                }
                let zero = crate::_src::numpy::array_creation::zeros(&[], out_dtype)?;
                let zero_b = lax::broadcast_in_dim(&zero, &cur_shape, &[])?;
                cur = lax_numpy::where_(&mask, &cur, &zero_b)?;
                let kept = out_chars.contains(&c);
                let reduce_axes: Vec<usize> = if kept {
                    axes[..axes.len() - 1].to_vec()
                } else {
                    axes.clone()
                };
                cur = lax::reduce_sum(&cur, &reduce_axes)?;
                for &ax in reduce_axes.iter().rev() {
                    cur_labels.remove(ax);
                    cur_shape.remove(ax);
                }
                if !kept {
                    continue;
                }
            }
            i += 1;
        }
        for &c in &cur_labels {
            if !all_labels.contains(&c) {
                all_labels.push(c);
            }
        }
        reduced_ops.push((cur, cur_labels));
    }
    let full_shape: Vec<usize> = all_labels.iter().map(|c| dim_sizes[c]).collect();
    let mut acc: Option<CoreIrValue> = None;
    for (cur, cur_labels) in reduced_ops {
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
