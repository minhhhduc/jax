//! Slicing, dynamic indexing, gather, and scatter operations from `jax._src.lax.slicing`.

use std::sync::{Arc, LazyLock};

use super::super::ad_util;
use super::super::array::{Array, ArrayData, array_val, flat_to_coords, row_major_strides};
use super::super::core::{
    CoreIrError, CoreIrValue, Primitive, PrimitiveRef, ShapedArray, SourceError, SourceErrorClass,
};
use super::super::interpreters::ad::{
    self, deflinear2, is_undefined_primal, register_jvp, register_transpose,
};
use super::super::interpreters::batching::{
    BatchDim, bdim_at_front, bind_batch_primitive_with_parent, register_fancy_batcher,
};
use super::lax::{ad_aval_shaped, pad_p, slice_p};
use super::utils::{
    canonicalize_axis, check_same_dtypes, core_to_array, empty_params, extract_avals, lax_bind,
    lax_bind_with_parent, make_params, shaped_out, unbox_usize_param, unbox_usize_vec_param,
};

fn read_start_indices(args: &[CoreIrValue], offset: usize) -> Result<Vec<isize>, CoreIrError> {
    let mut out = Vec::with_capacity(args.len().saturating_sub(offset));
    for a in &args[offset..] {
        let arr = core_to_array(a)?;
        let val = arr.item_i64().map_err(CoreIrError::Source)?;
        out.push(val as isize);
    }
    Ok(out)
}

fn clamp_starts(starts: &[isize], op_shape: &[usize], slice_shape: &[usize]) -> Vec<usize> {
    starts
        .iter()
        .zip(op_shape.iter().zip(slice_shape.iter()))
        .map(|(&s, (&d, &sz))| {
            let max_start = d.saturating_sub(sz) as isize;
            s.clamp(0, max_start) as usize
        })
        .collect()
}

struct SlicingPrims {
    dynamic_slice: Primitive,
    dynamic_update_slice: Primitive,
    gather: Primitive,
    scatter_add: Primitive,
}

static SLICING_PRIMS: LazyLock<SlicingPrims> = LazyLock::new(|| {
    // Install AD rules onto slice_p (batcher already registered in lax.rs)
    {
        let pad_tr = pad_p().clone();
        deflinear2(
            slice_p(),
            Arc::new(move |ct, args, params, prov| {
                let p = ad::detect_innermost_trace(std::slice::from_ref(&ct));
                let in_av = ad_aval_shaped(&args[0], prov)?;
                let starts = unbox_usize_vec_param(params, "start_indices")?;
                let limits = unbox_usize_vec_param(params, "limit_indices")?;
                let strides = unbox_usize_vec_param(params, "strides")?;
                let ct_av = ad_aval_shaped(&ct, prov)?;
                let mut cfg = Vec::with_capacity(in_av.ndim());
                for ax in 0..in_av.ndim() {
                    let low = starts[ax] as isize;
                    let interior = (strides[ax] as isize) - 1;
                    let c_dim = ct_av.shape()[ax] as isize;
                    let span = if c_dim == 0 {
                        0
                    } else {
                        c_dim + (c_dim - 1) * interior
                    };
                    let high = (in_av.shape()[ax] as isize) - low - span;
                    let _ = limits[ax];
                    cfg.push((low, high, interior));
                }
                let zero_scalar = array_val(
                    Array::zeros(&[], in_av.dtype())
                        .map_err(CoreIrError::Source)?
                        .with_weak_type(in_av.weak_type()),
                );
                let pp = make_params(vec![("padding_config", Arc::new(cfg))]);
                Ok(vec![Some(lax_bind_with_parent(
                    p.as_ref(),
                    &pad_tr,
                    &[ct, zero_scalar],
                    &pp,
                    prov,
                )?)])
            }),
        );
    }

    // dynamic_slice
    let dynamic_slice = Primitive::new("dynamic_slice");
    dynamic_slice.def_impl(Arc::new(|args, params| {
        let operand = core_to_array(&args[0])?;
        let slice_sizes = unbox_usize_vec_param(params, "slice_sizes")?;
        if args.len() != 1 + operand.ndim() || slice_sizes.len() != operand.ndim() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "dynamic_slice start_indices and slice_sizes must match operand rank",
            )));
        }
        let raw_starts = read_start_indices(args, 1)?;
        let starts = clamp_starts(&raw_starts, operand.shape(), &slice_sizes);
        let limits: Vec<usize> = starts
            .iter()
            .zip(slice_sizes.iter())
            .map(|(a, b)| a + b)
            .collect();
        let strides = vec![1usize; operand.ndim()];
        operand
            .slice_host(&starts, &limits, &strides)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    dynamic_slice.def_abstract_eval(Arc::new(|args, params| {
        let avals = extract_avals(args)?;
        let slice_sizes = unbox_usize_vec_param(params, "slice_sizes")?;
        if slice_sizes.len() != avals[0].ndim() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "dynamic_slice slice_sizes length mismatch",
            )));
        }
        Ok(shaped_out(ShapedArray::new(
            slice_sizes,
            avals[0].dtype(),
            avals[0].weak_type(),
        )))
    }));

    // dynamic_update_slice
    let dynamic_update_slice = Primitive::new("dynamic_update_slice");
    dynamic_update_slice.def_impl(Arc::new(|args, _params| {
        if args.len() < 2 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "dynamic_update_slice requires operand and update",
            )));
        }
        let operand = core_to_array(&args[0])?;
        let update = core_to_array(&args[1])?;
        if operand.dtype() != update.dtype() || operand.ndim() != update.ndim() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "dynamic_update_slice operand and update must match dtype and rank",
            )));
        }
        let raw_starts = read_start_indices(args, 2)?;
        let starts = clamp_starts(&raw_starts, operand.shape(), update.shape());
        let op_strides = row_major_strides(operand.shape());
        let up_size = update.size();
        let update_c128 = update.data().to_c128_vec();
        let mut op_c128 = operand.data().to_c128_vec();
        for flat in 0..up_size {
            let ucoords = flat_to_coords(flat, update.shape());
            let mut dst = 0usize;
            for ax in 0..operand.ndim() {
                dst += (starts[ax] + ucoords[ax]) * op_strides[ax];
            }
            op_c128[dst] = update_c128[flat];
        }
        let data =
            ArrayData::from_c128_vec(&op_c128, operand.dtype()).map_err(CoreIrError::Source)?;
        Array::from_data(
            operand.shape().to_vec(),
            operand.dtype(),
            operand.weak_type() && update.weak_type(),
            data,
        )
        .map(array_val)
        .map_err(CoreIrError::Source)
    }));
    dynamic_update_slice.def_abstract_eval(Arc::new(|args, _params| {
        let avals = extract_avals(args)?;
        if avals[0].dtype() != avals[1].dtype() || avals[0].ndim() != avals[1].ndim() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "dynamic_update_slice operand and update must match dtype and rank",
            )));
        }
        Ok(shaped_out(ShapedArray::new(
            avals[0].shape().to_vec(),
            avals[0].dtype(),
            avals[0].weak_type() && avals[1].weak_type(),
        )))
    }));

    // dynamic_slice AD + Batching
    {
        let ds_j = dynamic_slice.clone();
        register_jvp(
            &dynamic_slice,
            Arc::new(move |parent, primals, tangents, params, prov| {
                let val_out = lax_bind_with_parent(parent, &ds_j, primals, params, prov)?;
                if ad::is_zero(&tangents[0]) {
                    let z = ad::p2tz_core(&val_out, prov)?;
                    return Ok((val_out, z));
                }
                let mut t_args = Vec::with_capacity(primals.len());
                t_args.push(Arc::clone(&tangents[0]));
                t_args.extend(primals[1..].iter().cloned());
                let t_out = lax_bind_with_parent(parent, &ds_j, &t_args, params, prov)?;
                Ok((val_out, t_out))
            }),
        );
        let dus_tr = dynamic_update_slice.clone();
        register_transpose(
            &dynamic_slice,
            Arc::new(move |ct, args, _params, prov| {
                let mut out_cts = vec![None; args.len()];
                if !is_undefined_primal(&args[0]) {
                    return Ok(out_cts);
                }
                let op_shape = ad_aval_shaped(&args[0], prov)?;
                let op_ref = super::super::core::AbstractValueRef::new(op_shape);
                let zeros_op = ad_util::zeros_like_aval(&op_ref, prov)?;
                let p = ad::detect_innermost_trace(&[Arc::clone(&ct)]);
                let mut dus_args = Vec::with_capacity(1 + args.len());
                dus_args.push(zeros_op);
                dus_args.push(ct);
                dus_args.extend(args[1..].iter().cloned());
                out_cts[0] = Some(lax_bind_with_parent(
                    p.as_ref(),
                    &dus_tr,
                    &dus_args,
                    &empty_params(),
                    prov,
                )?);
                Ok(out_cts)
            }),
        );
        let ds_b = dynamic_slice.clone();
        register_fancy_batcher(
            &dynamic_slice,
            Arc::new(move |parent, axis_data, args, dims, params, prov| {
                let d0 = &dims[0];
                let pref = PrimitiveRef::from(&ds_b);
                if d0.is_not_mapped() {
                    let o = bind_batch_primitive_with_parent(parent, &pref, args, params, prov)?;
                    return Ok((o, vec![BatchDim::NotMapped]));
                }
                let slice_sizes = unbox_usize_vec_param(params, "slice_sizes")?;
                let op =
                    bdim_at_front(parent, Arc::clone(&args[0]), d0, axis_data.size, None, prov)?;
                let mut new_args = Vec::with_capacity(args.len() + 1);
                new_args.push(op);
                new_args.push(array_val(Array::from_scalar_i32(0)));
                new_args.extend(args[1..].iter().cloned());
                let mut new_sizes = vec![axis_data.size];
                new_sizes.extend(slice_sizes);
                let bp = make_params(vec![("slice_sizes", Arc::new(new_sizes))]);
                let o = bind_batch_primitive_with_parent(parent, &pref, &new_args, &bp, prov)?;
                Ok((o, vec![BatchDim::Axis(0)]))
            }),
        );
    }

    // dynamic_update_slice AD + Batching
    {
        let dus_j = dynamic_update_slice.clone();
        register_jvp(
            &dynamic_update_slice,
            Arc::new(move |parent, primals, tangents, params, prov| {
                let val_out = lax_bind_with_parent(parent, &dus_j, primals, params, prov)?;
                if ad::is_zero(&tangents[0]) && ad::is_zero(&tangents[1]) {
                    let z = ad::p2tz_core(&val_out, prov)?;
                    return Ok((val_out, z));
                }
                let p0 = if ad::is_zero(&tangents[0]) {
                    ad_util::zeros_like_aval(&ad::typeof_core(prov, &primals[0])?, prov)?
                } else {
                    Arc::clone(&tangents[0])
                };
                let p1 = if ad::is_zero(&tangents[1]) {
                    ad_util::zeros_like_aval(&ad::typeof_core(prov, &primals[1])?, prov)?
                } else {
                    Arc::clone(&tangents[1])
                };
                let mut t_args = Vec::with_capacity(primals.len());
                t_args.push(p0);
                t_args.push(p1);
                t_args.extend(primals[2..].iter().cloned());
                let t_out = lax_bind_with_parent(parent, &dus_j, &t_args, params, prov)?;
                Ok((val_out, t_out))
            }),
        );
        let dus_t = dynamic_update_slice.clone();
        let ds_t = dynamic_slice.clone();
        register_transpose(
            &dynamic_update_slice,
            Arc::new(move |ct, args, _params, prov| {
                let p = ad::detect_innermost_trace(std::slice::from_ref(&ct));
                let up_sh = ad_aval_shaped(&args[1], prov)?;
                let mut out_cts = vec![None; args.len()];
                if is_undefined_primal(&args[0]) {
                    let zeros_up = ad_util::zeros_like_aval(
                        &super::super::core::AbstractValueRef::new(up_sh.clone()),
                        prov,
                    )?;
                    let mut dus_args = vec![Arc::clone(&ct), zeros_up];
                    dus_args.extend(args[2..].iter().cloned());
                    out_cts[0] = Some(lax_bind_with_parent(
                        p.as_ref(),
                        &dus_t,
                        &dus_args,
                        &empty_params(),
                        prov,
                    )?);
                }
                if is_undefined_primal(&args[1]) {
                    let mut ds_args = vec![ct];
                    ds_args.extend(args[2..].iter().cloned());
                    let dsp = make_params(vec![("slice_sizes", Arc::new(up_sh.shape().to_vec()))]);
                    out_cts[1] = Some(lax_bind_with_parent(
                        p.as_ref(),
                        &ds_t,
                        &ds_args,
                        &dsp,
                        prov,
                    )?);
                }
                Ok(out_cts)
            }),
        );
        let dus_b = dynamic_update_slice.clone();
        register_fancy_batcher(
            &dynamic_update_slice,
            Arc::new(move |parent, axis_data, args, dims, params, prov| {
                let pref = PrimitiveRef::from(&dus_b);
                if dims.iter().all(BatchDim::is_not_mapped) {
                    let o = bind_batch_primitive_with_parent(parent, &pref, args, params, prov)?;
                    return Ok((o, vec![BatchDim::NotMapped]));
                }
                let op = bdim_at_front(
                    parent,
                    Arc::clone(&args[0]),
                    &dims[0],
                    axis_data.size,
                    None,
                    prov,
                )?;
                let up = bdim_at_front(
                    parent,
                    Arc::clone(&args[1]),
                    &dims[1],
                    axis_data.size,
                    None,
                    prov,
                )?;
                let mut new_args = vec![op, up, array_val(Array::from_scalar_i32(0))];
                new_args.extend(args[2..].iter().cloned());
                let o = bind_batch_primitive_with_parent(parent, &pref, &new_args, params, prov)?;
                Ok((o, vec![BatchDim::Axis(0)]))
            }),
        );
    }

    // gather(operand, indices) with axis & batch_dims
    let gather = Primitive::new("gather");
    gather.def_impl(Arc::new(|args, params| {
        let operand = core_to_array(&args[0])?;
        let indices = core_to_array(&args[1])?;
        let axis = unbox_usize_param(params, "axis")?;
        let batch_dims = unbox_usize_param(params, "batch_dims").unwrap_or(0);
        if axis < batch_dims || axis >= operand.ndim() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "gather axis {axis} invalid for batch_dims {batch_dims} and shape {:?}",
                    operand.shape()
                ),
            )));
        }
        if indices.ndim() < batch_dims
            || operand.shape()[..batch_dims] != indices.shape()[..batch_dims]
        {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "gather batch_dims prefix mismatch between operand and indices",
            )));
        }
        let mut out_shape = Vec::new();
        out_shape.extend_from_slice(&operand.shape()[..axis]);
        out_shape.extend_from_slice(&indices.shape()[batch_dims..]);
        out_shape.extend_from_slice(&operand.shape()[axis + 1..]);
        let idx_suffix_rank = indices.ndim() - batch_dims;
        let out_size: usize = out_shape.iter().product();
        let op_strides = row_major_strides(operand.shape());
        let idx_strides = row_major_strides(indices.shape());
        let idx_vals = indices.data().to_i64_vec();
        let axis_dim = operand.shape()[axis] as i64;
        let op_data = operand.data().to_c128_vec();
        let mut out_data = Vec::with_capacity(out_size);
        for flat in 0..out_size {
            let oc = flat_to_coords(flat, &out_shape);
            let mut idx_pos = 0usize;
            for b in 0..batch_dims {
                idx_pos += oc[b] * idx_strides[b];
            }
            for k in 0..idx_suffix_rank {
                idx_pos += oc[axis + k] * idx_strides[batch_dims + k];
            }
            let raw_i = idx_vals[idx_pos];
            let norm_i =
                if raw_i < 0 { raw_i + axis_dim } else { raw_i }.clamp(0, axis_dim - 1) as usize;
            let mut src_pos = 0usize;
            for ax in 0..axis {
                src_pos += oc[ax] * op_strides[ax];
            }
            src_pos += norm_i * op_strides[axis];
            for ax in (axis + 1)..operand.ndim() {
                src_pos += oc[ax + idx_suffix_rank] * op_strides[ax];
            }
            out_data.push(op_data[src_pos]);
        }
        let data =
            ArrayData::from_c128_vec(&out_data, operand.dtype()).map_err(CoreIrError::Source)?;
        Array::from_data(out_shape, operand.dtype(), operand.weak_type(), data)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    gather.def_abstract_eval(Arc::new(|args, params| {
        let avals = extract_avals(args)?;
        let axis = unbox_usize_param(params, "axis")?;
        let batch_dims = unbox_usize_param(params, "batch_dims").unwrap_or(0);
        let mut out_shape = Vec::new();
        out_shape.extend_from_slice(&avals[0].shape()[..axis]);
        out_shape.extend_from_slice(&avals[1].shape()[batch_dims..]);
        out_shape.extend_from_slice(&avals[0].shape()[axis + 1..]);
        Ok(shaped_out(ShapedArray::new(
            out_shape,
            avals[0].dtype(),
            avals[0].weak_type(),
        )))
    }));

    // scatter_add(operand, indices, updates) with axis & batch_dims
    let scatter_add = Primitive::new("scatter_add");
    scatter_add.def_impl(Arc::new(|args, params| {
        let operand = core_to_array(&args[0])?;
        let indices = core_to_array(&args[1])?;
        let updates = core_to_array(&args[2])?;
        let axis = unbox_usize_param(params, "axis")?;
        let batch_dims = unbox_usize_param(params, "batch_dims").unwrap_or(0);
        let idx_suffix_rank = indices.ndim() - batch_dims;
        let op_strides = row_major_strides(operand.shape());
        let idx_strides = row_major_strides(indices.shape());
        let idx_vals = indices.data().to_i64_vec();
        let axis_dim = operand.shape()[axis] as i64;
        let mut out_data = operand.data().to_c128_vec();
        let up_data = updates.data().to_c128_vec();
        for (flat, u_val) in up_data.into_iter().enumerate() {
            let uc = flat_to_coords(flat, updates.shape());
            let mut idx_pos = 0usize;
            for b in 0..batch_dims {
                idx_pos += uc[b] * idx_strides[b];
            }
            for k in 0..idx_suffix_rank {
                idx_pos += uc[axis + k] * idx_strides[batch_dims + k];
            }
            let raw_i = idx_vals[idx_pos];
            let norm_i =
                if raw_i < 0 { raw_i + axis_dim } else { raw_i }.clamp(0, axis_dim - 1) as usize;
            let mut dst_pos = 0usize;
            for ax in 0..axis {
                dst_pos += uc[ax] * op_strides[ax];
            }
            dst_pos += norm_i * op_strides[axis];
            for ax in (axis + 1)..operand.ndim() {
                dst_pos += uc[ax + idx_suffix_rank] * op_strides[ax];
            }
            out_data[dst_pos][0] += u_val[0];
            out_data[dst_pos][1] += u_val[1];
        }
        let data =
            ArrayData::from_c128_vec(&out_data, operand.dtype()).map_err(CoreIrError::Source)?;
        Array::from_data(
            operand.shape().to_vec(),
            operand.dtype(),
            operand.weak_type() && updates.weak_type(),
            data,
        )
        .map(array_val)
        .map_err(CoreIrError::Source)
    }));
    scatter_add.def_abstract_eval(Arc::new(|args, _params| {
        let avals = extract_avals(args)?;
        check_same_dtypes("scatter_add", &[&avals[0], &avals[2]]).map_err(CoreIrError::Source)?;
        Ok(shaped_out(avals[0].clone()))
    }));

    // gather AD + Batching
    {
        let g_j = gather.clone();
        register_jvp(
            &gather,
            Arc::new(move |parent, primals, tangents, params, prov| {
                let val_out = lax_bind_with_parent(parent, &g_j, primals, params, prov)?;
                if ad::is_zero(&tangents[0]) {
                    let z = ad::p2tz_core(&val_out, prov)?;
                    return Ok((val_out, z));
                }
                let t_out = lax_bind_with_parent(
                    parent,
                    &g_j,
                    &[Arc::clone(&tangents[0]), Arc::clone(&primals[1])],
                    params,
                    prov,
                )?;
                Ok((val_out, t_out))
            }),
        );
        let sa_tr = scatter_add.clone();
        register_transpose(
            &gather,
            Arc::new(move |ct, args, params, prov| {
                if !is_undefined_primal(&args[0]) {
                    return Ok(vec![None, None]);
                }
                let p = ad::detect_innermost_trace(&[Arc::clone(&ct), Arc::clone(&args[1])]);
                let op_av =
                    super::super::core::AbstractValueRef::new(ad_aval_shaped(&args[0], prov)?);
                let zeros = ad_util::zeros_like_aval(&op_av, prov)?;
                let scattered = lax_bind_with_parent(
                    p.as_ref(),
                    &sa_tr,
                    &[zeros, Arc::clone(&args[1]), ct],
                    params,
                    prov,
                )?;
                Ok(vec![Some(scattered), None])
            }),
        );
        let g_b = gather.clone();
        register_fancy_batcher(
            &gather,
            Arc::new(move |parent, axis_data, args, dims, params, prov| {
                let pref = PrimitiveRef::from(&g_b);
                let axis = unbox_usize_param(params, "axis")?;
                let bdims = unbox_usize_param(params, "batch_dims").unwrap_or(0);
                match (dims[0].as_axis(), dims[1].as_axis()) {
                    (None, None) => {
                        let o =
                            bind_batch_primitive_with_parent(parent, &pref, args, params, prov)?;
                        Ok((o, vec![BatchDim::NotMapped]))
                    }
                    (Some(_), None) => {
                        let op = bdim_at_front(
                            parent,
                            Arc::clone(&args[0]),
                            &dims[0],
                            axis_data.size,
                            None,
                            prov,
                        )?;
                        let bp = make_params(vec![
                            ("axis", Arc::new(axis + 1)),
                            ("batch_dims", Arc::new(bdims)),
                        ]);
                        let o = bind_batch_primitive_with_parent(
                            parent,
                            &pref,
                            &[op, Arc::clone(&args[1])],
                            &bp,
                            prov,
                        )?;
                        Ok((o, vec![BatchDim::Axis(0)]))
                    }
                    (None, Some(_)) => {
                        let idx = bdim_at_front(
                            parent,
                            Arc::clone(&args[1]),
                            &dims[1],
                            axis_data.size,
                            None,
                            prov,
                        )?;
                        let bp = make_params(vec![
                            ("axis", Arc::new(axis)),
                            ("batch_dims", Arc::new(bdims)),
                        ]);
                        let o = bind_batch_primitive_with_parent(
                            parent,
                            &pref,
                            &[Arc::clone(&args[0]), idx],
                            &bp,
                            prov,
                        )?;
                        Ok((o, vec![BatchDim::Axis(axis)]))
                    }
                    (Some(_), Some(_)) => {
                        let op = bdim_at_front(
                            parent,
                            Arc::clone(&args[0]),
                            &dims[0],
                            axis_data.size,
                            None,
                            prov,
                        )?;
                        let idx = bdim_at_front(
                            parent,
                            Arc::clone(&args[1]),
                            &dims[1],
                            axis_data.size,
                            None,
                            prov,
                        )?;
                        let bp = make_params(vec![
                            ("axis", Arc::new(axis + 1)),
                            ("batch_dims", Arc::new(bdims + 1)),
                        ]);
                        let o =
                            bind_batch_primitive_with_parent(parent, &pref, &[op, idx], &bp, prov)?;
                        Ok((o, vec![BatchDim::Axis(0)]))
                    }
                }
            }),
        );
    }

    // scatter_add AD + Batching
    {
        let sa_j = scatter_add.clone();
        register_jvp(
            &scatter_add,
            Arc::new(move |parent, primals, tangents, params, prov| {
                let val_out = lax_bind_with_parent(parent, &sa_j, primals, params, prov)?;
                if ad::is_zero(&tangents[0]) && ad::is_zero(&tangents[2]) {
                    let z = ad::p2tz_core(&val_out, prov)?;
                    return Ok((val_out, z));
                }
                let p0 = if ad::is_zero(&tangents[0]) {
                    ad_util::zeros_like_aval(&ad::typeof_core(prov, &primals[0])?, prov)?
                } else {
                    Arc::clone(&tangents[0])
                };
                let p2 = if ad::is_zero(&tangents[2]) {
                    ad_util::zeros_like_aval(&ad::typeof_core(prov, &primals[2])?, prov)?
                } else {
                    Arc::clone(&tangents[2])
                };
                let t_out = lax_bind_with_parent(
                    parent,
                    &sa_j,
                    &[p0, Arc::clone(&primals[1]), p2],
                    params,
                    prov,
                )?;
                Ok((val_out, t_out))
            }),
        );
        let g_tr = gather.clone();
        register_transpose(
            &scatter_add,
            Arc::new(move |ct, args, params, prov| {
                let p = ad::detect_innermost_trace(&[Arc::clone(&ct), Arc::clone(&args[1])]);
                let c0 = if is_undefined_primal(&args[0]) {
                    Some(Arc::clone(&ct))
                } else {
                    None
                };
                let c2 = if is_undefined_primal(&args[2]) {
                    Some(lax_bind_with_parent(
                        p.as_ref(),
                        &g_tr,
                        &[ct, Arc::clone(&args[1])],
                        params,
                        prov,
                    )?)
                } else {
                    None
                };
                Ok(vec![c0, None, c2])
            }),
        );
        let sa_b = scatter_add.clone();
        register_fancy_batcher(
            &scatter_add,
            Arc::new(move |parent, axis_data, args, dims, params, prov| {
                let pref = PrimitiveRef::from(&sa_b);
                if dims.iter().all(BatchDim::is_not_mapped) {
                    let o = bind_batch_primitive_with_parent(parent, &pref, args, params, prov)?;
                    return Ok((o, vec![BatchDim::NotMapped]));
                }
                let axis = unbox_usize_param(params, "axis")?;
                let bdims = unbox_usize_param(params, "batch_dims").unwrap_or(0);
                let op = bdim_at_front(
                    parent,
                    Arc::clone(&args[0]),
                    &dims[0],
                    axis_data.size,
                    None,
                    prov,
                )?;
                let idx = bdim_at_front(
                    parent,
                    Arc::clone(&args[1]),
                    &dims[1],
                    axis_data.size,
                    None,
                    prov,
                )?;
                let up = bdim_at_front(
                    parent,
                    Arc::clone(&args[2]),
                    &dims[2],
                    axis_data.size,
                    None,
                    prov,
                )?;
                let bp = make_params(vec![
                    ("axis", Arc::new(axis + 1)),
                    ("batch_dims", Arc::new(bdims + 1)),
                ]);
                let o = bind_batch_primitive_with_parent(parent, &pref, &[op, idx, up], &bp, prov)?;
                Ok((o, vec![BatchDim::Axis(0)]))
            }),
        );
    }

    SlicingPrims {
        dynamic_slice,
        dynamic_update_slice,
        gather,
        scatter_add,
    }
});

pub fn dynamic_slice_p() -> &'static Primitive {
    &SLICING_PRIMS.dynamic_slice
}
pub fn dynamic_update_slice_p() -> &'static Primitive {
    &SLICING_PRIMS.dynamic_update_slice
}
pub fn gather_p() -> &'static Primitive {
    &SLICING_PRIMS.gather
}
pub fn scatter_add_p() -> &'static Primitive {
    &SLICING_PRIMS.scatter_add
}

pub fn slice(
    operand: &CoreIrValue,
    start_indices: &[usize],
    limit_indices: &[usize],
    strides: Option<&[usize]>,
) -> Result<CoreIrValue, SourceError> {
    let _ = &*SLICING_PRIMS;
    let st = strides.map_or_else(|| vec![1usize; start_indices.len()], <[usize]>::to_vec);
    lax_bind(
        slice_p(),
        &[Arc::clone(operand)],
        make_params(vec![
            ("start_indices", Arc::new(start_indices.to_vec())),
            ("limit_indices", Arc::new(limit_indices.to_vec())),
            ("strides", Arc::new(st)),
        ]),
    )
}

pub fn slice_in_dim(
    operand: &CoreIrValue,
    start_index: Option<isize>,
    limit_index: Option<isize>,
    stride: usize,
    axis: isize,
) -> Result<CoreIrValue, SourceError> {
    let prov = super::super::array::default_array_provider();
    let aval = ad::typeof_core(prov.as_ref(), operand)
        .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))?;
    let shaped = aval.downcast_ref::<ShapedArray>().ok_or_else(|| {
        SourceError::new(
            SourceErrorClass::TypeError,
            "expected ShapedArray in slice_in_dim",
        )
    })?;
    let ax = canonicalize_axis(axis, shaped.ndim())?;
    let dim = shaped.shape()[ax] as isize;
    let norm_bound = |v: isize| -> usize {
        if v < 0 {
            (v + dim).max(0) as usize
        } else {
            (v as usize).min(dim as usize)
        }
    };
    let s = start_index.map_or(0, norm_bound);
    let l = limit_index.map_or(dim as usize, norm_bound);
    let mut starts = vec![0usize; shaped.ndim()];
    let mut limits = shaped.shape().to_vec();
    let mut strides = vec![1usize; shaped.ndim()];
    starts[ax] = s;
    limits[ax] = l;
    strides[ax] = stride;
    slice(operand, &starts, &limits, Some(&strides))
}

pub fn dynamic_slice(
    operand: &CoreIrValue,
    start_indices: &[CoreIrValue],
    slice_sizes: &[usize],
) -> Result<CoreIrValue, SourceError> {
    let mut args = Vec::with_capacity(1 + start_indices.len());
    args.push(Arc::clone(operand));
    args.extend(start_indices.iter().cloned());
    lax_bind(
        dynamic_slice_p(),
        &args,
        make_params(vec![("slice_sizes", Arc::new(slice_sizes.to_vec()))]),
    )
}

pub fn dynamic_update_slice(
    operand: &CoreIrValue,
    update: &CoreIrValue,
    start_indices: &[CoreIrValue],
) -> Result<CoreIrValue, SourceError> {
    let mut args = Vec::with_capacity(2 + start_indices.len());
    args.push(Arc::clone(operand));
    args.push(Arc::clone(update));
    args.extend(start_indices.iter().cloned());
    lax_bind(dynamic_update_slice_p(), &args, empty_params())
}

pub fn gather(
    operand: &CoreIrValue,
    indices: &CoreIrValue,
    axis: isize,
) -> Result<CoreIrValue, SourceError> {
    let prov = super::super::array::default_array_provider();
    let aval = ad::typeof_core(prov.as_ref(), operand)
        .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))?;
    let shaped = aval.downcast_ref::<ShapedArray>().ok_or_else(|| {
        SourceError::new(
            SourceErrorClass::TypeError,
            "expected ShapedArray in gather",
        )
    })?;
    let ax = canonicalize_axis(axis, shaped.ndim())?;
    lax_bind(
        gather_p(),
        &[Arc::clone(operand), Arc::clone(indices)],
        make_params(vec![
            ("axis", Arc::new(ax)),
            ("batch_dims", Arc::new(0usize)),
        ]),
    )
}

pub fn scatter_add(
    operand: &CoreIrValue,
    indices: &CoreIrValue,
    updates: &CoreIrValue,
    axis: isize,
) -> Result<CoreIrValue, SourceError> {
    let prov = super::super::array::default_array_provider();
    let aval = ad::typeof_core(prov.as_ref(), operand)
        .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))?;
    let shaped = aval.downcast_ref::<ShapedArray>().ok_or_else(|| {
        SourceError::new(
            SourceErrorClass::TypeError,
            "expected ShapedArray in scatter_add",
        )
    })?;
    let ax = canonicalize_axis(axis, shaped.ndim())?;
    lax_bind(
        scatter_add_p(),
        &[
            Arc::clone(operand),
            Arc::clone(indices),
            Arc::clone(updates),
        ],
        make_params(vec![
            ("axis", Arc::new(ax)),
            ("batch_dims", Arc::new(0usize)),
        ]),
    )
}
