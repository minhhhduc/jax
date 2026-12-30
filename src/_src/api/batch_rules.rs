//! Standard batching rules.

use super::*;
use super::ad_rules::{align_batched_operand, broadcast_unbatched_shapes, register_explicit_broadcast_batcher};

pub(super) fn register_standard_batching_rules() {
    register_explicit_broadcast_batcher(ad_util::add_jaxvals_p(), false);

    // Broadcasting binary primitives (keep concrete unmapped NdArrayValues compact
    // so StableHLO lowering emits broadcast_in_dim instead of materializing on host)
    for prim in [
        lax::add_p(),
        lax::sub_p(),
        lax::mul_p(),
        lax::div_p(),
        lax::pow_p(),
        lax::max_p(),
        lax::min_p(),
        lax::eq_p(),
        lax::ne_p(),
        lax::lt_p(),
        lax::le_p(),
        lax::gt_p(),
        lax::ge_p(),
        lax::and_p(),
        lax::or_p(),
        lax::xor_p(),
        lax::atan2_p(),
        lax::rem_p(),
    ] {
        register_explicit_broadcast_batcher(&prim.as_primitive().expect("binary prim"), true);
    }

    // Vectorized unary primitives
    for prim in [
        lax::neg_p(),
        lax::abs_p(),
        lax::relu_p(),
        lax::sign_p(),
        lax::exp_p(),
        lax::log_p(),
        lax::sin_p(),
        lax::cos_p(),
        lax::tanh_p(),
        lax::sqrt_p(),
        lax::square_p(),
    ] {
        batching::defvectorized(&prim.as_primitive().expect("unary prim"));
    }
    batching::defvectorized(ad_util::stop_gradient_p());

    // reduce_sum / reduce_max / reduce_min / reduce_prod batching
    for prim in [
        lax::reduce_sum_p(),
        lax::reduce_max_p(),
        lax::reduce_min_p(),
        lax::reduce_prod_p(),
    ] {
        let prim_ref = prim.clone();
        batching::register_primitive_batcher(
            &prim.as_primitive().expect("reduce prim"),
            Arc::new(move |parent, vals, dims, params, provider| {
                let x = &vals[0];
                let BatchDim::Axis(bdim) = dims[0] else {
                    let out = batching::bind_batch_primitive_with_parent(
                        parent,
                        &prim_ref,
                        vals,
                        params,
                        provider,
                    )?;
                    return Ok((out, vec![BatchDim::NotMapped]));
                };
                let axes = read_usize_tuple_param(params, "axes")?;
                let shifted: Vec<usize> = axes
                    .iter()
                    .map(|&a| if a >= bdim { a + 1 } else { a })
                    .collect();
                let before = axes.iter().filter(|&&a| a < bdim).count();
                let out_bdim = bdim - before;
                let new_params = make_params(vec![("axes", usizes_param(&shifted))]);
                let out = batching::bind_batch_primitive_with_parent(
                    parent,
                    &prim_ref,
                    &[Arc::clone(x)],
                    &new_params,
                    provider,
                )?;
                Ok((out, vec![BatchDim::Axis(out_bdim)]))
            }),
        );
    }

    // sort batching: sort along `dimension` of the unbatched lanes; inserting the batch dim at
    // the front shifts non-negative dimensions by one (negative dims count from the end).
    batching::register_primitive_batcher(
        &lax::sort_p().as_primitive().expect("sort"),
        Arc::new(move |parent, vals, dims, params, provider| {
            let mapped: Vec<Option<usize>> = dims.iter().map(|d| d.as_axis()).collect();
            let Some(front) = mapped.iter().flatten().next().copied() else {
                let out = batching::bind_batch_primitive_with_parent(
                    parent,
                    lax::sort_p(),
                    vals,
                    params,
                    provider,
                )?;
                let n = if lax::sort_p()
                    .as_primitive()
                    .expect("sort")
                    .multiple_results()
                {
                    batching::unpack_multi_values(&out)?.len()
                } else {
                    1
                };
                return Ok((out, vec![BatchDim::NotMapped; n]));
            };
            if mapped.iter().flatten().any(|axis| *axis != front) {
                return Err(value_error(
                    "sort batching requires every operand on the same batch axis",
                ));
            }
            let mut moved = Vec::with_capacity(vals.len());
            for (value, dim) in vals.iter().zip(dims.iter()) {
                moved.push(if dim.is_not_mapped() {
                    Arc::clone(value)
                } else {
                    batching::bdim_at_front(parent, Arc::clone(value), dim, 0, None, provider)?
                });
            }
            // Python broadcasts unmapped operands (e.g. a constant index vector) to the batched
            // prototype shape, deleting the batch dimension from the target dims.
            let prototype_shape = provider.shape(&moved[mapped
                .iter()
                .position(|axis| axis.is_some())
                .expect("at least one mapped operand")])?;
            let target_dims: Vec<usize> = (1..prototype_shape.len()).collect();
            for (value, dim) in moved.iter_mut().zip(dims.iter()) {
                if dim.is_not_mapped() {
                    *value = lax::broadcast_in_dim(value, &prototype_shape, &target_dims)?;
                }
            }
            let dimension = lax::param_int(params, "dimension")
                .map_err(CoreIrError::Source)?
                .and_then(|value| isize::try_from(value).ok())
                .unwrap_or(-1);
            let stable = params
                .read()
                .expect("params lock poisoned")
                .get("is_stable")
                .and_then(|value| {
                    (&**value as &dyn std::any::Any)
                        .downcast_ref::<bool>()
                        .copied()
                })
                .unwrap_or(true);
            let num_keys = lax::param_int(params, "num_keys")
                .map_err(CoreIrError::Source)?
                .and_then(|value| usize::try_from(value).ok())
                .unwrap_or(1);
            let shifted = if dimension >= 0 {
                dimension + 1
            } else {
                dimension
            };
            let new_params = make_params(vec![
                (
                    "dimension",
                    Arc::new(num_bigint::BigInt::from(shifted)) as CoreIrValue,
                ),
                ("is_stable", Arc::new(stable) as CoreIrValue),
                (
                    "num_keys",
                    Arc::new(num_bigint::BigInt::from(num_keys)) as CoreIrValue,
                ),
            ]);
            let out = batching::bind_batch_primitive_with_parent(
                parent,
                lax::sort_p(),
                &moved,
                &new_params,
                provider,
            )?;
            let n = batching::unpack_multi_values(&out)?.len();
            Ok((out, vec![BatchDim::Axis(0); n]))
        }),
    );

    // select_n batching
    batching::register_primitive_batcher(
        &lax::select_p().as_primitive().expect("select_n"),
        Arc::new(|parent, vals, dims, params, provider| {
            if dims.iter().all(BatchDim::is_not_mapped) {
                let out = batching::bind_batch_primitive_with_parent(parent, lax::select_p(), vals, params, provider)?;
                return Ok((out, vec![BatchDim::NotMapped]));
            }
            let mut moved = Vec::with_capacity(vals.len());
            let mut batch_size = None;
            for (v, d) in vals.iter().zip(dims.iter()) {
                if let BatchDim::Axis(ax) = *d {
                    let vf = batching::bdim_at_front(parent, Arc::clone(v), &BatchDim::Axis(ax), 0, None, provider)?;
                    batch_size.get_or_insert(provider.shape(&vf)?[0]);
                    moved.push((vf, true));
                } else {
                    moved.push((Arc::clone(v), false));
                }
            }
            let b = batch_size.expect("at least one mapped operand");
            let mut target_unbatched = Vec::new();
            for (v, mapped) in &moved {
                let s = provider.shape(v)?;
                let u = if *mapped { &s[1..] } else { &s[..] };
                target_unbatched = broadcast_unbatched_shapes(&target_unbatched, u)?;
            }
            let mut target = Vec::with_capacity(1 + target_unbatched.len());
            target.push(b);
            target.extend(target_unbatched);
            let mut aligned = Vec::with_capacity(moved.len());
            for (v, mapped) in moved {
                let s = provider.shape(&v)?;
                aligned.push(align_batched_operand(parent, v, mapped, &s, &target, provider)?);
            }
            let out = batching::bind_batch_primitive_with_parent(parent, lax::select_p(), &aligned, params, provider)?;
            Ok((out, vec![BatchDim::Axis(0)]))
        }),
    );

    // clamp batching
    batching::register_primitive_batcher(
        &lax::clamp_p().as_primitive().expect("clamp"),
        Arc::new(|parent, vals, dims, params, provider| {
            if dims.iter().all(BatchDim::is_not_mapped) {
                let out = batching::bind_batch_primitive_with_parent(parent, lax::clamp_p(), vals, params, provider)?;
                return Ok((out, vec![BatchDim::NotMapped]));
            }
            let mut moved = Vec::with_capacity(vals.len());
            let mut batch_size = None;
            for (v, d) in vals.iter().zip(dims.iter()) {
                if let BatchDim::Axis(ax) = *d {
                    let vf = batching::bdim_at_front(parent, Arc::clone(v), &BatchDim::Axis(ax), 0, None, provider)?;
                    batch_size.get_or_insert(provider.shape(&vf)?[0]);
                    moved.push((vf, true));
                } else {
                    moved.push((Arc::clone(v), false));
                }
            }
            let b = batch_size.expect("at least one mapped operand");
            let mut target_unbatched = Vec::new();
            for (v, mapped) in &moved {
                let s = provider.shape(v)?;
                let u = if *mapped { &s[1..] } else { &s[..] };
                target_unbatched = broadcast_unbatched_shapes(&target_unbatched, u)?;
            }
            let mut target = Vec::with_capacity(1 + target_unbatched.len());
            target.push(b);
            target.extend(target_unbatched);
            let mut aligned = Vec::with_capacity(moved.len());
            for (v, mapped) in moved {
                let s = provider.shape(&v)?;
                aligned.push(align_batched_operand(parent, v, mapped, &s, &target, provider)?);
            }
            let out = batching::bind_batch_primitive_with_parent(parent, lax::clamp_p(), &aligned, params, provider)?;
            Ok((out, vec![BatchDim::Axis(0)]))
        }),
    );

    // concatenate batching
    batching::register_primitive_batcher(
        &lax::concatenate_p().as_primitive().expect("concatenate"),
        Arc::new(|parent, vals, dims, params, provider| {
            if dims.iter().all(BatchDim::is_not_mapped) {
                let out = batching::bind_batch_primitive_with_parent(parent, lax::concatenate_p(), vals, params, provider)?;
                return Ok((out, vec![BatchDim::NotMapped]));
            }
            let mut moved = Vec::with_capacity(vals.len());
            let mut batch_size = None;
            for (v, d) in vals.iter().zip(dims.iter()) {
                if let BatchDim::Axis(ax) = *d {
                    let vf = batching::bdim_at_front(parent, Arc::clone(v), &BatchDim::Axis(ax), 0, None, provider)?;
                    batch_size.get_or_insert(provider.shape(&vf)?[0]);
                    moved.push((vf, true));
                } else {
                    moved.push((Arc::clone(v), false));
                }
            }
            let b = batch_size.expect("at least one mapped operand");
            let mut aligned = Vec::with_capacity(moved.len());
            for (v, mapped) in moved {
                if mapped {
                    aligned.push(v);
                } else {
                    let s = provider.shape(&v)?;
                    let mut target = Vec::with_capacity(1 + s.len());
                    target.push(b);
                    target.extend(&s);
                    aligned.push(align_batched_operand(parent, v, false, &s, &target, provider)?);
                }
            }
            let dim = read_usize_param_or_zero(params, "dimension")?;
            let new_params = make_params(vec![("dimension", Arc::new(BigInt::from(dim + 1)) as CoreIrValue)]);
            let out = batching::bind_batch_primitive_with_parent(parent, lax::concatenate_p(), &aligned, &new_params, provider)?;
            Ok((out, vec![BatchDim::Axis(0)]))
        }),
    );

    // rev batching
    batching::register_primitive_batcher(
        &lax::rev_p().as_primitive().expect("rev"),
        Arc::new(|parent, vals, dims, params, provider| {
            let BatchDim::Axis(bdim) = dims[0] else {
                let out = batching::bind_batch_primitive_with_parent(parent, lax::rev_p(), vals, params, provider)?;
                return Ok((out, vec![BatchDim::NotMapped]));
            };
            let rev_dims = read_usize_tuple_param(params, "dimensions")?;
            let shifted: Vec<usize> = rev_dims
                .iter()
                .map(|&d| if d >= bdim { d + 1 } else { d })
                .collect();
            let new_params = make_params(vec![("dimensions", usizes_param(&shifted))]);
            let out = batching::bind_batch_primitive_with_parent(parent, lax::rev_p(), vals, &new_params, provider)?;
            Ok((out, vec![BatchDim::Axis(bdim)]))
        }),
    );

    // broadcast_in_dim batching
    batching::register_primitive_batcher(
        &lax::broadcast_in_dim_p()
            .as_primitive()
            .expect("broadcast_in_dim"),
        Arc::new(|parent, vals, dims, params, provider| {
            let x = &vals[0];
            let BatchDim::Axis(bdim) = dims[0] else {
                let out = batching::bind_batch_primitive_with_parent(
                    parent,
                    lax::broadcast_in_dim_p(),
                    vals,
                    params,
                    provider,
                )?;
                return Ok((out, vec![BatchDim::NotMapped]));
            };
            let x_front = batching::bdim_at_front(parent, Arc::clone(x), &BatchDim::Axis(bdim), 0, None, provider)?;
            let x_shape = provider.shape(&x_front)?;
            let batch_size = x_shape[0];
            let mut shape = read_usize_tuple_param(params, "shape")?;
            let bdims = read_usize_tuple_param(params, "broadcast_dimensions")?;
            shape.insert(0, batch_size);
            let mut new_bdims = Vec::with_capacity(bdims.len() + 1);
            new_bdims.push(0);
            new_bdims.extend(bdims.into_iter().map(|d| d + 1));
            let new_params = make_params(vec![
                ("shape", usizes_param(&shape)),
                ("broadcast_dimensions", usizes_param(&new_bdims)),
            ]);
            let out = batching::bind_batch_primitive_with_parent(
                parent,
                lax::broadcast_in_dim_p(),
                &[x_front],
                &new_params,
                provider,
            )?;
            Ok((out, vec![BatchDim::Axis(0)]))
        }),
    );

    // reshape batching
    batching::register_primitive_batcher(
        &lax::reshape_p().as_primitive().expect("reshape"),
        Arc::new(|parent, vals, dims, params, provider| {
            let x = &vals[0];
            let BatchDim::Axis(bdim) = dims[0] else {
                let out = batching::bind_batch_primitive_with_parent(
                    parent,
                    lax::reshape_p(),
                    vals,
                    params,
                    provider,
                )?;
                return Ok((out, vec![BatchDim::NotMapped]));
            };
            let x_front = batching::bdim_at_front(parent, Arc::clone(x), &BatchDim::Axis(bdim), 0, None, provider)?;
            let x_shape = provider.shape(&x_front)?;
            let batch_size = x_shape[0];
            let mut new_sizes = read_usize_tuple_param(params, "new_sizes")?;
            new_sizes.insert(0, batch_size);
            let new_params = make_params(vec![("new_sizes", usizes_param(&new_sizes))]);
            let out = batching::bind_batch_primitive_with_parent(
                parent,
                lax::reshape_p(),
                &[x_front],
                &new_params,
                provider,
            )?;
            Ok((out, vec![BatchDim::Axis(0)]))
        }),
    );

    // transpose batching
    batching::register_primitive_batcher(
        &lax::transpose_p().as_primitive().expect("transpose"),
        Arc::new(|parent, vals, dims, params, provider| {
            let x = &vals[0];
            let BatchDim::Axis(bdim) = dims[0] else {
                let out = batching::bind_batch_primitive_with_parent(
                    parent,
                    lax::transpose_p(),
                    vals,
                    params,
                    provider,
                )?;
                return Ok((out, vec![BatchDim::NotMapped]));
            };
            let x_front = batching::bdim_at_front(parent, Arc::clone(x), &BatchDim::Axis(bdim), 0, None, provider)?;
            let perm = read_usize_tuple_param(params, "permutation")?;
            let mut new_perm = Vec::with_capacity(perm.len() + 1);
            new_perm.push(0);
            new_perm.extend(perm.into_iter().map(|p| p + 1));
            let new_params = make_params(vec![("permutation", usizes_param(&new_perm))]);
            let out = batching::bind_batch_primitive_with_parent(
                parent,
                lax::transpose_p(),
                &[x_front],
                &new_params,
                provider,
            )?;
            Ok((out, vec![BatchDim::Axis(0)]))
        }),
    );

    // squeeze batching
    batching::register_primitive_batcher(
        &lax::squeeze_p().as_primitive().expect("squeeze"),
        Arc::new(|parent, vals, dims, params, provider| {
            let x = &vals[0];
            let BatchDim::Axis(bdim) = dims[0] else {
                let out = batching::bind_batch_primitive_with_parent(
                    parent,
                    lax::squeeze_p(),
                    vals,
                    params,
                    provider,
                )?;
                return Ok((out, vec![BatchDim::NotMapped]));
            };
            let sq_dims = read_usize_tuple_param(params, "dimensions")?;
            let shifted: Vec<usize> = sq_dims
                .iter()
                .map(|&d| if d >= bdim { d + 1 } else { d })
                .collect();
            let before = sq_dims.iter().filter(|&&d| d < bdim).count();
            let new_params = make_params(vec![("dimensions", usizes_param(&shifted))]);
            let out = batching::bind_batch_primitive_with_parent(
                parent,
                lax::squeeze_p(),
                &[Arc::clone(x)],
                &new_params,
                provider,
            )?;
            Ok((out, vec![BatchDim::Axis(bdim - before)]))
        }),
    );

    // dot_general batching
    batching::register_primitive_batcher(
        &lax::dot_general_p().as_primitive().expect("dot_general"),
        Arc::new(|parent, vals, dims, params, provider| {
            let lhs = &vals[0];
            let rhs = &vals[1];
            let ((lc, rc), (lb, rb)) =
                lax::param_dimension_numbers(params).map_err(CoreIrError::Source)?;
            let shift = |axes: &[usize], b: usize| -> Vec<usize> {
                axes.iter().map(|&a| if a >= b { a + 1 } else { a }).collect()
            };
            match (&dims[0], &dims[1]) {
                (BatchDim::Axis(l_ax), BatchDim::Axis(r_ax)) => {
                    let mut new_lb = vec![*l_ax];
                    new_lb.extend(shift(&lb, *l_ax));
                    let mut new_rb = vec![*r_ax];
                    new_rb.extend(shift(&rb, *r_ax));
                    let new_dims: DotDimensionNumbers =
                        ((shift(&lc, *l_ax), shift(&rc, *r_ax)), (new_lb, new_rb));
                    let new_params =
                        make_params(vec![("dimension_numbers", dot_dims_param(&new_dims))]);
                    let out = batching::bind_batch_primitive_with_parent(
                        parent,
                        lax::dot_general_p(),
                        &[Arc::clone(lhs), Arc::clone(rhs)],
                        &new_params,
                        provider,
                    )?;
                    Ok((out, vec![BatchDim::Axis(0)]))
                }
                (BatchDim::Axis(l_ax), BatchDim::NotMapped) => {
                    let new_lc = shift(&lc, *l_ax);
                    let new_lb = shift(&lb, *l_ax);
                    let lhs_rank = provider.shape(lhs)?.len();
                    let free_before = (0..lhs_rank)
                        .filter(|d| !new_lb.contains(d) && !new_lc.contains(d) && d < l_ax)
                        .count();
                    let out_bdim = new_lb.len() + free_before;
                    let new_dims: DotDimensionNumbers = ((new_lc, rc), (new_lb, rb));
                    let new_params =
                        make_params(vec![("dimension_numbers", dot_dims_param(&new_dims))]);
                    let out = batching::bind_batch_primitive_with_parent(
                        parent,
                        lax::dot_general_p(),
                        &[Arc::clone(lhs), Arc::clone(rhs)],
                        &new_params,
                        provider,
                    )?;
                    Ok((out, vec![BatchDim::Axis(out_bdim)]))
                }
                (BatchDim::NotMapped, BatchDim::Axis(r_ax)) => {
                    let new_rc = shift(&rc, *r_ax);
                    let new_rb = shift(&rb, *r_ax);
                    let lhs_rank = provider.shape(lhs)?.len();
                    let lhs_free_len = lhs_rank - lb.len() - lc.len();
                    let rhs_rank = provider.shape(rhs)?.len();
                    let rhs_free_before = (0..rhs_rank)
                        .filter(|d| !new_rb.contains(d) && !new_rc.contains(d) && d < r_ax)
                        .count();
                    let out_bdim = lb.len() + lhs_free_len + rhs_free_before;
                    let new_dims: DotDimensionNumbers = ((lc, new_rc), (lb, new_rb));
                    let new_params =
                        make_params(vec![("dimension_numbers", dot_dims_param(&new_dims))]);
                    let out = batching::bind_batch_primitive_with_parent(
                        parent,
                        lax::dot_general_p(),
                        &[Arc::clone(lhs), Arc::clone(rhs)],
                        &new_params,
                        provider,
                    )?;
                    Ok((out, vec![BatchDim::Axis(out_bdim)]))
                }
                _ => {
                    let out = batching::bind_batch_primitive_with_parent(
                        parent,
                        lax::dot_general_p(),
                        vals,
                        params,
                        provider,
                    )?;
                    Ok((out, vec![BatchDim::NotMapped]))
                }
            }
        }),
    );
}

// ---------------------------------------------------------------------------
// Small internal helpers
// ---------------------------------------------------------------------------

