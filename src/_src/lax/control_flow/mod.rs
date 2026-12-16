//! Structured control-flow primitives (`cond`, `switch`, `while_loop`, `fori_loop`, `scan`)
//! from `jax._src.lax.control_flow`.

use std::sync::{Arc, LazyLock};

use indexmap::IndexMap;

use super::super::ad_util;
use super::super::api::detect_parent_trace;
use super::super::array::{Array, array_val, as_array, default_array_provider};
use super::super::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, EvalOutput, Jaxpr, JaxprEqn, JaxprEvalProvider,
    JaxprParams, JaxprTuple, Primitive, PrimitiveRef, ShapedArray, SourceError, SourceErrorClass,
    eval_jaxpr,
};
use super::super::interpreters::ad::{
    self, AdProvider, LinearizeRuleOutput, bind_primitive_with_parent, is_undefined_primal, is_zero,
    register_jvp, register_linearize, register_transpose,
};
use super::super::interpreters::batching::{
    self, BatchDim, bdim_at_front, bind_batch_primitive_with_parent, register_fancy_batcher,
};
use super::super::interpreters::partial_eval::{convert_constvars_jaxpr, trace_to_jaxpr_dynamic};
use super::super::linear_util::{DebugInfo, ResultPaths, WrappedFun, wrap_init};
use super::super::source_info_util::SourceInfo;
use super::lax::ad_aval_ref;
use super::utils::{core_to_array, extract_avals, make_params};

/// Host-callable trace closure for control flow branches/loops: accepts flat slice of `CoreIrValue`
/// and returns flat `Vec<CoreIrValue>` outputs.
pub type TraceFn =
    Arc<dyn Fn(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, SourceError> + Send + Sync>;

struct CfEvalBridge<'a>(&'a dyn AdProvider);

impl JaxprEvalProvider for CfEvalBridge<'_> {
    fn bind_primitive(
        &mut self,
        eqn: &JaxprEqn,
        args: &[CoreIrValue],
        bind_params: JaxprParams,
        _source_info: &SourceInfo,
    ) -> Result<EvalOutput, CoreIrError> {
        let parent = detect_parent_trace(args);
        let prim = eqn.primitive();
        let out = bind_primitive_with_parent(parent.as_ref(), &prim, args, &bind_params, self.0)?;
        if prim.multiple_results() {
            if let Some(tuple) = out.downcast_ref::<JaxprTuple>() {
                Ok(EvalOutput::Multiple(tuple.items().to_vec()))
            } else {
                Ok(EvalOutput::Single(out))
            }
        } else {
            Ok(EvalOutput::Single(out))
        }
    }
}

fn cf_bind_multi(
    prim: &Primitive,
    args: &[CoreIrValue],
    params: JaxprParams,
) -> Result<Vec<CoreIrValue>, SourceError> {
    let prov = default_array_provider();
    let parent = detect_parent_trace(args);
    let pref = PrimitiveRef::from(prim);
    let out = bind_primitive_with_parent(parent.as_ref(), &pref, args, &params, prov.as_ref())
        .map_err(|err| {
            SourceError::new(
                err.source_class().unwrap_or(SourceErrorClass::RuntimeError),
                err.to_string(),
            )
        })?;
    if let Some(t) = out.downcast_ref::<JaxprTuple>() {
        Ok(t.items().to_vec())
    } else {
        Ok(vec![out])
    }
}

fn unpack_multi(val: CoreIrValue) -> Vec<CoreIrValue> {
    if let Some(t) = val.downcast_ref::<JaxprTuple>() {
        t.items().to_vec()
    } else {
        vec![val]
    }
}

fn trace_closed_subjaxpr(
    name: &str,
    in_avals: &[AbstractValueRef],
    fun: TraceFn,
) -> Result<(Jaxpr, Vec<CoreIrValue>), SourceError> {
    let prov = default_array_provider();
    let dbg = DebugInfo::new(
        name,
        format!("{name} control_flow:1"),
        None,
        ResultPaths::Unknown,
    );
    let wrapped: WrappedFun = wrap_init(
        name.to_owned(),
        Arc::new(move |args, _kw| {
            let outs = fun(args)?;
            Ok(Arc::new(JaxprTuple::new(outs)) as CoreIrValue)
        }),
        None,
        dbg,
    );
    let (raw_jaxpr, _out_avals, consts) = trace_to_jaxpr_dynamic(
        &wrapped,
        in_avals,
        None,
        false,
        false,
        prov.as_ref(),
        prov.as_ref(),
    )
    .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))?;
    let closed_vars_moved = convert_constvars_jaxpr(&raw_jaxpr)
        .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))?;
    Ok((closed_vars_moved, consts))
}

fn trace_fn_with_consts_to_jaxpr(
    name: &str,
    in_avals: &[AbstractValueRef],
    prov: &dyn AdProvider,
    fun: impl Fn(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> + Send + Sync + 'static,
) -> Result<(Jaxpr, Vec<CoreIrValue>), CoreIrError> {
    let dbg = DebugInfo::new(name, format!("{name} cf_ad:1"), None, ResultPaths::Unknown);
    let wrapped: WrappedFun = wrap_init(
        name.to_owned(),
        Arc::new(move |args, _kw| {
            let outs = fun(args).map_err(|e| {
                SourceError::new(
                    e.source_class().unwrap_or(SourceErrorClass::RuntimeError),
                    e.to_string(),
                )
            })?;
            Ok(Arc::new(JaxprTuple::new(outs)) as CoreIrValue)
        }),
        None,
        dbg,
    );
    let (raw_jaxpr, _out_avals, consts) =
        trace_to_jaxpr_dynamic(&wrapped, in_avals, None, false, false, prov, prov)
            .map_err(super::super::core::JaxprError::into_core_err_compat)?;
    let converted = convert_constvars_jaxpr(&raw_jaxpr).map_err(|e| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::RuntimeError,
            e.to_string(),
        ))
    })?;
    Ok((converted, consts))
}

trait JaxprErrCompat {
    fn into_core_err_compat(self) -> CoreIrError;
}
impl JaxprErrCompat for super::super::core::JaxprError {
    fn into_core_err_compat(self) -> CoreIrError {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::RuntimeError,
            self.to_string(),
        ))
    }
}

fn unbox_jaxprs_param(params: &JaxprParams, key: &str) -> Result<Vec<Jaxpr>, CoreIrError> {
    let g = params.read().expect("params lock poisoned");
    g.get(key)
        .and_then(|v| v.downcast_ref::<Vec<Jaxpr>>().cloned())
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::KeyError,
                format!("missing Vec<Jaxpr> param '{key}'"),
            ))
        })
}

fn unbox_jaxpr_param(params: &JaxprParams, key: &str) -> Result<Jaxpr, CoreIrError> {
    let g = params.read().expect("params lock poisoned");
    g.get(key)
        .and_then(|v| v.downcast_ref::<Jaxpr>().cloned())
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::KeyError,
                format!("missing Jaxpr param '{key}'"),
            ))
        })
}

fn unbox_usize_param_cf(params: &JaxprParams, key: &str) -> Result<usize, CoreIrError> {
    let g = params.read().expect("params lock poisoned");
    g.get(key)
        .and_then(|v| v.downcast_ref::<usize>().copied())
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::KeyError,
                format!("missing usize param '{key}'"),
            ))
        })
}

fn unbox_bool_param_cf(params: &JaxprParams, key: &str) -> Result<bool, CoreIrError> {
    let g = params.read().expect("params lock poisoned");
    g.get(key)
        .and_then(|v| v.downcast_ref::<bool>().copied())
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::KeyError,
                format!("missing bool param '{key}'"),
            ))
        })
}

fn eval_subjaxpr_host(
    jaxpr: &Jaxpr,
    args: &[CoreIrValue],
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let prov = default_array_provider();
    let consts = jaxpr.consts().read().expect("consts poisoned").clone();
    let mut bridge = CfEvalBridge(prov.as_ref());
    eval_jaxpr(jaxpr, &consts, args, false, &mut bridge).map_err(|e| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::RuntimeError,
            e.to_string(),
        ))
    })
}

fn branch_index_from_scalar(val: &CoreIrValue, num_branches: usize) -> Result<usize, CoreIrError> {
    let arr = core_to_array(val)?;
    if arr.dtype() == super::super::dtypes::DType::Bool {
        let flag = arr.item_bool().map_err(CoreIrError::Source)?;
        Ok(if flag && num_branches > 1 { 1 } else { 0 })
    } else {
        let idx = arr.item_i64().map_err(CoreIrError::Source)?;
        Ok(idx.clamp(0, (num_branches - 1) as i64) as usize)
    }
}

fn slice_time_step(xs: &[CoreIrValue], t: usize) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let mut out = Vec::with_capacity(xs.len());
    for x in xs {
        let arr = as_array(x).map_err(CoreIrError::Source)?;
        let mut starts = vec![0usize; arr.ndim()];
        let mut limits = arr.shape().to_vec();
        let strides = vec![1usize; arr.ndim()];
        starts[0] = t;
        limits[0] = t + 1;
        let slc = arr
            .slice_host(&starts, &limits, &strides)
            .map_err(CoreIrError::Source)?;
        let sqz = slc.squeeze_host(&[0]).map_err(CoreIrError::Source)?;
        out.push(array_val(sqz));
    }
    Ok(out)
}

fn stack_time_outputs(
    per_step_outs: Vec<Vec<CoreIrValue>>,
    y_avals: &[AbstractValueRef],
    length: usize,
    reverse: bool,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let mut steps = per_step_outs;
    if reverse {
        steps.reverse();
    }
    let num_ys = y_avals.len();
    let mut stacked = Vec::with_capacity(num_ys);
    for (j, y_av) in y_avals.iter().enumerate() {
        if length == 0 {
            let shaped = y_av.downcast_ref::<ShapedArray>().ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::TypeError,
                    "expected ShapedArray in scan empty output",
                ))
            })?;
            let mut sh = vec![0usize];
            sh.extend_from_slice(shaped.shape());
            let empty = Array::zeros(&sh, shaped.dtype())
                .map_err(CoreIrError::Source)?
                .with_weak_type(shaped.weak_type());
            stacked.push(array_val(empty));
        } else {
            let mut arrs = Vec::with_capacity(length);
            for step in &steps {
                arrs.push(as_array(&step[j]).map_err(CoreIrError::Source)?);
            }
            let s = Array::stack_host(&arrs, 0).map_err(CoreIrError::Source)?;
            stacked.push(array_val(s));
        }
    }
    Ok(stacked)
}

struct ControlFlowPrims {
    cond: Primitive,
    while_loop: Primitive,
    scan: Primitive,
}

static CONTROL_FLOW_PRIMS: LazyLock<ControlFlowPrims> = LazyLock::new(|| {
    // -----------------------------------------------------------------------
    // cond_p (2 or N branches)
    // -----------------------------------------------------------------------
    let cond = Primitive::new("cond");
    cond.set_multiple_results(true);
    cond.def_impl(Arc::new(|args, params| {
        let branches = unbox_jaxprs_param(params, "branches")?;
        if branches.is_empty() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "cond requires at least 1 branch",
            )));
        }
        let idx = branch_index_from_scalar(&args[0], branches.len())?;
        let outs = eval_subjaxpr_host(&branches[idx], &args[1..])?;
        Ok(Arc::new(JaxprTuple::new(outs)))
    }));
    cond.def_abstract_eval(Arc::new(|args, params| {
        let _avals = extract_avals(args)?;
        let branches = unbox_jaxprs_param(params, "branches")?;
        let out_avals = branches[0].out_avals();
        let boxed: Vec<CoreIrValue> = out_avals
            .into_iter()
            .map(|a| Arc::new(a) as CoreIrValue)
            .collect();
        Ok(Arc::new(JaxprTuple::new(boxed)))
    }));

    // cond JVP
    {
        let cond_j = cond.clone();
        register_jvp(
            &cond,
            Arc::new(move |parent, primals, tangents, params, prov| {
                let branches = unbox_jaxprs_param(params, "branches")?;
                let num_ops = primals.len() - 1;
                let nz_all = vec![true; num_ops];
                let mut jvp_branches = Vec::with_capacity(branches.len());
                for b in &branches {
                    let (jb, _) = ad::jvp_jaxpr(b, &nz_all, &[true], prov).map_err(|e| {
                        CoreIrError::Source(SourceError::new(
                            SourceErrorClass::RuntimeError,
                            e.to_string(),
                        ))
                    })?;
                    jvp_branches.push(jb);
                }
                let num_outs = branches[0].out_avals().len();
                let mut j_args = Vec::with_capacity(1 + 2 * num_ops);
                j_args.push(Arc::clone(&primals[0]));
                j_args.extend(primals[1..].iter().cloned());
                for (p, t) in primals[1..].iter().zip(tangents[1..].iter()) {
                    if is_zero(t) {
                        j_args.push(ad_util::zeros_like_aval(&ad::typeof_core(prov, p)?, prov)?);
                    } else {
                        j_args.push(Arc::clone(t));
                    }
                }
                let j_params = make_params(vec![("branches", Arc::new(jvp_branches))]);
                let packed = bind_primitive_with_parent(
                    parent,
                    &PrimitiveRef::from(&cond_j),
                    &j_args,
                    &j_params,
                    prov,
                )?;
                let items = unpack_multi(packed);
                let out_p = Arc::new(JaxprTuple::new(items[..num_outs].to_vec())) as CoreIrValue;
                let out_t = Arc::new(JaxprTuple::new(items[num_outs..].to_vec())) as CoreIrValue;
                Ok((out_p, out_t))
            }),
        );
    }

    // cond linearize (splits each branch into padded fwd + tangent_jaxpr)
    {
        let cond_lin = cond.clone();
        register_linearize(
            &cond,
            Arc::new(move |parent, _is_vjp, nonzeros, primals, params, prov| {
                let branches = unbox_jaxprs_param(params, "branches")?;
                let nz_ops: Vec<bool> = nonzeros[1..].to_vec();
                let num_outs = branches[0].out_avals().len();
                let mut branch_fwd_lits = Vec::with_capacity(branches.len());
                let mut branch_tans = Vec::with_capacity(branches.len());
                let mut res_avals_per_branch: Vec<Vec<AbstractValueRef>> =
                    Vec::with_capacity(branches.len());

                for b in &branches {
                    let lin = ad::linearize_jaxpr(b, &nz_ops, &[true], &[false], false, prov)
                        .map_err(|e| {
                            CoreIrError::Source(SourceError::new(
                                SourceErrorClass::RuntimeError,
                                e.to_string(),
                            ))
                        })?;
                    let res_avals = lin.fwd_out_avals[num_outs..].to_vec();
                    res_avals_per_branch.push(res_avals);
                    branch_fwd_lits.push(lin.fwd_jaxpr);
                    branch_tans.push(lin.tangent_jaxpr);
                }

                let mut branch_offsets = Vec::with_capacity(branches.len());
                let mut total_res_avals = Vec::new();
                for ravs in &res_avals_per_branch {
                    branch_offsets.push(total_res_avals.len());
                    total_res_avals.extend(ravs.iter().cloned());
                }

                // Wrap each fwd branch to return (primals_out..., padded_residuals...)
                let op_avals = branches[0].in_avals();
                let mut padded_fwds = Vec::with_capacity(branches.len());
                for (b_idx, fwd_j) in branch_fwd_lits.into_iter().enumerate() {
                    let off = branch_offsets[b_idx];
                    let cnt = res_avals_per_branch[b_idx].len();
                    let all_res_av = total_res_avals.clone();
                    let fwd_j_c = fwd_j.clone();
                    let (wrapped_fwd, extra_consts) = trace_fn_with_consts_to_jaxpr(
                        "cond_fwd_branch",
                        &op_avals,
                        prov,
                        move |inner_args| {
                            let consts = fwd_j_c.consts().read().expect("consts poisoned").clone();
                            let mut bridge = CfEvalBridge(prov);
                            let f_outs =
                                eval_jaxpr(&fwd_j_c, &consts, inner_args, false, &mut bridge)
                                    .map_err(|e| {
                                        CoreIrError::Source(SourceError::new(
                                            SourceErrorClass::RuntimeError,
                                            e.to_string(),
                                        ))
                                    })?;
                            let mut out = f_outs[..num_outs].to_vec();
                            let local_res = &f_outs[num_outs..];
                            for (g_idx, av) in all_res_av.iter().enumerate() {
                                if g_idx >= off && g_idx < off + cnt {
                                    out.push(Arc::clone(&local_res[g_idx - off]));
                                } else {
                                    out.push(ad_util::zeros_like_aval(av, prov)?);
                                }
                            }
                            Ok(out)
                        },
                    )?;
                    let _ = extra_consts;
                    padded_fwds.push(wrapped_fwd);
                }

                // Wrap each tangent branch to take (all_padded_res..., d_ops...)
                let d_op_avals: Vec<AbstractValueRef> = op_avals
                    .iter()
                    .zip(nz_ops.iter())
                    .filter_map(|(a, &nz)| nz.then(|| a.to_tangent_aval().ok()).flatten())
                    .collect();
                let mut tan_in_avals = total_res_avals.clone();
                tan_in_avals.extend(d_op_avals);
                let mut wrapped_tans = Vec::with_capacity(branches.len());
                let total_res_len = total_res_avals.len();
                for (b_idx, tan_j) in branch_tans.into_iter().enumerate() {
                    let off = branch_offsets[b_idx];
                    let cnt = res_avals_per_branch[b_idx].len();
                    let tan_j_c = tan_j.clone();
                    let (wrapped_t, _) = trace_fn_with_consts_to_jaxpr(
                        "cond_tan_branch",
                        &tan_in_avals,
                        prov,
                        move |inner_args| {
                            let consts = tan_j_c.consts().read().expect("consts poisoned").clone();
                            let mut t_args =
                                Vec::with_capacity(cnt + inner_args.len() - total_res_len);
                            t_args.extend_from_slice(&inner_args[off..off + cnt]);
                            t_args.extend_from_slice(&inner_args[total_res_len..]);
                            let mut bridge = CfEvalBridge(prov);
                            eval_jaxpr(&tan_j_c, &consts, &t_args, false, &mut bridge).map_err(
                                |e| {
                                    CoreIrError::Source(SourceError::new(
                                        SourceErrorClass::RuntimeError,
                                        e.to_string(),
                                    ))
                                },
                            )
                        },
                    )?;
                    wrapped_tans.push(wrapped_t);
                }

                let fwd_out = bind_primitive_with_parent(
                    parent,
                    &PrimitiveRef::from(&cond_lin),
                    primals,
                    &make_params(vec![("branches", Arc::new(padded_fwds))]),
                    prov,
                )?;
                let items = unpack_multi(fwd_out);
                let out_primals = items[..num_outs].to_vec();
                let mut res_vec = Vec::with_capacity(1 + total_res_len);
                res_vec.push(Arc::clone(&primals[0]));
                res_vec.extend_from_slice(&items[num_outs..]);

                let cond_t_ref = cond_lin.clone();
                let linearized: ad::LinearizedFn =
                    Box::new(move |t_parent, res, _sres, ts, t_prov| {
                        let mut args_in = Vec::with_capacity(res.len() + ts.len() - 1);
                        args_in.extend_from_slice(res); // [pred, all_res...]
                        for (t, &nz) in ts[1..].iter().zip(nz_ops.iter()) {
                            if nz {
                                args_in.push(Arc::clone(t));
                            }
                        }
                        let tp = make_params(vec![("branches", Arc::new(wrapped_tans.clone()))]);
                        bind_primitive_with_parent(
                            t_parent,
                            &PrimitiveRef::from(&cond_t_ref),
                            &args_in,
                            &tp,
                            t_prov,
                        )
                    });
                Ok(LinearizeRuleOutput {
                    primal_out: Arc::new(JaxprTuple::new(out_primals)),
                    tangent_nzs_out: vec![true; num_outs],
                    residuals: res_vec,
                    structured_res: None,
                    linearized,
                })
            }),
        );
    }

    // cond transpose
    {
        let cond_tr = cond.clone();
        register_transpose(
            &cond,
            Arc::new(move |ct_in, args, params, prov| {
                let branches = unbox_jaxprs_param(params, "branches")?;
                let pred = &args[0];
                let op_args = &args[1..];
                let mut undefs = Vec::new();
                for (i, a) in op_args.iter().enumerate() {
                    if is_undefined_primal(a) {
                        undefs.push(i);
                    }
                }
                if undefs.is_empty() {
                    return Ok(vec![None; args.len()]);
                }
                let ct_items = unpack_multi(ct_in);
                let ct_avals: Vec<AbstractValueRef> = ct_items
                    .iter()
                    .map(|c| ad_aval_ref(c, prov))
                    .collect::<Result<Vec<_>, _>>()?;
                let known_vals: Vec<CoreIrValue> = op_args
                    .iter()
                    .filter(|a| !is_undefined_primal(a))
                    .cloned()
                    .collect();
                let known_avals: Vec<AbstractValueRef> = known_vals
                    .iter()
                    .map(|v| ad_aval_ref(v, prov))
                    .collect::<Result<Vec<_>, _>>()?;
                let undef_avals: Vec<AbstractValueRef> = undefs
                    .iter()
                    .map(|&i| ad_aval_ref(&op_args[i], prov))
                    .collect::<Result<Vec<_>, _>>()?;

                let mut tr_in_avals = known_avals.clone();
                tr_in_avals.extend(ct_avals.clone());

                let mut transposed_branches = Vec::with_capacity(branches.len());
                let known_len = known_avals.len();
                for b in &branches {
                    let b_c = b.clone();
                    let undefs_c = undefs.clone();
                    let undef_avals_c = undef_avals.clone();
                    let num_ops = op_args.len();
                    let (tb, _) = trace_fn_with_consts_to_jaxpr(
                        "cond_transpose_branch",
                        &tr_in_avals,
                        prov,
                        move |tr_args| {
                            let k_slice = &tr_args[..known_len];
                            let ct_slice = &tr_args[known_len..];
                            let mut b_primals = vec![None; num_ops];
                            let mut k_it = k_slice.iter().cloned();
                            for (u_idx, &op_i) in undefs_c.iter().enumerate() {
                                b_primals[op_i] = Some(Arc::new(ad::UndefinedPrimal::new(
                                    undef_avals_c[u_idx].clone(),
                                ))
                                    as CoreIrValue);
                            }
                            for slot in &mut b_primals {
                                if slot.is_none() {
                                    *slot = Some(k_it.next().unwrap());
                                }
                            }
                            let unwrapped: Vec<CoreIrValue> =
                                b_primals.into_iter().map(Option::unwrap).collect();
                            let b_consts = b_c.consts().read().expect("consts poisoned").clone();
                            let (all_cts, _) = ad::backward_pass(
                                &b_c, false, &b_consts, &unwrapped, ct_slice, prov,
                            )
                            .map_err(|e| {
                                CoreIrError::Source(SourceError::new(
                                    SourceErrorClass::RuntimeError,
                                    e.to_string(),
                                ))
                            })?;
                            let mut res = Vec::with_capacity(undefs_c.len());
                            for (u_pos, &op_i) in undefs_c.iter().enumerate() {
                                let ct_v = &all_cts[op_i];
                                if is_zero(ct_v) {
                                    res.push(ad_util::zeros_like_aval(
                                        &undef_avals_c[u_pos],
                                        prov,
                                    )?);
                                } else {
                                    res.push(Arc::clone(ct_v));
                                }
                            }
                            Ok(res)
                        },
                    )?;
                    transposed_branches.push(tb);
                }
                let mut tr_call_args = Vec::with_capacity(1 + known_len + ct_items.len());
                tr_call_args.push(Arc::clone(pred));
                tr_call_args.extend(known_vals);
                tr_call_args.extend(ct_items);
                let p = ad::detect_innermost_trace(&tr_call_args);
                let out_packed = bind_primitive_with_parent(
                    p.as_ref(),
                    &PrimitiveRef::from(&cond_tr),
                    &tr_call_args,
                    &make_params(vec![("branches", Arc::new(transposed_branches))]),
                    prov,
                )?;
                let out_items = unpack_multi(out_packed);
                let mut final_cts = vec![None; args.len()];
                for (u_pos, &op_i) in undefs.iter().enumerate() {
                    final_cts[1 + op_i] = Some(Arc::clone(&out_items[u_pos]));
                }
                Ok(final_cts)
            }),
        );
    }

    // cond Batching
    {
        let cond_b = cond.clone();
        register_fancy_batcher(
            &cond,
            Arc::new(move |parent, axis_data, args, dims, params, prov| {
                let branches = unbox_jaxprs_param(params, "branches")?;
                let pref = PrimitiveRef::from(&cond_b);
                if dims.iter().all(BatchDim::is_not_mapped) {
                    let o = bind_batch_primitive_with_parent(parent, &pref, args, params, prov)?;
                    let n = branches[0].out_avals().len();
                    return Ok((o, vec![BatchDim::NotMapped; n]));
                }
                if dims[0].as_axis().is_some() {
                    return Err(CoreIrError::Source(SourceError::new(
                        SourceErrorClass::NotImplementedError,
                        "vmap over cond predicate requires select/where or explicit branch alignment",
                    )));
                }
                let mut b_args = Vec::with_capacity(args.len());
                b_args.push(Arc::clone(&args[0]));
                let mut in_batched = Vec::with_capacity(args.len() - 1);
                for (a, d) in args[1..].iter().zip(dims[1..].iter()) {
                    if d.is_not_mapped() {
                        in_batched.push(false);
                        b_args.push(Arc::clone(a));
                    } else {
                        in_batched.push(true);
                        b_args.push(bdim_at_front(
                            parent,
                            Arc::clone(a),
                            d,
                            axis_data.size,
                            None,
                            prov,
                        )?);
                    }
                }
                let num_outs = branches[0].out_avals().len();
                let mut batched_branches = Vec::with_capacity(branches.len());
                for b in &branches {
                    let (bb, _out_b) =
                        batching::batch_jaxpr(b, axis_data, &in_batched, &[true], prov).map_err(
                            |e| {
                                CoreIrError::Source(SourceError::new(
                                    SourceErrorClass::RuntimeError,
                                    e.to_string(),
                                ))
                            },
                        )?;
                    batched_branches.push(bb);
                }
                let bp = make_params(vec![("branches", Arc::new(batched_branches))]);
                let o = bind_batch_primitive_with_parent(parent, &pref, &b_args, &bp, prov)?;
                Ok((o, vec![BatchDim::Axis(0); num_outs]))
            }),
        );
    }

    // -----------------------------------------------------------------------
    // while_p
    // -----------------------------------------------------------------------
    let while_loop = Primitive::new("while");
    while_loop.set_multiple_results(true);
    while_loop.def_impl(Arc::new(|args, params| {
        let cond_j = unbox_jaxpr_param(params, "cond_jaxpr")?;
        let body_j = unbox_jaxpr_param(params, "body_jaxpr")?;
        let cond_nconsts = unbox_usize_param_cf(params, "cond_nconsts")?;
        let body_nconsts = unbox_usize_param_cf(params, "body_nconsts")?;
        let cond_consts = &args[..cond_nconsts];
        let body_consts = &args[cond_nconsts..cond_nconsts + body_nconsts];
        let mut carry = args[cond_nconsts + body_nconsts..].to_vec();
        loop {
            let mut c_in = Vec::with_capacity(cond_consts.len() + carry.len());
            c_in.extend_from_slice(cond_consts);
            c_in.extend_from_slice(&carry);
            let c_out = eval_subjaxpr_host(&cond_j, &c_in)?;
            let cond_arr = core_to_array(&c_out[0])?;
            if !cond_arr.item_bool().map_err(CoreIrError::Source)? {
                break;
            }
            let mut b_in = Vec::with_capacity(body_consts.len() + carry.len());
            b_in.extend_from_slice(body_consts);
            b_in.extend_from_slice(&carry);
            carry = eval_subjaxpr_host(&body_j, &b_in)?;
        }
        Ok(Arc::new(JaxprTuple::new(carry)))
    }));
    while_loop.def_abstract_eval(Arc::new(|args, params| {
        let _ = extract_avals(args)?;
        let body_j = unbox_jaxpr_param(params, "body_jaxpr")?;
        let outs: Vec<CoreIrValue> = body_j
            .out_avals()
            .into_iter()
            .map(|a| Arc::new(a) as CoreIrValue)
            .collect();
        Ok(Arc::new(JaxprTuple::new(outs)))
    }));

    // -----------------------------------------------------------------------
    // scan_p
    // -----------------------------------------------------------------------
    let scan = Primitive::new("scan");
    scan.set_multiple_results(true);
    scan.def_impl(Arc::new(|args, params| {
        let body = unbox_jaxpr_param(params, "jaxpr")?;
        let num_consts = unbox_usize_param_cf(params, "num_consts")?;
        let num_carry = unbox_usize_param_cf(params, "num_carry")?;
        let length = unbox_usize_param_cf(params, "length")?;
        let reverse = unbox_bool_param_cf(params, "reverse")?;

        let scan_consts = &args[..num_consts];
        let mut carry = args[num_consts..num_consts + num_carry].to_vec();
        let xs = &args[num_consts + num_carry..];
        let body_out_avals = body.out_avals();
        let y_avals = &body_out_avals[num_carry..];
        let mut ys_per_step = Vec::with_capacity(length);
        for step in 0..length {
            let t = if reverse { length - 1 - step } else { step };
            let x_slice = slice_time_step(xs, t)?;
            let mut b_in = Vec::with_capacity(num_consts + num_carry + xs.len());
            b_in.extend_from_slice(scan_consts);
            b_in.extend_from_slice(&carry);
            b_in.extend(x_slice);
            let step_out = eval_subjaxpr_host(&body, &b_in)?;
            carry = step_out[..num_carry].to_vec();
            ys_per_step.push(step_out[num_carry..].to_vec());
        }
        let ys_stacked = stack_time_outputs(ys_per_step, y_avals, length, reverse)?;
        let mut full_out = Vec::with_capacity(num_carry + ys_stacked.len());
        full_out.extend(carry);
        full_out.extend(ys_stacked);
        Ok(Arc::new(JaxprTuple::new(full_out)))
    }));
    scan.def_abstract_eval(Arc::new(|args, params| {
        let avals = extract_avals(args)?;
        let body = unbox_jaxpr_param(params, "jaxpr")?;
        let num_carry = unbox_usize_param_cf(params, "num_carry")?;
        let length = unbox_usize_param_cf(params, "length")?;
        let _ = avals;
        let out_av = body.out_avals();
        let mut full = Vec::with_capacity(out_av.len());
        for a in &out_av[..num_carry] {
            full.push(Arc::new(a.clone()) as CoreIrValue);
        }
        for a in &out_av[num_carry..] {
            let sh = a.downcast_ref::<ShapedArray>().ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::TypeError,
                    "expected ShapedArray in scan output",
                ))
            })?;
            let mut stacked_sh = vec![length];
            stacked_sh.extend_from_slice(sh.shape());
            let stacked_av =
                AbstractValueRef::new(ShapedArray::new(stacked_sh, sh.dtype(), sh.weak_type()));
            full.push(Arc::new(stacked_av) as CoreIrValue);
        }
        Ok(Arc::new(JaxprTuple::new(full)))
    }));

    // scan JVP
    {
        let scan_j = scan.clone();
        register_jvp(
            &scan,
            Arc::new(move |parent, primals, tangents, params, prov| {
                let body = unbox_jaxpr_param(params, "jaxpr")?;
                let num_consts = unbox_usize_param_cf(params, "num_consts")?;
                let num_carry = unbox_usize_param_cf(params, "num_carry")?;
                let length = unbox_usize_param_cf(params, "length")?;
                let reverse = unbox_bool_param_cf(params, "reverse")?;
                let body_out_len = body.out_avals().len();
                let num_ys = body_out_len - num_carry;
                let num_xs = primals.len() - num_consts - num_carry;
                let nz_all = vec![true; primals.len()];
                let (jvp_body_raw, _) =
                    ad::jvp_jaxpr(&body, &nz_all, &[true], prov).map_err(|e| {
                        CoreIrError::Source(SourceError::new(
                            SourceErrorClass::RuntimeError,
                            e.to_string(),
                        ))
                    })?;

                // Reorder jvp_body inputs/outputs into canonical scan order:
                // [p_consts, d_consts, p_carry, d_carry, p_xs, d_xs] -> [p_carry, d_carry, p_ys, d_ys]
                let j_avals = jvp_body_raw.in_avals();
                let half = primals.len();
                let mut new_in_avals = Vec::with_capacity(j_avals.len());
                new_in_avals.extend_from_slice(&j_avals[..num_consts]);
                new_in_avals.extend_from_slice(&j_avals[half..half + num_consts]);
                new_in_avals.extend_from_slice(&j_avals[num_consts..num_consts + num_carry]);
                new_in_avals
                    .extend_from_slice(&j_avals[half + num_consts..half + num_consts + num_carry]);
                new_in_avals.extend_from_slice(&j_avals[num_consts + num_carry..half]);
                new_in_avals.extend_from_slice(&j_avals[half + num_consts + num_carry..]);

                let jb_c = jvp_body_raw.clone();
                let (jvp_body_ordered, _) = trace_fn_with_consts_to_jaxpr(
                    "scan_jvp_body",
                    &new_in_avals,
                    prov,
                    move |reordered| {
                        let p_c = &reordered[..num_consts];
                        let d_c = &reordered[num_consts..2 * num_consts];
                        let p_k = &reordered[2 * num_consts..2 * num_consts + num_carry];
                        let d_k =
                            &reordered[2 * num_consts + num_carry..2 * num_consts + 2 * num_carry];
                        let p_x = &reordered[2 * num_consts + 2 * num_carry
                            ..2 * num_consts + 2 * num_carry + num_xs];
                        let d_x = &reordered[2 * num_consts + 2 * num_carry + num_xs..];
                        let mut orig_in = Vec::with_capacity(reordered.len());
                        orig_in.extend_from_slice(p_c);
                        orig_in.extend_from_slice(p_k);
                        orig_in.extend_from_slice(p_x);
                        orig_in.extend_from_slice(d_c);
                        orig_in.extend_from_slice(d_k);
                        orig_in.extend_from_slice(d_x);
                        let jb_consts = jb_c.consts().read().expect("consts poisoned").clone();
                        let mut bridge = CfEvalBridge(prov);
                        let raw_outs = eval_jaxpr(&jb_c, &jb_consts, &orig_in, false, &mut bridge)
                            .map_err(|e| {
                                CoreIrError::Source(SourceError::new(
                                    SourceErrorClass::RuntimeError,
                                    e.to_string(),
                                ))
                            })?;
                        let mut ordered_outs = Vec::with_capacity(raw_outs.len());
                        ordered_outs.extend_from_slice(&raw_outs[..num_carry]);
                        ordered_outs
                            .extend_from_slice(&raw_outs[body_out_len..body_out_len + num_carry]);
                        ordered_outs.extend_from_slice(&raw_outs[num_carry..body_out_len]);
                        ordered_outs.extend_from_slice(&raw_outs[body_out_len + num_carry..]);
                        Ok(ordered_outs)
                    },
                )?;

                let mut s_args = Vec::with_capacity(2 * primals.len());
                let inst_t =
                    |p: &CoreIrValue, t: &CoreIrValue| -> Result<CoreIrValue, CoreIrError> {
                        if is_zero(t) {
                            ad_util::zeros_like_aval(&ad::typeof_core(prov, p)?, prov)
                        } else {
                            Ok(Arc::clone(t))
                        }
                    };
                s_args.extend_from_slice(&primals[..num_consts]);
                for (p, t) in primals[..num_consts]
                    .iter()
                    .zip(tangents[..num_consts].iter())
                {
                    s_args.push(inst_t(p, t)?);
                }
                s_args.extend_from_slice(&primals[num_consts..num_consts + num_carry]);
                for (p, t) in primals[num_consts..num_consts + num_carry]
                    .iter()
                    .zip(tangents[num_consts..num_consts + num_carry].iter())
                {
                    s_args.push(inst_t(p, t)?);
                }
                s_args.extend_from_slice(&primals[num_consts + num_carry..]);
                for (p, t) in primals[num_consts + num_carry..]
                    .iter()
                    .zip(tangents[num_consts + num_carry..].iter())
                {
                    s_args.push(inst_t(p, t)?);
                }

                let sp = make_params(vec![
                    ("jaxpr", Arc::new(jvp_body_ordered)),
                    ("num_consts", Arc::new(2 * num_consts)),
                    ("num_carry", Arc::new(2 * num_carry)),
                    ("length", Arc::new(length)),
                    ("reverse", Arc::new(reverse)),
                ]);
                let packed = bind_primitive_with_parent(
                    parent,
                    &PrimitiveRef::from(&scan_j),
                    &s_args,
                    &sp,
                    prov,
                )?;
                let items = unpack_multi(packed);
                let mut out_p = Vec::with_capacity(body_out_len);
                let mut out_t = Vec::with_capacity(body_out_len);
                out_p.extend_from_slice(&items[..num_carry]);
                out_t.extend_from_slice(&items[num_carry..2 * num_carry]);
                out_p.extend_from_slice(&items[2 * num_carry..2 * num_carry + num_ys]);
                out_t.extend_from_slice(&items[2 * num_carry + num_ys..]);
                Ok((
                    Arc::new(JaxprTuple::new(out_p)) as CoreIrValue,
                    Arc::new(JaxprTuple::new(out_t)) as CoreIrValue,
                ))
            }),
        );
    }

    // scan linearize + transpose for grad(scan) / jit(grad(scan))
    {
        let scan_lin = scan.clone();
        register_linearize(
            &scan,
            Arc::new(move |parent, _is_vjp, nonzeros, primals, params, prov| {
                let body = unbox_jaxpr_param(params, "jaxpr")?;
                let num_consts = unbox_usize_param_cf(params, "num_consts")?;
                let num_carry = unbox_usize_param_cf(params, "num_carry")?;
                let length = unbox_usize_param_cf(params, "length")?;
                let reverse = unbox_bool_param_cf(params, "reverse")?;
                let body_out_len = body.out_avals().len();
                let num_ys = body_out_len - num_carry;

                let body_nz = vec![true; nonzeros.len()];
                let lin = ad::linearize_jaxpr(&body, &body_nz, &[true], &[false], false, prov)
                    .map_err(|e| {
                        CoreIrError::Source(SourceError::new(
                            SourceErrorClass::RuntimeError,
                            e.to_string(),
                        ))
                    })?;

                let fwd_params = make_params(vec![
                    ("jaxpr", Arc::new(lin.fwd_jaxpr.clone())),
                    ("num_consts", Arc::new(num_consts)),
                    ("num_carry", Arc::new(num_carry)),
                    ("length", Arc::new(length)),
                    ("reverse", Arc::new(reverse)),
                ]);
                let fwd_packed = bind_primitive_with_parent(
                    parent,
                    &PrimitiveRef::from(&scan_lin),
                    primals,
                    &fwd_params,
                    prov,
                )?;
                let fwd_items = unpack_multi(fwd_packed);
                let out_primals = fwd_items[..body_out_len].to_vec();
                let step_residuals = fwd_items[body_out_len..].to_vec();
                let res_len = step_residuals.len();

                // Reorder tangent_jaxpr inputs:
                // step_residuals come in `xs` (time-indexed!), while carry and consts come in order:
                // scan inputs = [d_consts..., d_carry..., step_res..., d_xs...]
                let tan_in_avals = lin.tangent_jaxpr.in_avals();
                let d_in_offset = res_len;
                let mut scan_tan_in_avals = Vec::with_capacity(tan_in_avals.len());
                scan_tan_in_avals.extend_from_slice(
                    &tan_in_avals[d_in_offset..d_in_offset + num_consts + num_carry],
                );
                scan_tan_in_avals.extend_from_slice(&tan_in_avals[..res_len]);
                scan_tan_in_avals
                    .extend_from_slice(&tan_in_avals[d_in_offset + num_consts + num_carry..]);

                let tan_j_c = lin.tangent_jaxpr.clone();
                let (tan_scan_body, _) = trace_fn_with_consts_to_jaxpr(
                    "scan_tangent_body",
                    &scan_tan_in_avals,
                    prov,
                    move |args_in| {
                        // args_in = [d_consts, d_carry, step_res_t, d_x_t]
                        let split_cc = num_consts + num_carry;
                        let mut raw_in = Vec::with_capacity(args_in.len());
                        raw_in.extend_from_slice(&args_in[split_cc..split_cc + res_len]);
                        raw_in.extend_from_slice(&args_in[..split_cc]);
                        raw_in.extend_from_slice(&args_in[split_cc + res_len..]);
                        let tc = tan_j_c.consts().read().expect("consts poisoned").clone();
                        let mut bridge = CfEvalBridge(prov);
                        eval_jaxpr(&tan_j_c, &tc, &raw_in, false, &mut bridge).map_err(|e| {
                            CoreIrError::Source(SourceError::new(
                                SourceErrorClass::RuntimeError,
                                e.to_string(),
                            ))
                        })
                    },
                )?;

                let scan_t_ref = scan_lin.clone();
                let _ = num_ys;
                let linearized: ad::LinearizedFn =
                    Box::new(move |t_parent, res, _sres, ts, t_prov| {
                        // Notice `res` = step_residuals (time-indexed along axis 0, reverse-flipped only if rev=true? No:
                        // scan returned ys/res ALREADY in ascending 0..T time order!).
                        let mut scan_args = Vec::with_capacity(res.len() + ts.len());
                        scan_args.extend_from_slice(&ts[..num_consts + num_carry]);
                        scan_args.extend_from_slice(res);
                        scan_args.extend_from_slice(&ts[num_consts + num_carry..]);
                        let tp = make_params(vec![
                            ("jaxpr", Arc::new(tan_scan_body.clone())),
                            ("num_consts", Arc::new(num_consts)),
                            ("num_carry", Arc::new(num_carry)),
                            ("length", Arc::new(length)),
                            ("reverse", Arc::new(reverse)),
                        ]);
                        bind_primitive_with_parent(
                            t_parent,
                            &PrimitiveRef::from(&scan_t_ref),
                            &scan_args,
                            &tp,
                            t_prov,
                        )
                    });
                Ok(LinearizeRuleOutput {
                    primal_out: Arc::new(JaxprTuple::new(out_primals)),
                    tangent_nzs_out: vec![true; body_out_len],
                    residuals: step_residuals,
                    structured_res: None,
                    linearized,
                })
            }),
        );

        // scan transpose: runs backward_pass per step via reverse-time scan_p
        let scan_tr = scan.clone();
        register_transpose(
            &scan,
            Arc::new(move |ct_in, args, params, prov| {
                let body = unbox_jaxpr_param(params, "jaxpr")?;
                let num_consts = unbox_usize_param_cf(params, "num_consts")?;
                let num_carry = unbox_usize_param_cf(params, "num_carry")?;
                let length = unbox_usize_param_cf(params, "length")?;
                let reverse = unbox_bool_param_cf(params, "reverse")?;

                let body_in_avals = body.in_avals();
                let body_out_avals = body.out_avals();
                let num_xs = body_in_avals.len() - num_consts - num_carry;
                let num_ys = body_out_avals.len() - num_carry;

                let ct_items = unpack_multi(ct_in);
                let ct_carry_init: Vec<CoreIrValue> = ct_items[..num_carry]
                    .iter()
                    .zip(body_out_avals[..num_carry].iter())
                    .map(|(c, av)| {
                        if is_zero(c) {
                            ad_util::zeros_like_aval(av, prov)
                        } else {
                            Ok(Arc::clone(c))
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let ct_ys: Vec<CoreIrValue> = ct_items[num_carry..]
                    .iter()
                    .zip(body_out_avals[num_carry..].iter())
                    .map(|(c, av)| {
                        if is_zero(c) {
                            let sh = av.downcast_ref::<ShapedArray>().unwrap();
                            let mut st = vec![length];
                            st.extend_from_slice(sh.shape());
                            ad_util::zeros_like_aval(
                                &AbstractValueRef::new(ShapedArray::new(
                                    st,
                                    sh.dtype(),
                                    sh.weak_type(),
                                )),
                                prov,
                            )
                        } else {
                            Ok(Arc::clone(c))
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()?;

                // Identify which inputs among args = [consts, carry, known_xs_or_res..., undef_xs...]
                let num_body_known_prefix = body_in_avals.len() - num_carry - num_xs;
                let _ = num_body_known_prefix;
                // In scan_tangent_body from linearize above: args has [d_consts(num_consts), d_carry(num_carry), step_res(res_len), d_xs(num_xs_orig)]
                // Wait: tangent_body input len is body.in_avals().len(). Specifically the known residuals + undefs match `args`.
                let mut known_const_idx = Vec::new();
                let mut undef_const_idx = Vec::new();
                for i in 0..num_consts {
                    if is_undefined_primal(&args[i]) {
                        undef_const_idx.push(i);
                    } else {
                        known_const_idx.push(i);
                    }
                }
                let known_res_and_xs_len = args.len() - num_consts - num_carry;
                let mut known_scan_idx = Vec::new();
                let mut undef_scan_idx = Vec::new();
                for i in (num_consts + num_carry)..args.len() {
                    if is_undefined_primal(&args[i]) {
                        undef_scan_idx.push(i);
                    } else {
                        known_scan_idx.push(i);
                    }
                }

                // Reverse body input avals:
                // [known_consts..., ct_carry..., ct_ys_step..., known_res_step...]
                // Reverse body outputs:
                // [ct_carry_prev..., undef_const_ct_contrib..., undef_x_ct...]
                let known_const_avals: Vec<AbstractValueRef> = known_const_idx
                    .iter()
                    .map(|&i| ad_aval_ref(&args[i], prov))
                    .collect::<Result<Vec<_>, _>>()?;
                let ct_carry_avals: Vec<AbstractValueRef> = body_out_avals[..num_carry].to_vec();
                let ct_y_step_avals: Vec<AbstractValueRef> = body_out_avals[num_carry..].to_vec();
                let known_scan_step_avals: Vec<AbstractValueRef> = known_scan_idx
                    .iter()
                    .map(|&i| -> Result<AbstractValueRef, CoreIrError> {
                        let full = ad_aval_ref(&args[i], prov)?;
                        let sh = full.downcast_ref::<ShapedArray>().unwrap();
                        Ok(AbstractValueRef::new(ShapedArray::new(
                            sh.shape()[1..].to_vec(),
                            sh.dtype(),
                            sh.weak_type(),
                        )))
                    })
                    .collect::<Result<Vec<_>, _>>()?;

                // Wait: what if `undef_const_idx` is non-empty? Accumulate per-step const cotangents via reduce_sum over scanned time output!
                let mut rev_in_avals = Vec::new();
                rev_in_avals.extend(known_const_avals.clone());
                rev_in_avals.extend(ct_carry_avals.clone());
                rev_in_avals.extend(known_scan_step_avals);
                rev_in_avals.extend(ct_y_step_avals);

                let body_c = body.clone();
                let undef_const_avals: Vec<AbstractValueRef> = undef_const_idx
                    .iter()
                    .map(|&i| ad_aval_ref(&args[i], prov))
                    .collect::<Result<Vec<_>, _>>()?;
                let undef_scan_step_avals: Vec<AbstractValueRef> = undef_scan_idx
                    .iter()
                    .map(|&i| -> Result<AbstractValueRef, CoreIrError> {
                        let full = ad_aval_ref(&args[i], prov)?;
                        let sh = full.downcast_ref::<ShapedArray>().unwrap();
                        Ok(AbstractValueRef::new(ShapedArray::new(
                            sh.shape()[1..].to_vec(),
                            sh.dtype(),
                            sh.weak_type(),
                        )))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let carry_in_avals: Vec<AbstractValueRef> = (0..num_carry)
                    .map(|i| ad_aval_ref(&args[num_consts + i], prov))
                    .collect::<Result<Vec<_>, _>>()?;

                let kc_idx_c = known_const_idx.clone();
                let uc_idx_c = undef_const_idx.clone();
                let ks_idx_c = known_scan_idx.clone();
                let us_idx_c = undef_scan_idx.clone();
                let uc_av_c = undef_const_avals.clone();
                let us_av_c = undef_scan_step_avals.clone();
                let carry_av_c = carry_in_avals.clone();
                let known_const_len = known_const_idx.len();
                let known_scan_len = known_scan_idx.len();
                let args_len = args.len();
                let _ = (known_res_and_xs_len, num_ys, num_xs);

                let (rev_body, _) = trace_fn_with_consts_to_jaxpr(
                    "scan_transpose_body",
                    &rev_in_avals,
                    prov,
                    move |rb_args| {
                        let kc_vals = &rb_args[..known_const_len];
                        let ct_carry = &rb_args[known_const_len..known_const_len + num_carry];
                        let ks_vals = &rb_args[known_const_len + num_carry
                            ..known_const_len + num_carry + known_scan_len];
                        let ct_y_vals = &rb_args[known_const_len + num_carry + known_scan_len..];

                        let mut primals_step: Vec<Option<CoreIrValue>> = vec![None; args_len];
                        for (pos, &i) in kc_idx_c.iter().enumerate() {
                            primals_step[i] = Some(Arc::clone(&kc_vals[pos]));
                        }
                        for (pos, &i) in uc_idx_c.iter().enumerate() {
                            primals_step[i] =
                                Some(Arc::new(ad::UndefinedPrimal::new(uc_av_c[pos].clone())));
                        }
                        for i in 0..num_carry {
                            primals_step[num_consts + i] =
                                Some(Arc::new(ad::UndefinedPrimal::new(carry_av_c[i].clone())));
                        }
                        for (pos, &i) in ks_idx_c.iter().enumerate() {
                            primals_step[i] = Some(Arc::clone(&ks_vals[pos]));
                        }
                        for (pos, &i) in us_idx_c.iter().enumerate() {
                            primals_step[i] =
                                Some(Arc::new(ad::UndefinedPrimal::new(us_av_c[pos].clone())));
                        }
                        let unwrapped_primals: Vec<CoreIrValue> =
                            primals_step.into_iter().map(Option::unwrap).collect();
                        let mut ct_step = Vec::with_capacity(ct_carry.len() + ct_y_vals.len());
                        ct_step.extend_from_slice(ct_carry);
                        ct_step.extend_from_slice(ct_y_vals);

                        let body_consts = body_c.consts().read().expect("consts poisoned").clone();
                        let (cts_step, _) = ad::backward_pass(
                            &body_c,
                            false,
                            &body_consts,
                            &unwrapped_primals,
                            &ct_step,
                            prov,
                        )
                        .map_err(|e| {
                            CoreIrError::Source(SourceError::new(
                                SourceErrorClass::RuntimeError,
                                e.to_string(),
                            ))
                        })?;

                        let mut outs =
                            Vec::with_capacity(num_carry + uc_idx_c.len() + us_idx_c.len());
                        for i in 0..num_carry {
                            let c = &cts_step[num_consts + i];
                            outs.push(if is_zero(c) {
                                ad_util::zeros_like_aval(&carry_av_c[i], prov)?
                            } else {
                                Arc::clone(c)
                            });
                        }
                        for (pos, &i) in uc_idx_c.iter().enumerate() {
                            let c = &cts_step[i];
                            outs.push(if is_zero(c) {
                                ad_util::zeros_like_aval(&uc_av_c[pos], prov)?
                            } else {
                                Arc::clone(c)
                            });
                        }
                        for (pos, &i) in us_idx_c.iter().enumerate() {
                            let c = &cts_step[i];
                            outs.push(if is_zero(c) {
                                ad_util::zeros_like_aval(&us_av_c[pos], prov)?
                            } else {
                                Arc::clone(c)
                            });
                        }
                        Ok(outs)
                    },
                )?;

                let mut rev_call_args = Vec::new();
                for &i in &known_const_idx {
                    rev_call_args.push(Arc::clone(&args[i]));
                }
                rev_call_args.extend(ct_carry_init);
                for &i in &known_scan_idx {
                    rev_call_args.push(Arc::clone(&args[i]));
                }
                rev_call_args.extend(ct_ys);

                let p = ad::detect_innermost_trace(&rev_call_args);
                let rp = make_params(vec![
                    ("jaxpr", Arc::new(rev_body)),
                    ("num_consts", Arc::new(known_const_idx.len())),
                    ("num_carry", Arc::new(num_carry)),
                    ("length", Arc::new(length)),
                    ("reverse", Arc::new(!reverse)),
                ]);
                let packed = bind_primitive_with_parent(
                    p.as_ref(),
                    &PrimitiveRef::from(&scan_tr),
                    &rev_call_args,
                    &rp,
                    prov,
                )?;
                let out_items = unpack_multi(packed);
                let mut res_cts = vec![None; args.len()];
                for i in 0..num_carry {
                    res_cts[num_consts + i] = Some(Arc::clone(&out_items[i]));
                }
                let mut offset = num_carry;
                for &i in &undef_const_idx {
                    let summed = super::lax::lax_reduce_axis0(
                        p.as_ref(),
                        Arc::clone(&out_items[offset]),
                        prov,
                    )?;
                    res_cts[i] = Some(summed);
                    offset += 1;
                }
                for &i in &undef_scan_idx {
                    res_cts[i] = Some(Arc::clone(&out_items[offset]));
                    offset += 1;
                }
                Ok(res_cts)
            }),
        );
    }

    // scan Batching
    {
        let scan_b = scan.clone();
        register_fancy_batcher(
            &scan,
            Arc::new(move |parent, axis_data, args, dims, params, prov| {
                let body = unbox_jaxpr_param(params, "jaxpr")?;
                let num_consts = unbox_usize_param_cf(params, "num_consts")?;
                let num_carry = unbox_usize_param_cf(params, "num_carry")?;
                let length = unbox_usize_param_cf(params, "length")?;
                let reverse = unbox_bool_param_cf(params, "reverse")?;
                let num_body_out = body.out_avals().len();
                let num_ys = num_body_out - num_carry;
                let pref = PrimitiveRef::from(&scan_b);

                if dims.iter().all(BatchDim::is_not_mapped) {
                    let o = bind_batch_primitive_with_parent(parent, &pref, args, params, prov)?;
                    return Ok((o, vec![BatchDim::NotMapped; num_body_out]));
                }

                let mut aligned_args = Vec::with_capacity(args.len());
                let mut in_batched = Vec::with_capacity(args.len());
                for (pos, (a, d)) in args.iter().zip(dims.iter()).enumerate() {
                    if let Some(ax) = d.as_axis() {
                        in_batched.push(true);
                        if pos < num_consts + num_carry {
                            aligned_args.push(bdim_at_front(
                                parent,
                                Arc::clone(a),
                                d,
                                axis_data.size,
                                None,
                                prov,
                            )?);
                        } else {
                            // xs have time on dim 0; put batch dim at axis 1 (`[T, B, ...]`) so step slice along 0 gives `[B, ...]`
                            let moved = if ax == 1 {
                                Arc::clone(a)
                            } else {
                                prov.moveaxis(parent, Arc::clone(a), ax, 1)?
                            };
                            aligned_args.push(moved);
                        }
                    } else {
                        in_batched.push(false);
                        aligned_args.push(Arc::clone(a));
                    }
                }
                let (batched_body, _) =
                    batching::batch_jaxpr(&body, axis_data, &in_batched, &[true], prov).map_err(
                        |e| {
                            CoreIrError::Source(SourceError::new(
                                SourceErrorClass::RuntimeError,
                                e.to_string(),
                            ))
                        },
                    )?;
                let bp = make_params(vec![
                    ("jaxpr", Arc::new(batched_body)),
                    ("num_consts", Arc::new(num_consts)),
                    ("num_carry", Arc::new(num_carry)),
                    ("length", Arc::new(length)),
                    ("reverse", Arc::new(reverse)),
                ]);
                let o = bind_batch_primitive_with_parent(parent, &pref, &aligned_args, &bp, prov)?;
                let mut out_dims = Vec::with_capacity(num_body_out);
                out_dims.extend(std::iter::repeat_n(BatchDim::Axis(0), num_carry));
                out_dims.extend(std::iter::repeat_n(BatchDim::Axis(1), num_ys));
                Ok((o, out_dims))
            }),
        );
    }

    ControlFlowPrims {
        cond,
        while_loop,
        scan,
    }
});

pub fn cond_p() -> &'static Primitive {
    &CONTROL_FLOW_PRIMS.cond
}
pub fn while_p() -> &'static Primitive {
    &CONTROL_FLOW_PRIMS.while_loop
}
pub fn scan_p() -> &'static Primitive {
    &CONTROL_FLOW_PRIMS.scan
}

/// Source `jax.lax.cond`: evaluate `true_fun(operands)` if `pred` else `false_fun(operands)`.
pub fn cond(
    pred: &CoreIrValue,
    true_fun: TraceFn,
    false_fun: TraceFn,
    operands: &[CoreIrValue],
) -> Result<Vec<CoreIrValue>, SourceError> {
    switch(pred, &[false_fun, true_fun], operands)
}

/// Source `jax.lax.switch`: evaluate `branches[clamp(index)](operands)`.
pub fn switch(
    index: &CoreIrValue,
    branches: &[TraceFn],
    operands: &[CoreIrValue],
) -> Result<Vec<CoreIrValue>, SourceError> {
    if branches.is_empty() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            "switch requires at least one branch",
        ));
    }
    let prov = default_array_provider();
    let op_avals: Vec<AbstractValueRef> = operands
        .iter()
        .map(|o| {
            ad::typeof_core(prov.as_ref(), o)
                .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut raw_branches = Vec::with_capacity(branches.len());
    let mut branch_consts = Vec::with_capacity(branches.len());
    for (i, bfn) in branches.iter().enumerate() {
        let b_avals = op_avals.clone();
        let dbg = DebugInfo::new(
            format!("branch_{i}"),
            "switch:1".to_owned(),
            None,
            ResultPaths::Unknown,
        );
        let wrapped = wrap_init(
            format!("branch_{i}"),
            Arc::new({
                let f = Arc::clone(bfn);
                move |a, _kw| Ok(Arc::new(JaxprTuple::new(f(a)?)) as CoreIrValue)
            }),
            None,
            dbg,
        );
        let (j, _, cs) = trace_to_jaxpr_dynamic(
            &wrapped,
            &b_avals,
            None,
            false,
            false,
            prov.as_ref(),
            prov.as_ref(),
        )
        .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))?;
        raw_branches.push(j);
        branch_consts.push(cs);
    }

    // Lift any closed-over constants into common operands passed to every branch
    let total_consts: usize = branch_consts.iter().map(Vec::len).sum();
    let mut all_const_vals = Vec::with_capacity(total_consts);
    let mut const_offsets = Vec::with_capacity(branches.len());
    for cs in &branch_consts {
        const_offsets.push((all_const_vals.len(), cs.len()));
        all_const_vals.extend(cs.iter().cloned());
    }
    let all_const_avals: Vec<AbstractValueRef> = all_const_vals
        .iter()
        .map(|c| {
            ad::typeof_core(prov.as_ref(), c)
                .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut shared_in_avals = all_const_avals.clone();
    shared_in_avals.extend(op_avals);

    let mut jaxprs = Vec::with_capacity(branches.len());
    for (i, j) in raw_branches.into_iter().enumerate() {
        let (off, cnt) = const_offsets[i];
        let jc = j.clone();
        let (norm_j, _) = trace_closed_subjaxpr(
            &format!("switch_b{i}"),
            &shared_in_avals,
            Arc::new(move |inner| {
                let local_c = &inner[off..off + cnt];
                let local_o = &inner[total_consts..];
                let prov = default_array_provider();
                let mut bridge = CfEvalBridge(prov.as_ref());
                let res = eval_jaxpr(&jc, local_c, local_o, false, &mut bridge)
                    .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))?;
                Ok(res)
            }),
        )?;
        jaxprs.push(norm_j);
    }

    let mut call_args = Vec::with_capacity(1 + all_const_vals.len() + operands.len());
    call_args.push(Arc::clone(index));
    call_args.extend(all_const_vals);
    call_args.extend_from_slice(operands);
    cf_bind_multi(
        cond_p(),
        &call_args,
        make_params(vec![("branches", Arc::new(jaxprs))]),
    )
}

/// Source `jax.lax.while_loop`: repeatedly execute `body_fun` while `cond_fun` returns `true`.
pub fn while_loop(
    cond_fun: TraceFn,
    body_fun: TraceFn,
    init_val: &[CoreIrValue],
) -> Result<Vec<CoreIrValue>, SourceError> {
    let prov = default_array_provider();
    let carry_avals: Vec<AbstractValueRef> = init_val
        .iter()
        .map(|v| {
            ad::typeof_core(prov.as_ref(), v)
                .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let (cond_j, cond_consts) = trace_closed_subjaxpr("while_cond", &carry_avals, cond_fun)?;
    let (body_j, body_consts) = trace_closed_subjaxpr("while_body", &carry_avals, body_fun)?;

    let mut call_args = Vec::with_capacity(cond_consts.len() + body_consts.len() + init_val.len());
    call_args.extend_from_slice(&cond_consts);
    call_args.extend_from_slice(&body_consts);
    call_args.extend_from_slice(init_val);
    cf_bind_multi(
        while_p(),
        &call_args,
        make_params(vec![
            ("cond_jaxpr", Arc::new(cond_j)),
            ("body_jaxpr", Arc::new(body_j)),
            ("cond_nconsts", Arc::new(cond_consts.len())),
            ("body_nconsts", Arc::new(body_consts.len())),
        ]),
    )
}

/// Source `jax.lax.fori_loop`: iterate `body_fun(i, val)` from `lower` to `upper`.
pub fn fori_loop(
    lower: i64,
    upper: i64,
    body_fun: Arc<
        dyn Fn(&CoreIrValue, &[CoreIrValue]) -> Result<Vec<CoreIrValue>, SourceError> + Send + Sync,
    >,
    init_val: &[CoreIrValue],
) -> Result<Vec<CoreIrValue>, SourceError> {
    let i_init = array_val(Array::from_scalar_i64(lower));
    let u_lim = array_val(Array::from_scalar_i64(upper));
    let one = array_val(Array::from_scalar_i64(1));
    let mut full_init = Vec::with_capacity(1 + init_val.len());
    full_init.push(i_init);
    full_init.extend_from_slice(init_val);
    let cond_fn: TraceFn = Arc::new(move |state| {
        let lt_v = super::lax::lt(&state[0], &u_lim)?;
        Ok(vec![lt_v])
    });
    let body_fn: TraceFn = Arc::new(move |state| {
        let next_i = super::lax::add(&state[0], &one)?;
        let next_val = body_fun(&state[0], &state[1..])?;
        let mut next_state = Vec::with_capacity(1 + next_val.len());
        next_state.push(next_i);
        next_state.extend(next_val);
        Ok(next_state)
    });
    let res = while_loop(cond_fn, body_fn, &full_init)?;
    Ok(res[1..].to_vec())
}

/// Source `jax.lax.scan`: scan `f(carry, x_t) -> (new_carry, y_t)` over axis `0` of `xs`.
pub fn scan(
    f: Arc<
        dyn Fn(
                &[CoreIrValue],
                &[CoreIrValue],
            ) -> Result<(Vec<CoreIrValue>, Vec<CoreIrValue>), SourceError>
            + Send
            + Sync,
    >,
    init: &[CoreIrValue],
    xs: &[CoreIrValue],
    length: Option<usize>,
    reverse: bool,
) -> Result<(Vec<CoreIrValue>, Vec<CoreIrValue>), SourceError> {
    let prov = default_array_provider();
    let carry_avals: Vec<AbstractValueRef> = init
        .iter()
        .map(|v| {
            ad::typeof_core(prov.as_ref(), v)
                .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let x_full_avals: Vec<AbstractValueRef> = xs
        .iter()
        .map(|v| {
            ad::typeof_core(prov.as_ref(), v)
                .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let inferred_len = length
        .or_else(|| {
            x_full_avals.first().and_then(|a| {
                a.downcast_ref::<ShapedArray>()
                    .and_then(|s| s.shape().first().copied())
            })
        })
        .ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::ValueError,
                "scan requires non-empty xs or explicit `length`",
            )
        })?;

    let x_step_avals: Vec<AbstractValueRef> = x_full_avals
        .iter()
        .map(|a| {
            let s = a.downcast_ref::<ShapedArray>().unwrap();
            AbstractValueRef::new(ShapedArray::new(
                s.shape()[1..].to_vec(),
                s.dtype(),
                s.weak_type(),
            ))
        })
        .collect();

    let mut body_in_avals = carry_avals.clone();
    body_in_avals.extend(x_step_avals);
    let num_carry = init.len();

    let (body_jaxpr, scan_consts) = trace_closed_subjaxpr(
        "scan_body",
        &body_in_avals,
        Arc::new(move |args| {
            let (nc, ny) = f(&args[..num_carry], &args[num_carry..])?;
            let mut out = Vec::with_capacity(nc.len() + ny.len());
            out.extend(nc);
            out.extend(ny);
            Ok(out)
        }),
    )?;

    let mut call_args = Vec::with_capacity(scan_consts.len() + num_carry + xs.len());
    call_args.extend_from_slice(&scan_consts);
    call_args.extend_from_slice(init);
    call_args.extend_from_slice(xs);

    let all_out = cf_bind_multi(
        scan_p(),
        &call_args,
        make_params(vec![
            ("jaxpr", Arc::new(body_jaxpr)),
            ("num_consts", Arc::new(scan_consts.len())),
            ("num_carry", Arc::new(num_carry)),
            ("length", Arc::new(inferred_len)),
            ("reverse", Arc::new(reverse)),
        ]),
    )?;
    let _ = IndexMap::<String, CoreIrValue>::new();
    Ok((all_out[..num_carry].to_vec(), all_out[num_carry..].to_vec()))
}
