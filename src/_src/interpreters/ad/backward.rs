use super::*;

/// Accumulator-based reverse-mode evaluator matching `ad.backward_pass3`.
#[allow(clippy::too_many_lines)]
pub fn backward_pass3(
    jaxpr: &Jaxpr,
    _transform_stack: bool,
    consts: &[CoreIrValue],
    primals_in: &[CoreIrValue],
    cotangents_in: &[CoreIrValue],
    provider: &dyn AdProvider,
) -> Result<IndexMap<String, CoreIrValue>, JaxprError> {
    ensure_ad_builtin_rules();
    if cotangents_in.iter().all(is_zero) && jaxpr.effects().is_empty() {
        return Ok(IndexMap::new());
    }

    let mut env: HashMap<usize, CoreIrValue> = HashMap::new();
    let constvars = jaxpr
        .constvars()
        .read()
        .expect("Jaxpr constvars lock poisoned")
        .clone();
    let invars = jaxpr
        .invars()
        .read()
        .expect("Jaxpr invars lock poisoned")
        .clone();
    for (v, val) in constvars
        .iter()
        .chain(invars.iter())
        .zip(consts.iter().chain(primals_in.iter()))
    {
        if !v.is_drop_var() {
            env.insert(v.allocation_id(), Arc::clone(val));
        }
    }

    let read =
        |atom: &Atom, env: &HashMap<usize, CoreIrValue>| -> Result<CoreIrValue, JaxprError> {
            match atom {
                Atom::Literal(lit) => Ok(lit.val()),
                Atom::Var(v) => env
                    .get(&v.allocation_id())
                    .cloned()
                    .ok_or_else(|| JaxprError::Core(CoreIrError::KeyError { key: v.clone() })),
            }
        };

    let mut lin_eqns: Vec<JaxprEqn> = Vec::new();
    let eqns = jaxpr
        .eqns()
        .read()
        .expect("Jaxpr eqns lock poisoned")
        .clone();
    for eqn in eqns {
        let eqn_invars = eqn
            .invars()
            .read()
            .expect("JaxprEqn invars lock poisoned")
            .clone();
        let eqn_outvars = eqn
            .outvars()
            .read()
            .expect("JaxprEqn outvars lock poisoned")
            .clone();
        let prim = eqn.primitive();

        if prim.ref_primitive() {
            let v = &eqn_outvars[0];
            lin_eqns.push(eqn);
            let acc = GradAccum::reference(v.aval().to_ct_aval().map_err(JaxprError::Core)?, None);
            if !v.is_drop_var() {
                env.insert(v.allocation_id(), Arc::new(acc));
            }
        } else {
            let mut in_vals = Vec::with_capacity(eqn_invars.len());
            let mut any_accum = is_vjp_node(&prim);
            for atom in &eqn_invars {
                let val = read(atom, &env)?;
                if (&*val as &dyn Any).downcast_ref::<GradAccum>().is_some() {
                    any_accum = true;
                }
                in_vals.push(val);
            }
            if any_accum {
                for v in &eqn_outvars {
                    let ct_aval = v.aval().to_ct_aval().map_err(JaxprError::Core)?;
                    let acc = GradAccum::val(ct_aval, None, provider).map_err(JaxprError::Core)?;
                    if !v.is_drop_var() {
                        env.insert(v.allocation_id(), Arc::new(acc));
                    }
                }
                lin_eqns.push(eqn);
            } else {
                let bind_params = prim
                    .as_primitive()
                    .map(|p| p.get_bind_params(eqn.params()))
                    .unwrap_or_else(|| eqn.params());
                let raw_out = provider
                    .eval_primitive(&prim, &in_vals, &bind_params)
                    .map_err(JaxprError::Core)?;
                let outs = if prim.multiple_results() {
                    unpack_multi_values(&raw_out).map_err(JaxprError::Core)?
                } else {
                    vec![raw_out]
                };
                for (v, ans) in eqn_outvars.iter().zip(outs) {
                    if !v.is_drop_var() {
                        env.entry(v.allocation_id()).or_insert(ans);
                    }
                }
            }
        }
    }

    let outvars = jaxpr
        .outvars()
        .read()
        .expect("Jaxpr outvars lock poisoned")
        .clone();
    for (atom, ct) in outvars.iter().zip(cotangents_in.iter()) {
        let val = read(atom, &env)?;
        if let Some(acc) = (&*val as &dyn Any).downcast_ref::<GradAccum>() {
            acc.accum(Some(Arc::clone(ct)), provider)
                .map_err(JaxprError::Core)?;
        }
    }

    let mut logs = IndexMap::new();
    for eqn in lin_eqns.into_iter().rev() {
        let prim = eqn.primitive();
        let eqn_invars = eqn
            .invars()
            .read()
            .expect("JaxprEqn invars lock poisoned")
            .clone();
        let eqn_outvars = eqn
            .outvars()
            .read()
            .expect("JaxprEqn outvars lock poisoned")
            .clone();

        if prim.ref_primitive() {
            let out_acc_val = env.remove(&eqn_outvars[0].allocation_id()).ok_or_else(|| {
                JaxprError::Core(CoreIrError::KeyError {
                    key: eqn_outvars[0].clone(),
                })
            })?;
            let ct = (&*out_acc_val as &dyn Any)
                .downcast_ref::<GradAccum>()
                .ok_or_else(|| JaxprError::Assertion {
                    message: "expected GradAccum in ref backward pass".to_owned(),
                })?
                .freeze(provider)
                .map_err(JaxprError::Core)?;
            if !eqn_invars.is_empty() {
                let in_val = read(&eqn_invars[0], &env)?;
                if let Some(acc) = (&*in_val as &dyn Any).downcast_ref::<GradAccum>() {
                    acc.accum(Some(ct), provider).map_err(JaxprError::Core)?;
                }
            }
            continue;
        }

        let mut cts_in = Vec::with_capacity(eqn_outvars.len());
        for v in &eqn_outvars {
            let val = if v.is_drop_var() {
                Arc::new(Zero::new(v.aval().to_ct_aval().map_err(JaxprError::Core)?)) as CoreIrValue
            } else {
                let acc_val = env
                    .remove(&v.allocation_id())
                    .ok_or_else(|| JaxprError::Core(CoreIrError::KeyError { key: v.clone() }))?;
                (&*acc_val as &dyn Any)
                    .downcast_ref::<GradAccum>()
                    .ok_or_else(|| JaxprError::Assertion {
                        message: "expected GradAccum in backward pass".to_owned(),
                    })?
                    .freeze(provider)
                    .map_err(JaxprError::Core)?
            };
            cts_in.push(val);
        }
        let all_zero = cts_in.iter().all(is_zero);
        let ct_in = pack_multi_values(prim.multiple_results(), cts_in);

        if all_zero && get_fancy_transpose(&prim).is_none() {
            continue;
        }

        let mut primals = Vec::with_capacity(eqn_invars.len());
        for atom in &eqn_invars {
            primals.push(read(atom, &env)?);
        }
        let params = eqn.params();

        if let Some(fancy_rule) = get_fancy_transpose(&prim) {
            let eqn_logs =
                fancy_rule(ct_in, &primals, &params, provider).map_err(JaxprError::Core)?;
            merge_rule_logs(&mut logs, eqn_logs, &prim).map_err(JaxprError::Core)?;
        } else {
            let rule = get_primitive_transpose(&prim).map_err(JaxprError::Core)?;
            let up_primals: Vec<CoreIrValue> = primals
                .iter()
                .map(|x| {
                    if let Some(acc) = (&**x as &dyn Any).downcast_ref::<GradAccum>() {
                        Arc::new(UndefinedPrimal::new(acc.aval())) as CoreIrValue
                    } else {
                        Arc::clone(x)
                    }
                })
                .collect();
            let cts_out = rule(ct_in, &up_primals, &params, provider).map_err(JaxprError::Core)?;
            for (x, ct_opt) in primals.iter().zip(cts_out) {
                if let Some(acc) = (&**x as &dyn Any).downcast_ref::<GradAccum>() {
                    acc.accum(ct_opt, provider).map_err(JaxprError::Core)?;
                }
            }
        }
    }

    Ok(logs)
}

/// Compatibility reverse-mode pass converting `UndefinedPrimal`s into `ValAccum`s.
pub fn backward_pass(
    jaxpr: &Jaxpr,
    transform_stack: bool,
    consts: &[CoreIrValue],
    primals_in: &[CoreIrValue],
    cts_in: &[CoreIrValue],
    provider: &dyn AdProvider,
) -> Result<(Vec<CoreIrValue>, IndexMap<String, CoreIrValue>), JaxprError> {
    let mut wrapped_primals = Vec::with_capacity(primals_in.len());
    let mut is_accum = Vec::with_capacity(primals_in.len());
    for x in primals_in {
        if let Some(up) = (&**x as &dyn Any).downcast_ref::<UndefinedPrimal>() {
            let acc = GradAccum::val(up.aval.clone(), None, provider).map_err(JaxprError::Core)?;
            wrapped_primals.push(Arc::new(acc) as CoreIrValue);
            is_accum.push(true);
        } else {
            wrapped_primals.push(Arc::clone(x));
            is_accum.push(false);
        }
    }

    let logs = backward_pass3(
        jaxpr,
        transform_stack,
        consts,
        &wrapped_primals,
        cts_in,
        provider,
    )?;

    let mut cts_out = Vec::with_capacity(wrapped_primals.len());
    for (x, was_acc) in wrapped_primals.into_iter().zip(is_accum) {
        if was_acc {
            let acc = (&*x as &dyn Any)
                .downcast_ref::<GradAccum>()
                .expect("was_acc guarantees GradAccum");
            cts_out.push(acc.freeze(provider).map_err(JaxprError::Core)?);
        } else {
            cts_out.push(p2cz_core(&x, provider).map_err(JaxprError::Core)?);
        }
    }
    Ok((cts_out, logs))
}

pub fn call_transpose(
    call_jaxpr: &Jaxpr,
    args: &[CoreIrValue],
    ct: &[CoreIrValue],
    provider: &dyn AdProvider,
) -> Result<Vec<CoreIrValue>, JaxprError> {
    let consts = call_jaxpr
        .consts()
        .read()
        .expect("Jaxpr consts lock poisoned")
        .clone();
    let (cts_out, _) = backward_pass(call_jaxpr, false, &consts, args, ct, provider)?;
    Ok(cts_out)
}

// ---------------------------------------------------------------------------
// High-Level AD Transformations (`jvp`, `jvp_jaxpr`, `linearize_jaxpr`, `rearrange_binders`)
// ---------------------------------------------------------------------------

pub(super) struct ParentDispatchEvalProvider<'a> {
    pub(super) ad_provider: &'a dyn AdProvider,
    pub(super) parent_trace: Option<&'a CoreIrValue>,
}

impl JaxprEvalProvider for ParentDispatchEvalProvider<'_> {
    fn enable_checks(&self) -> bool {
        self.ad_provider.enable_checks()
    }

    fn current_name_stack(&self) -> NameStack {
        self.ad_provider.current_name_stack()
    }

    fn bind_primitive(
        &mut self,
        eqn: &JaxprEqn,
        args: &[CoreIrValue],
        bind_params: JaxprParams,
        _source_info: &SourceInfo,
    ) -> Result<EvalOutput, CoreIrError> {
        let prim = eqn.primitive();
        let out = bind_primitive_with_parent(
            self.parent_trace,
            &prim,
            args,
            &bind_params,
            self.ad_provider,
        )?;
        if prim.multiple_results() {
            Ok(EvalOutput::Multiple(unpack_multi_values(&out)?))
        } else {
            Ok(EvalOutput::Single(out))
        }
    }
}

/// Evaluate `fun` forward-mode tangent propagation with `JVPTrace`.
#[allow(clippy::type_complexity)]
pub fn jvp<F>(
    fun: F,
    parent_trace: Option<&CoreIrValue>,
    primals: &[CoreIrValue],
    tangents: &[CoreIrValue],
    instantiate: &[bool],
    provider: &dyn AdProvider,
) -> Result<(Vec<CoreIrValue>, Vec<CoreIrValue>), CoreIrError>
where
    F: FnOnce(&TraceRef<JVPTrace>, &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
{
    ensure_ad_builtin_rules();
    let tag = TraceTag::new();
    let trace = JVPTrace::new(parent_trace.cloned(), tag);

    let mut norm_tangents = Vec::with_capacity(tangents.len());
    for t in tangents {
        if !is_zero(t) && provider.is_float0(&typeof_core(provider, t)?) {
            norm_tangents.push(p2tz_core(t, provider)?);
        } else {
            norm_tangents.push(Arc::clone(t));
        }
    }

    let mut in_tracers = Vec::with_capacity(primals.len());
    for (p, t) in primals.iter().zip(norm_tangents) {
        in_tracers.push(maybe_jvp_tracer(&trace, Arc::clone(p), t, provider)?);
    }

    let ans = fun(&trace, &in_tracers)?;
    let owner = trace.owner();
    let mut out_primals = Vec::with_capacity(ans.len());
    let mut out_tangents = Vec::with_capacity(ans.len());
    for val in &ans {
        let (p, t) = owner.to_primal_tangent_pair(val, provider)?;
        out_primals.push(p);
        out_tangents.push(t);
    }

    if instantiate.len() == 1 && out_tangents.len() != 1 {
        let flag = instantiate[0];
        for t in &mut out_tangents {
            if flag {
                *t = instantiate_zeros(Arc::clone(t), provider)?;
            }
        }
    } else {
        for (t, &inst) in out_tangents.iter_mut().zip(instantiate.iter()) {
            if inst {
                *t = instantiate_zeros(Arc::clone(t), provider)?;
            }
        }
    }

    Ok((out_primals, out_tangents))
}

/// Flattened outputs of the callable traced by [`linearize`].
///
/// Tree structure is handled by the caller; `aux` is populated only when
/// `has_aux` is requested.
pub struct LinearizeCallOutput {
    pub outputs: Vec<CoreIrValue>,
    pub aux: Vec<CoreIrValue>,
}

/// Result of [`linearize`], mirroring `ad.linearize`'s return tuple.
///
/// `jaxpr` is the open tangent jaxpr whose leading invars bind `consts`
/// (as in upstream `_lift_linearized`, which calls `eval_jaxpr(jaxpr, consts,
/// *tangents, *sres)`).
pub struct LinearizeResult {
    pub out_primals: Vec<CoreIrValue>,
    pub out_zeros: Vec<bool>,
    pub jaxpr: Jaxpr,
    pub consts: Vec<CoreIrValue>,
    pub structured_residuals: Vec<CoreIrValue>,
    pub auxs: Vec<CoreIrValue>,
}

/// Primal-linearize a callable at `primals`, translating `ad.linearize`.
///
/// Traces `traceable` with a `LinearizeTrace` over a dynamic tangent trace,
/// returning the primal outputs, per-output zero flags, the tangent jaxpr and
/// its consts, the structured residuals captured by ambient effects, and any
/// flattened aux outputs.
pub fn linearize<F>(
    traceable: F,
    parent_trace: Option<&CoreIrValue>,
    primals: &[CoreIrValue],
    has_aux: bool,
    is_vjp: bool,
    in_nzs: Option<&[bool]>,
    provider: &dyn AdProvider,
) -> Result<LinearizeResult, JaxprError>
where
    F: FnOnce(
        &TraceRef<LinearizeTrace>,
        &[CoreIrValue],
    ) -> Result<LinearizeCallOutput, CoreIrError>,
{
    ensure_ad_builtin_rules();
    let nzs: Vec<bool> = match in_nzs {
        None => vec![true; primals.len()],
        Some(flags) if flags.len() == primals.len() => flags.to_vec(),
        Some(flags) => {
            return Err(JaxprError::Core(CoreIrError::Source(SourceError::new(
                SourceErrorClass::AssertionError,
                format!(
                    "linearize in_nzs length {} does not match {} primals",
                    flags.len(),
                    primals.len()
                ),
            ))));
        }
    };
    let src = provider.current_source_info();
    let dbg = DebugInfo::new("linearize", "<linearize>", None, ResultPaths::Unknown);
    let tangent_trace =
        DynamicJaxprTrace::new(Some(dbg.clone().with_unknown_names()), None, false, true);
    let lin_trace = LinearizeTrace::new(parent_trace.cloned(), tangent_trace.clone(), is_vjp);

    let mut tracers = Vec::with_capacity(primals.len());
    for (p, nz) in primals.iter().zip(nzs.iter()) {
        let mut tangent = if *nz {
            let tangent_aval = typeof_core(provider, p)
                .map_err(JaxprError::Core)?
                .to_tangent_aval()
                .map_err(JaxprError::Core)?;
            Arc::new(partial_eval::dynamic_new_arg(
                &tangent_trace,
                tangent_aval,
                src.clone(),
            )) as CoreIrValue
        } else {
            p2tz_core(p, provider).map_err(JaxprError::Core)?
        };
        if *nz {
            let tangent_aval = typeof_core(provider, &tangent).map_err(JaxprError::Core)?;
            if is_zero(&tangent) || provider.is_float0(&tangent_aval) {
                tangent = p2tz_core(p, provider).map_err(JaxprError::Core)?;
            }
        }
        let tracer = LinearizeTracer::new(&lin_trace, Arc::clone(p), tangent, provider)
            .map_err(JaxprError::Core)?;
        tracers.push(tracer.full_lower());
    }

    let call = traceable(&lin_trace, &tracers).map_err(JaxprError::Core)?;
    if !has_aux && !call.aux.is_empty() {
        return Err(JaxprError::Core(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "linearize callable returned aux output but has_aux is false",
        ))));
    }

    let owner = lin_trace.owner();
    let mut out_primals = Vec::with_capacity(call.outputs.len());
    let mut out_tangents = Vec::with_capacity(call.outputs.len());
    for val in &call.outputs {
        let (p, t) = owner
            .to_primal_tangent_pair(val, provider)
            .map_err(JaxprError::Core)?;
        out_primals.push(p);
        out_tangents.push(t);
    }
    let structured_residuals = owner.structured_residuals();

    let out_zeros: Vec<bool> = out_tangents.iter().map(is_zero).collect();
    let mut nz_tangent_tracers = Vec::new();
    for (t, zero) in out_tangents.iter().zip(out_zeros.iter()) {
        if !*zero {
            nz_tangent_tracers.push(
                partial_eval::dynamic_to_jaxpr_tracer(
                    &tangent_trace,
                    DynamicJaxprValue::Known(Arc::clone(t)),
                    src.clone(),
                    provider,
                )
                .map_err(JaxprError::Core)?,
            );
        }
    }

    let (tangent_jaxpr_raw, tangent_consts_raw) =
        tangent_trace
            .owner()
            .to_jaxpr(&nz_tangent_tracers, dbg.with_unknown_names(), provider)?;
    tangent_trace.owner().invalidate();
    let (jaxpr, consts) = dce_consts(&tangent_jaxpr_raw, &tangent_consts_raw, provider)?;

    Ok(LinearizeResult {
        out_primals,
        out_zeros,
        jaxpr,
        consts,
        structured_residuals,
        auxs: call
            .aux
            .iter()
            .map(|aux| strip_tracer(lin_trace.owner().tag(), aux))
            .collect(),
    })
}

fn jaxpr_error_to_core(error: JaxprError) -> CoreIrError {
    match error {
        JaxprError::Core(error) => error,
        JaxprError::Source(error) => CoreIrError::Source(error),
        other => CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            other.to_string(),
        )),
    }
}

/// Source `jvp_subtrace_2`: JVP over flat primals/tangents with an explicit
/// trace tag, returning flattened primal and tangent outputs.
pub fn jvp_subtrace_2<F>(
    f: F,
    parent_trace: Option<&CoreIrValue>,
    tag: TraceTag,
    primals: &[CoreIrValue],
    tangents: &[CoreIrValue],
    provider: &dyn AdProvider,
) -> Result<(Vec<CoreIrValue>, Vec<CoreIrValue>), CoreIrError>
where
    F: FnOnce(&TraceRef<JVPTrace>, &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
{
    if primals.len() != tangents.len() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "jvp_subtrace_2 primals and tangents must have equal length",
        )));
    }
    let trace = JVPTrace::new(parent_trace.cloned(), tag);
    let mut in_tracers = Vec::with_capacity(primals.len());
    for (primal, tangent) in primals.iter().zip(tangents.iter()) {
        in_tracers.push(maybe_jvp_tracer(
            &trace,
            Arc::clone(primal),
            Arc::clone(tangent),
            provider,
        )?);
    }
    let ans = f(&trace, &in_tracers)?;
    let owner = trace.owner();
    let mut out_primals = Vec::with_capacity(ans.len());
    let mut out_tangents = Vec::with_capacity(ans.len());
    for value in &ans {
        let (primal, tangent) = owner.to_primal_tangent_pair(value, provider)?;
        out_primals.push(primal);
        out_tangents.push(tangent);
    }
    Ok((out_primals, out_tangents))
}

/// Output of [`linearize_subtrace_2`].
pub struct LinearizeSubtrace2Result {
    pub out_primals: Vec<CoreIrValue>,
    pub ures: Vec<CoreIrValue>,
    pub sres: Vec<CoreIrValue>,
    pub fwd_out_avals: Vec<AbstractValueRef>,
    pub out_nonzeros: Vec<bool>,
    pub jaxpr: Jaxpr,
    pub env: Vec<CoreIrValue>,
    pub in_fwd: Vec<Option<usize>>,
    pub out_fwd: Vec<Option<usize>>,
}

/// Source `linearize_subtrace_2`: linearize flat primals with an explicit trace
/// tag, returning residuals, the tangent jaxpr and forwarding metadata.
#[allow(clippy::too_many_arguments)]
pub fn linearize_subtrace_2<F>(
    f: F,
    is_vjp: bool,
    tag: TraceTag,
    nzs_in: &[bool],
    debug_info: DebugInfo,
    parent_trace: Option<&CoreIrValue>,
    primals: &[CoreIrValue],
    provider: &dyn AdProvider,
) -> Result<LinearizeSubtrace2Result, CoreIrError>
where
    F: FnOnce(&TraceRef<LinearizeTrace>, &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
{
    if primals.len() != nzs_in.len() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "linearize_subtrace_2 nzs_in length does not match primals",
        )));
    }
    let src = provider.current_source_info();
    let tangent_trace =
        DynamicJaxprTrace::new_with_tag(Some(debug_info.clone()), None, false, true, tag.clone());
    let lin_trace = LinearizeTrace::new(parent_trace.cloned(), tangent_trace.clone(), is_vjp);
    let mut tracers = Vec::with_capacity(primals.len());
    for (primal, nonzero) in primals.iter().zip(nzs_in.iter()) {
        if *nonzero {
            let tangent_aval = typeof_core(provider, primal)?.to_tangent_aval()?;
            let tangent: CoreIrValue = Arc::new(partial_eval::dynamic_new_arg(
                &tangent_trace,
                tangent_aval,
                src.clone(),
            ));
            tracers.push(
                LinearizeTracer::new(&lin_trace, Arc::clone(primal), tangent, provider)?
                    .full_lower(),
            );
        } else {
            tracers.push(Arc::clone(primal));
        }
    }
    let ans = f(&lin_trace, &tracers)?;
    let owner = lin_trace.owner();
    let mut out_primals = Vec::with_capacity(ans.len());
    let mut out_tangents = Vec::with_capacity(ans.len());
    for value in &ans {
        let (primal, tangent) = owner.to_primal_tangent_pair(value, provider)?;
        out_primals.push(primal);
        out_tangents.push(tangent);
    }
    let sres = owner.structured_residuals();
    let out_nonzeros: Vec<bool> = out_tangents.iter().map(|t| !is_zero(t)).collect();

    let mut out_tracers = Vec::new();
    for (tangent, nonzero) in out_tangents.iter().zip(out_nonzeros.iter()) {
        if *nonzero {
            out_tracers.push(partial_eval::dynamic_to_jaxpr_tracer(
                &tangent_trace,
                DynamicJaxprValue::Known(Arc::clone(tangent)),
                src.clone(),
                provider,
            )?);
        }
    }
    let (jaxpr_raw, consts) = tangent_trace
        .owner()
        .to_jaxpr(&out_tracers, debug_info.with_unknown_names(), provider)
        .map_err(jaxpr_error_to_core)?;
    tangent_trace.owner().invalidate();
    let which_env: Vec<bool> = consts
        .iter()
        .map(|constant| {
            constant
                .downcast_ref::<partial_eval::DynamicJaxprTracer>()
                .is_some_and(|tracer| tracer.trace().owner().tag().same_identity(&tag))
        })
        .collect();
    let jaxpr = partial_eval::move_envvars(provider, &jaxpr_raw, &which_env)
        .map_err(jaxpr_error_to_core)?;
    let (ures_all, env) = util::partition_list(&which_env, &consts).map_err(|error| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            error.to_string(),
        ))
    })?;

    let mut primal_ids: HashMap<usize, usize> = HashMap::new();
    for (index, primal) in primals.iter().enumerate() {
        primal_ids.insert(core_val_identity(primal), index);
    }
    let in_fwd: Vec<Option<usize>> = ures_all
        .iter()
        .map(|residual| primal_ids.get(&core_val_identity(residual)).copied())
        .collect();
    let mut out_ids: HashMap<usize, usize> = HashMap::new();
    for (index, primal) in out_primals.iter().enumerate() {
        out_ids.insert(core_val_identity(primal), index);
    }
    let out_fwd: Vec<Option<usize>> = ures_all
        .iter()
        .map(|residual| out_ids.get(&core_val_identity(residual)).copied())
        .collect();
    let ures: Vec<CoreIrValue> = ures_all
        .iter()
        .zip(in_fwd.iter().zip(out_fwd.iter()))
        .filter_map(|(residual, (in_f, out_f))| {
            (in_f.is_none() && out_f.is_none()).then_some(Arc::clone(residual))
        })
        .collect();

    let mut fwd_out_avals = Vec::new();
    for primal in &out_primals {
        fwd_out_avals.push(typeof_core(provider, primal)?);
    }
    for residual in &ures {
        fwd_out_avals.push(typeof_core(provider, residual)?);
    }
    let mut sres_leaves = Vec::new();
    for residual in &sres {
        for leaf in tree_util::tree_leaves(residual, None).map_err(CoreIrError::Source)? {
            fwd_out_avals.push(typeof_core(provider, &leaf)?);
            sres_leaves.push(leaf);
        }
    }

    Ok(LinearizeSubtrace2Result {
        out_primals,
        ures,
        sres: sres_leaves,
        fwd_out_avals,
        out_nonzeros,
        jaxpr,
        env,
        in_fwd,
        out_fwd,
    })
}

/// Source `ad.identity`: returns its argument unchanged.
pub fn identity(x: CoreIrValue) -> CoreIrValue {
    x
}

/// Source `_strip_tracer`: replace linearize tracers from `tag` with their
/// primal inside auxiliary outputs.
pub fn strip_tracer(tag: &TraceTag, x: &CoreIrValue) -> CoreIrValue {
    if let Some(tracer) = (&**x as &dyn Any).downcast_ref::<LinearizeTracer>()
        && tracer.trace.owner().tag().same_identity(tag)
    {
        return Arc::clone(&tracer.primal);
    }
    Arc::clone(x)
}

/// `custom_lin`'s implementation: forward-mode autodiff through a
/// `custom_vjp` function is a `TypeError`.
pub fn raise_custom_vjp_error_on_jvp() -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::TypeError,
        "can't apply forward-mode autodiff (jvp) to a custom_vjp function.",
    ))
}

/// Trace forward-mode JVP of `jaxpr` into a closed JVP `Jaxpr`, returning
/// `(jvp_jaxpr, out_nonzeros)`.
pub fn jvp_jaxpr(
    jaxpr: &Jaxpr,
    nonzeros: &[bool],
    instantiate: &[bool],
    provider: &dyn AdProvider,
) -> Result<(Jaxpr, Vec<bool>), JaxprError> {
    ensure_ad_builtin_rules();
    let in_avals = jaxpr.in_avals();
    let consts = jaxpr
        .consts()
        .read()
        .expect("Jaxpr consts lock poisoned")
        .clone();
    let src = provider.current_source_info();
    let dbg = jaxpr.debug_info().with_unknown_names();
    let dyn_trace = DynamicJaxprTrace::new(Some(dbg.clone()), None, false, false);
    let dyn_trace_val: CoreIrValue = Arc::new(dyn_trace.clone());

    let primal_in_tracers: Vec<CoreIrValue> = in_avals
        .iter()
        .map(|a| {
            Arc::new(partial_eval::dynamic_new_arg(
                &dyn_trace,
                a.clone(),
                src.clone(),
            )) as CoreIrValue
        })
        .collect();

    let mut tangent_in_tracers = Vec::new();
    let mut full_tangent_args = Vec::with_capacity(in_avals.len());
    for (aval, &nz) in in_avals.iter().zip(nonzeros.iter()) {
        let t_aval = aval.to_tangent_aval().map_err(JaxprError::Core)?;
        if nz {
            let t = Arc::new(partial_eval::dynamic_new_arg(
                &dyn_trace,
                t_aval,
                src.clone(),
            )) as CoreIrValue;
            tangent_in_tracers.push(Arc::clone(&t));
            full_tangent_args.push(t);
        } else {
            full_tangent_args.push(Arc::new(Zero::new(t_aval)));
        }
    }

    let inst_flags: Vec<bool> = if instantiate.len() == 1 && jaxpr.out_avals().len() != 1 {
        vec![instantiate[0]; jaxpr.out_avals().len()]
    } else {
        instantiate.to_vec()
    };

    let (out_primals, out_tangents) = jvp(
        |jvp_trace, jvp_in_tracers| {
            let jvp_trace_val: CoreIrValue = Arc::new(jvp_trace.clone());
            let mut eval_prov = ParentDispatchEvalProvider {
                ad_provider: provider,
                parent_trace: Some(&jvp_trace_val),
            };
            core::eval_jaxpr(jaxpr, &consts, jvp_in_tracers, true, &mut eval_prov).map_err(|e| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::RuntimeError,
                    e.to_string(),
                ))
            })
        },
        Some(&dyn_trace_val),
        &primal_in_tracers,
        &full_tangent_args,
        &inst_flags,
        provider,
    )
    .map_err(JaxprError::Core)?;

    let mut out_nonzeros = Vec::with_capacity(out_tangents.len());
    let mut all_out_tracers = Vec::with_capacity(out_primals.len() + out_tangents.len());
    for p in out_primals {
        all_out_tracers.push(
            partial_eval::dynamic_to_jaxpr_tracer(
                &dyn_trace,
                DynamicJaxprValue::Known(p),
                src.clone(),
                provider,
            )
            .map_err(JaxprError::Core)?,
        );
    }
    for t in out_tangents {
        if is_zero(&t) {
            out_nonzeros.push(false);
        } else {
            out_nonzeros.push(true);
            all_out_tracers.push(
                partial_eval::dynamic_to_jaxpr_tracer(
                    &dyn_trace,
                    DynamicJaxprValue::Known(t),
                    src.clone(),
                    provider,
                )
                .map_err(JaxprError::Core)?,
            );
        }
    }

    let (jvp_jaxpr_raw, jvp_consts) =
        dyn_trace
            .owner()
            .to_jaxpr(&all_out_tracers, dbg, provider)?;
    dyn_trace.owner().invalidate();
    let jvp_jaxpr_closed = jvp_jaxpr_raw.with_consts(jvp_consts)?;
    if provider.enable_checks() {
        provider
            .check_jaxpr(&jvp_jaxpr_closed)
            .map_err(JaxprError::Source)?;
    }
    Ok((jvp_jaxpr_closed, out_nonzeros))
}

/// Output of [`linearize_jaxpr`].
#[derive(Clone)]
pub struct LinearizeJaxprResult {
    pub fwd_jaxpr: Jaxpr,
    pub fwd_out_avals: Vec<AbstractValueRef>,
    pub out_nonzeros: Vec<bool>,
    pub fwds: Vec<Option<usize>>,
    pub tangent_jaxpr: Jaxpr,
}

/// Linearize `jaxpr` into `(fwd_jaxpr, fwd_out_avals, nzs_out, fwds, tangent_jaxpr)`.
pub fn linearize_jaxpr(
    jaxpr: &Jaxpr,
    nonzeros: &[bool],
    instantiate: &[bool],
    allow_fwds: &[bool],
    is_vjp: bool,
    provider: &dyn AdProvider,
) -> Result<LinearizeJaxprResult, JaxprError> {
    ensure_ad_builtin_rules();
    let dbg = (*jaxpr.debug_info()).clone();
    if provider.enable_checks() {
        dbg.try_assert_arg_names(nonzeros.len())
            .map_err(source_err_to_jaxpr)?;
    }
    let fwd_trace = DynamicJaxprTrace::new(Some(dbg.clone()), None, false, false);
    let tangent_trace = DynamicJaxprTrace::new(Some(dbg.clone()), None, false, true);
    let fwd_trace_val: CoreIrValue = Arc::new(fwd_trace.clone());
    let lin_trace = LinearizeTrace::new(Some(fwd_trace_val), tangent_trace.clone(), is_vjp);
    let src = provider.current_source_info();

    let in_avals = jaxpr.in_avals();
    let mut in_primals = Vec::with_capacity(in_avals.len());
    let mut lin_tracers = Vec::with_capacity(in_avals.len());
    for (aval, &nz) in in_avals.iter().zip(nonzeros.iter()) {
        let primal_t = partial_eval::dynamic_new_arg(&fwd_trace, aval.clone(), src.clone());
        let primal: CoreIrValue = Arc::new(primal_t);
        let tangent_aval = aval.to_tangent_aval().map_err(JaxprError::Core)?;
        let tangent: CoreIrValue = if nz {
            Arc::new(partial_eval::dynamic_new_arg(
                &tangent_trace,
                tangent_aval,
                src.clone(),
            ))
        } else {
            Arc::new(Zero::new(tangent_aval))
        };
        in_primals.push(Arc::clone(&primal));
        let lt = LinearizeTracer::new(&lin_trace, primal, tangent, provider)
            .map_err(JaxprError::Core)?;
        lin_tracers.push(Arc::new(lt) as CoreIrValue);
    }

    let consts = jaxpr
        .consts()
        .read()
        .expect("Jaxpr consts lock poisoned")
        .clone();
    let lin_trace_val: CoreIrValue = Arc::new(lin_trace.clone());
    let ans = {
        let mut eval_prov = ParentDispatchEvalProvider {
            ad_provider: provider,
            parent_trace: Some(&lin_trace_val),
        };
        core::eval_jaxpr(jaxpr, &consts, &lin_tracers, true, &mut eval_prov)?
    };

    let owner = lin_trace.owner();
    let inst_flags: Vec<bool> = if instantiate.len() == 1 && ans.len() != 1 {
        vec![instantiate[0]; ans.len()]
    } else {
        instantiate.to_vec()
    };
    let mut out_primals = Vec::with_capacity(ans.len());
    let mut out_tangents = Vec::with_capacity(ans.len());
    for (val, &inst) in ans.iter().zip(inst_flags.iter()) {
        let (p, t) = owner
            .to_primal_tangent_pair(val, provider)
            .map_err(JaxprError::Core)?;
        let t = if inst {
            instantiate_zeros(t, provider).map_err(JaxprError::Core)?
        } else {
            t
        };
        out_primals.push(p);
        out_tangents.push(t);
    }
    let structured_residuals = owner.structured_residuals();

    let nzs_out: Vec<bool> = out_tangents.iter().map(|t| !is_zero(t)).collect();
    let mut nz_tangent_tracers = Vec::new();
    for (t, &nz) in out_tangents.iter().zip(nzs_out.iter()) {
        if nz {
            nz_tangent_tracers.push(
                partial_eval::dynamic_to_jaxpr_tracer(
                    &tangent_trace,
                    DynamicJaxprValue::Known(Arc::clone(t)),
                    src.clone(),
                    provider,
                )
                .map_err(JaxprError::Core)?,
            );
        }
    }

    let (tangent_jaxpr_raw, tangent_consts_raw) =
        tangent_trace
            .owner()
            .to_jaxpr(&nz_tangent_tracers, dbg.with_unknown_names(), provider)?;
    tangent_trace.owner().invalidate();
    let (tangent_jaxpr_dce, tangent_consts) =
        dce_consts(&tangent_jaxpr_raw, &tangent_consts_raw, provider)?;
    let tangent_jaxpr = partial_eval::convert_constvars_jaxpr(&tangent_jaxpr_dce)?;

    let mut id_map: HashMap<usize, usize> = HashMap::new();
    let allow_flags: Vec<bool> = if allow_fwds.len() == 1 && (consts.len() + in_primals.len()) != 1
    {
        vec![allow_fwds[0]; consts.len() + in_primals.len()]
    } else {
        allow_fwds.to_vec()
    };
    for (i, (x, &allowed)) in consts
        .iter()
        .chain(in_primals.iter())
        .zip(allow_flags.iter())
        .enumerate()
    {
        if allowed {
            id_map.insert(core_val_identity(x), i);
        }
    }
    let fwds: Vec<Option<usize>> = tangent_consts
        .iter()
        .map(|c| id_map.get(&core_val_identity(c)).copied())
        .collect();
    let kept_tangent_consts: Vec<CoreIrValue> = tangent_consts
        .into_iter()
        .zip(fwds.iter())
        .filter_map(|(c, f)| f.is_none().then_some(c))
        .collect();

    let mut all_fwd_raw = Vec::new();
    all_fwd_raw.extend(out_primals);
    all_fwd_raw.extend(kept_tangent_consts);
    for sres in &structured_residuals {
        let leaves = tree_util::tree_leaves(sres, None).map_err(JaxprError::Source)?;
        all_fwd_raw.extend(leaves);
    }

    let mut all_fwd_tracers = Vec::with_capacity(all_fwd_raw.len());
    let mut fwd_out_avals = Vec::with_capacity(all_fwd_raw.len());
    for val in &all_fwd_raw {
        fwd_out_avals.push(typeof_core(provider, val).map_err(JaxprError::Core)?);
        all_fwd_tracers.push(
            partial_eval::dynamic_to_jaxpr_tracer(
                &fwd_trace,
                DynamicJaxprValue::Known(Arc::clone(val)),
                src.clone(),
                provider,
            )
            .map_err(JaxprError::Core)?,
        );
    }

    let (fwd_jaxpr_raw, fwd_consts_raw) =
        fwd_trace
            .owner()
            .to_jaxpr(&all_fwd_tracers, dbg.with_unknown_names(), provider)?;
    fwd_trace.owner().invalidate();
    let (fwd_jaxpr_dce, fwd_consts) = dce_consts(&fwd_jaxpr_raw, &fwd_consts_raw, provider)?;
    let fwd_jaxpr = fwd_jaxpr_dce.with_consts(fwd_consts)?;

    Ok(LinearizeJaxprResult {
        fwd_jaxpr,
        fwd_out_avals,
        out_nonzeros: nzs_out,
        fwds,
        tangent_jaxpr,
    })
}

fn core_val_identity(v: &CoreIrValue) -> usize {
    if let Some(dt) = (&**v as &dyn Any).downcast_ref::<partial_eval::DynamicJaxprTracer>() {
        dt.allocation_id()
    } else {
        Arc::as_ptr(v) as *const () as usize
    }
}

/// Permute binders between `[primals..., tangents...]` and interleaved
/// per-group `[p_0..., t_0..., p_1..., t_1..., ...]` matching `ad.rearrange_binders`.
pub fn rearrange_binders(
    jaxpr: &Jaxpr,
    primals_in: &[usize],
    tangents_in: &[usize],
    primals_out: &[usize],
    tangents_out: &[usize],
    runtime: &dyn core::JaxprConstructionRuntime,
) -> Result<Jaxpr, JaxprError> {
    let old_invars = jaxpr
        .invars()
        .read()
        .expect("Jaxpr invars lock poisoned")
        .clone();
    let old_outvars = jaxpr
        .outvars()
        .read()
        .expect("Jaxpr outvars lock poisoned")
        .clone();
    let new_invars = perm_grouped(primals_in, tangents_in, &old_invars)?;
    let new_outvars = perm_grouped(primals_out, tangents_out, &old_outvars)?;

    let orig_dbg = jaxpr.debug_info();
    let new_arg_names = match orig_dbg.arg_names() {
        Some(names) => Some(perm_grouped(primals_in, tangents_in, names)?),
        None => None,
    };
    let new_result_paths = match orig_dbg.result_paths() {
        ResultPaths::Known(paths) => {
            ResultPaths::known(perm_grouped(primals_out, tangents_out, paths)?)
        }
        _ => ResultPaths::Unknown,
    };
    let new_dbg = orig_dbg.replace(DebugInfoReplacement {
        arg_names: Some(new_arg_names),
        result_paths: Some(new_result_paths),
        ..DebugInfoReplacement::default()
    });
    jaxpr.replace(
        runtime,
        JaxprReplacement {
            invars: Some(Some(new_invars)),
            outvars: Some(Some(new_outvars)),
            debug_info: Some(new_dbg),
            ..JaxprReplacement::default()
        },
    )
}

fn perm_grouped<T: Clone>(
    primal_counts: &[usize],
    tangent_counts: &[usize],
    lst: &[T],
) -> Result<Vec<T>, JaxprError> {
    if primal_counts.len() != tangent_counts.len() {
        return Err(JaxprError::Assertion {
            message: format!(
                "primal_counts len ({}) != tangent_counts len ({})",
                primal_counts.len(),
                tangent_counts.len()
            ),
        });
    }
    let n: usize = primal_counts.iter().sum();
    let t_total: usize = tangent_counts.iter().sum();
    if n + t_total != lst.len() {
        return Err(JaxprError::Assertion {
            message: format!(
                "rearrange_binders expected {} items, got {}",
                n + t_total,
                lst.len()
            ),
        });
    }
    let (primals, tangents) = lst.split_at(n);
    let mut out = Vec::with_capacity(lst.len());
    let mut p_off = 0;
    let mut t_off = 0;
    for (&pc, &tc) in primal_counts.iter().zip(tangent_counts.iter()) {
        out.extend_from_slice(&primals[p_off..p_off + pc]);
        out.extend_from_slice(&tangents[t_off..t_off + tc]);
        p_off += pc;
        t_off += tc;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// VJPNode & custom_lin_p
// ---------------------------------------------------------------------------

pub type CustomBwdFn = Arc<
    dyn Fn(
            &[CoreIrValue],
            &[CoreIrValue],
            &dyn AdProvider,
        )
            -> Result<(Vec<CoreIrValue>, Option<IndexMap<String, CoreIrValue>>), CoreIrError>
        + Send
        + Sync,
>;

#[derive(Clone)]
pub struct CustomLinBwd {
    pub func_name: String,
    pub callback: CustomBwdFn,
}

static VJP_NODES: LazyLock<RwLock<HashMap<usize, Primitive>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static VJP_NODE_ORIG: LazyLock<RwLock<HashMap<usize, Primitive>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

pub fn is_vjp_node(prim: &PrimitiveRef) -> bool {
    VJP_NODE_ORIG
        .read()
        .expect("vjp_node_orig lock poisoned")
        .contains_key(&prim.allocation_id())
}

/// Wrap `prim` into a cached `vjp_node[{prim}]` wrapper inheriting transpose
/// and DCE rules.
pub fn vjp_node(prim: &Primitive) -> Primitive {
    ensure_ad_builtin_rules();
    let key = prim.allocation_id();
    if let Some(existing) = VJP_NODES
        .read()
        .expect("vjp_nodes lock poisoned")
        .get(&key)
        .cloned()
    {
        return existing;
    }
    let node = Primitive::new(format!("vjp_node[{}]", prim.repr()));
    node.set_multiple_results(prim.multiple_results());
    let node_id = node.allocation_id();
    let fancy_rule = FANCY_TRANSPOSES
        .read()
        .expect("fancy_transposes lock poisoned")
        .get(&key)
        .cloned();
    if let Some(r) = fancy_rule {
        register_fancy_transpose(&node, r);
    }
    let transpose_rule = PRIMITIVE_TRANSPOSES
        .read()
        .expect("primitive_transposes lock poisoned")
        .get(&key)
        .cloned();
    if let Some(r) = transpose_rule {
        register_transpose(&node, r);
    }
    let old_node = {
        let mut map = VJP_NODES.write().expect("vjp_nodes lock poisoned");
        map.insert(key, node.clone())
    };
    let old_orig = {
        let mut map = VJP_NODE_ORIG.write().expect("vjp_node_orig lock poisoned");
        map.insert(node_id, prim.clone())
    };
    drop(old_node);
    drop(old_orig);
    node
}

static CUSTOM_LIN_P: LazyLock<Primitive> = LazyLock::new(|| {
    let prim = Primitive::new("custom_lin");
    prim.set_multiple_results(true);
    let impl_cb: PrimitiveCallback = Arc::new(|_, _| {
        Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "can't apply forward-mode autodiff (jvp) to a custom_vjp function.",
        )))
    });
    let abstract_cb: PrimitiveCallback = Arc::new(|_, params| {
        let map = params.read().expect("custom_lin params lock poisoned");
        map.get("out_avals").cloned().ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::KeyError,
                "custom_lin missing out_avals parameter",
            ))
        })
    });
    prim.def_impl(impl_cb);
    prim.def_abstract_eval(abstract_cb);
    prim
});

pub fn custom_lin_p() -> &'static Primitive {
    &CUSTOM_LIN_P
}

pub(super) fn custom_lin_transpose_fancy(
    cts_out_val: CoreIrValue,
    invals: &[CoreIrValue],
    params: &JaxprParams,
    provider: &dyn AdProvider,
) -> Result<Option<IndexMap<String, CoreIrValue>>, CoreIrError> {
    let (num_res, bwd, in_zeros) = {
        let map = params.read().expect("custom_lin params lock poisoned");
        let num_res = *map
            .get("num_res")
            .and_then(|v| (&**v as &dyn Any).downcast_ref::<usize>())
            .ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::KeyError,
                    "custom_lin missing num_res",
                ))
            })?;
        let bwd = map
            .get("bwd")
            .and_then(|v| (&**v as &dyn Any).downcast_ref::<CustomLinBwd>())
            .cloned()
            .ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::KeyError,
                    "custom_lin missing bwd",
                ))
            })?;
        let in_zeros = map
            .get("in_zeros")
            .and_then(|v| (&**v as &dyn Any).downcast_ref::<Vec<bool>>())
            .cloned()
            .ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::KeyError,
                    "custom_lin missing in_zeros",
                ))
            })?;
        (num_res, bwd, in_zeros)
    };

    let (res, accums) = invals.split_at(num_res);
    let cts_out: Vec<CoreIrValue> = unpack_multi_values(&cts_out_val)?
        .into_iter()
        .map(ad_util::replace_internal_symbolic_zeros)
        .collect();
    let (cts_in_raw, logs) = (bwd.callback)(res, &cts_out, provider)?;
    let cts_in: Vec<CoreIrValue> = cts_in_raw
        .into_iter()
        .map(ad_util::replace_rule_output_symbolic_zeros)
        .collect();
    let nz_cts_in: Vec<CoreIrValue> = cts_in
        .into_iter()
        .zip(in_zeros.iter().copied())
        .filter_map(|(ct, z)| (!z).then_some(ct))
        .collect();
    for (acc_val, ct) in accums.iter().zip(nz_cts_in) {
        if let Some(acc) = (&**acc_val as &dyn Any).downcast_ref::<GradAccum>() {
            acc.accum(Some(ct), provider)?;
        }
    }
    Ok(logs)
}
