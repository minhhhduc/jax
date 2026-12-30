use super::*;

// ---------------------------------------------------------------------------
// JVPTrace & JVPTracer
// ---------------------------------------------------------------------------

/// Forward-mode AD tracer carrying paired `(primal, tangent)` values.
#[derive(Clone)]
pub struct JVPTracer {
    trace: TraceRef<JVPTrace>,
    primal: CoreIrValue,
    tangent: CoreIrValue,
    pub(super) aval: AbstractValueRef,
}

impl JVPTracer {
    pub fn new(
        trace: &TraceRef<JVPTrace>,
        primal: CoreIrValue,
        tangent: CoreIrValue,
        provider: &dyn AdProvider,
    ) -> Result<Self, CoreIrError> {
        if provider.enable_checks() {
            primal_tangent_shapes_match(&primal, &tangent, provider)?;
        }
        let aval = typeof_core(provider, &primal)?;
        Ok(Self {
            trace: trace.clone(),
            primal,
            tangent,
            aval,
        })
    }

    pub fn trace(&self) -> &TraceRef<JVPTrace> {
        &self.trace
    }

    pub fn aval(&self) -> &AbstractValueRef {
        &self.aval
    }

    pub fn primal(&self) -> &CoreIrValue {
        &self.primal
    }

    pub fn tangent(&self) -> &CoreIrValue {
        &self.tangent
    }

    pub fn full_lower(&self) -> CoreIrValue {
        if is_zero(&self.tangent) {
            Arc::clone(&self.primal)
        } else {
            Arc::new(self.clone())
        }
    }

    pub fn short_repr(&self, provider: &dyn AdProvider) -> Result<String, CoreIrError> {
        let p_str = typeof_core(provider, &self.primal)?
            .str_short(false, false)
            .map_err(CoreIrError::Source)?;
        let t_str = typeof_core(provider, &self.tangent)?
            .str_short(false, false)
            .map_err(CoreIrError::Source)?;
        Ok(format!("JVPTracer(primal={p_str}, tangent={t_str})"))
    }
}

fn primal_tangent_shapes_match(
    primal: &CoreIrValue,
    tangent: &CoreIrValue,
    provider: &dyn AdProvider,
) -> Result<(), CoreIrError> {
    if is_zero(tangent) {
        return Ok(());
    }
    let primal_aval = typeof_core(provider, primal)?.strip_weak_type();
    let tangent_aval = typeof_core(provider, tangent)?.strip_weak_type();
    let expected = primal_aval.to_tangent_aval()?;
    if !provider.typematch_no_dtype_check(&expected, &tangent_aval) {
        let p_str = primal_aval.str_short(false, false).unwrap_or_default();
        let t_str = tangent_aval.str_short(false, false).unwrap_or_default();
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            format!("primal/tangent type mismatch: primal {p_str}, tangent {t_str}"),
        )));
    }
    Ok(())
}

/// Forward-mode AD trace (`requires_low = false`).
pub struct JVPTrace {
    base: TraceBase<Self>,
    tag: TraceTag,
    parent_trace: Option<CoreIrValue>,
}

impl TraceOwner for JVPTrace {
    fn trace_base(&self) -> &TraceBase<Self> {
        &self.base
    }

    fn source_name(&self) -> &str {
        "JVPTrace"
    }

    fn source_type_repr(&self) -> String {
        "<class 'jax._src.interpreters.ad.JVPTrace'>".to_owned()
    }
}

impl JVPTrace {
    pub fn new(parent_trace: Option<CoreIrValue>, tag: TraceTag) -> TraceRef<Self> {
        TraceRef::new_cyclic(|weak| {
            let base = TraceBase::new(weak);
            base.set_requires_low(false);
            Self {
                base,
                tag,
                parent_trace,
            }
        })
    }

    pub fn tag(&self) -> &TraceTag {
        &self.tag
    }

    pub fn parent_trace(&self) -> Option<&CoreIrValue> {
        self.parent_trace.as_ref()
    }

    pub fn to_primal_tangent_pair(
        &self,
        val: &CoreIrValue,
        provider: &dyn AdProvider,
    ) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
        if let Some(tracer) = (&**val as &dyn Any).downcast_ref::<JVPTracer>()
            && tracer.trace.owner().tag.same_identity(&self.tag)
        {
            return Ok((Arc::clone(&tracer.primal), Arc::clone(&tracer.tangent)));
        }
        let tangent_zero = p2tz_core(val, provider)?;
        Ok((Arc::clone(val), tangent_zero))
    }
}

pub fn maybe_jvp_tracer(
    trace: &TraceRef<JVPTrace>,
    primal: CoreIrValue,
    tangent: CoreIrValue,
    provider: &dyn AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    if is_zero(&tangent) {
        return Ok(primal);
    }
    let t_aval = typeof_core(provider, &tangent)?;
    if provider.is_float0(&t_aval) {
        return Ok(primal);
    }
    Ok(Arc::new(JVPTracer::new(trace, primal, tangent, provider)?))
}

pub fn jvp_process_primitive(
    trace: &TraceRef<JVPTrace>,
    primitive: &PrimitiveRef,
    tracers: &[CoreIrValue],
    params: &JaxprParams,
    provider: &dyn AdProvider,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    ensure_ad_builtin_rules();
    let owner = trace.owner();
    let mut primals_in = Vec::with_capacity(tracers.len());
    let mut tangents_in = Vec::with_capacity(tracers.len());
    for t in tracers {
        let (p, tan) = owner.to_primal_tangent_pair(t, provider)?;
        primals_in.push(p);
        tangents_in.push(tan);
    }

    let has_ref_arg = {
        let mut found = false;
        for x in &primals_in {
            if provider.is_abstract_ref(&typeof_core(provider, x)?) {
                found = true;
                break;
            }
        }
        found
    };
    if tangents_in.iter().all(is_zero) && !primitive.ref_allocating() && !has_ref_arg {
        let out = bind_primitive_with_parent(
            owner.parent_trace.as_ref(),
            primitive,
            &primals_in,
            params,
            provider,
        )?;
        return if primitive.multiple_results() {
            unpack_multi_values(&out)
        } else {
            Ok(vec![out])
        };
    }

    let jvp_rule = get_jvp(primitive).ok_or_else(|| {
        let name = primitive
            .name()
            .unwrap_or_else(|_| "<primitive>".to_owned());
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("Differentiation rule for '{name}' not implemented"),
        ))
    })?;
    let (primal_out, tangent_out) = jvp_rule(
        owner.parent_trace.as_ref(),
        &primals_in,
        &tangents_in,
        params,
        provider,
    )?;

    if primitive.multiple_results() {
        let p_outs = unpack_multi_values(&primal_out)?;
        let t_outs = unpack_multi_values(&tangent_out)?;
        let mut out = Vec::with_capacity(p_outs.len());
        for (p, t) in p_outs.into_iter().zip(t_outs) {
            out.push(maybe_jvp_tracer(trace, p, t, provider)?);
        }
        Ok(out)
    } else {
        Ok(vec![maybe_jvp_tracer(
            trace,
            primal_out,
            tangent_out,
            provider,
        )?])
    }
}

// ---------------------------------------------------------------------------
// LinearizeTrace & LinearizeTracer
// ---------------------------------------------------------------------------

/// Tracer pairing a primal value with a tangent `DynamicJaxprTracer` or `Zero`.
#[derive(Clone)]
pub struct LinearizeTracer {
    pub(super) trace: TraceRef<LinearizeTrace>,
    pub(super) primal: CoreIrValue,
    tangent: CoreIrValue,
    pub(super) aval: AbstractValueRef,
}

impl LinearizeTracer {
    pub fn new(
        trace: &TraceRef<LinearizeTrace>,
        primal: CoreIrValue,
        tangent: CoreIrValue,
        provider: &dyn AdProvider,
    ) -> Result<Self, CoreIrError> {
        if provider.enable_checks() {
            primal_tangent_shapes_match(&primal, &tangent, provider)?;
        }
        let aval = typeof_core(provider, &primal)?;
        Ok(Self {
            trace: trace.clone(),
            primal,
            tangent,
            aval,
        })
    }

    pub fn trace(&self) -> &TraceRef<LinearizeTrace> {
        &self.trace
    }

    pub fn aval(&self) -> &AbstractValueRef {
        &self.aval
    }

    pub fn primal(&self) -> &CoreIrValue {
        &self.primal
    }

    pub fn tangent(&self) -> &CoreIrValue {
        &self.tangent
    }

    pub fn full_lower(&self) -> CoreIrValue {
        if is_zero(&self.tangent) {
            Arc::clone(&self.primal)
        } else {
            Arc::new(self.clone())
        }
    }

    pub fn short_repr(&self, provider: &dyn AdProvider) -> Result<String, CoreIrError> {
        let p_str = typeof_core(provider, &self.primal)?
            .str_short(false, false)
            .map_err(CoreIrError::Source)?;
        let t_str = typeof_core(provider, &self.tangent)?
            .str_short(false, false)
            .map_err(CoreIrError::Source)?;
        Ok(format!(
            "GradTracer(primal={p_str}, typeof(tangent)={t_str})"
        ))
    }
}

/// Trace for two-stage forward/tangent linearization (`linearize` / `vjp`).
pub struct LinearizeTrace {
    base: TraceBase<Self>,
    parent_trace: Option<CoreIrValue>,
    tangent_trace: TraceRef<DynamicJaxprTrace>,
    is_vjp: bool,
    structured_residuals: RwLock<Vec<CoreIrValue>>,
}

impl TraceOwner for LinearizeTrace {
    fn trace_base(&self) -> &TraceBase<Self> {
        &self.base
    }

    fn source_name(&self) -> &str {
        "LinearizeTrace"
    }

    fn source_type_repr(&self) -> String {
        "<class 'jax._src.interpreters.ad.LinearizeTrace'>".to_owned()
    }
}

impl LinearizeTrace {
    pub fn new(
        parent_trace: Option<CoreIrValue>,
        tangent_trace: TraceRef<DynamicJaxprTrace>,
        is_vjp: bool,
    ) -> TraceRef<Self> {
        TraceRef::new_cyclic(|weak| {
            let base = TraceBase::new(weak);
            base.set_requires_low(false);
            Self {
                base,
                parent_trace,
                tangent_trace,
                is_vjp,
                structured_residuals: RwLock::new(Vec::new()),
            }
        })
    }

    pub fn tag(&self) -> &TraceTag {
        self.tangent_trace.owner().tag()
    }

    pub fn parent_trace(&self) -> Option<&CoreIrValue> {
        self.parent_trace.as_ref()
    }

    pub fn tangent_trace(&self) -> &TraceRef<DynamicJaxprTrace> {
        &self.tangent_trace
    }

    pub fn is_vjp(&self) -> bool {
        self.is_vjp
    }

    pub fn push_structured_residual(&self, residual: CoreIrValue) {
        self.structured_residuals
            .write()
            .expect("structured_residuals lock poisoned")
            .push(residual);
    }

    pub fn structured_residuals(&self) -> Vec<CoreIrValue> {
        self.structured_residuals
            .read()
            .expect("structured_residuals lock poisoned")
            .clone()
    }

    pub fn to_primal_tangent_pair(
        &self,
        val: &CoreIrValue,
        provider: &dyn AdProvider,
    ) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
        if let Some(tracer) = (&**val as &dyn Any).downcast_ref::<LinearizeTracer>()
            && tracer.trace.owner().tag().same_identity(self.tag())
        {
            return Ok((Arc::clone(&tracer.primal), Arc::clone(&tracer.tangent)));
        }
        let tangent_zero = p2tz_core(val, provider)?;
        Ok((Arc::clone(val), tangent_zero))
    }
}

pub fn maybe_linearize_tracer(
    trace: &TraceRef<LinearizeTrace>,
    primal: CoreIrValue,
    is_nonzero: bool,
    tangent: CoreIrValue,
    provider: &dyn AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    if is_nonzero {
        if is_zero(&tangent) {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::AssertionError,
                "maybe_linearize_tracer received Zero for nonzero tangent",
            )));
        }
        Ok(Arc::new(LinearizeTracer::new(
            trace, primal, tangent, provider,
        )?))
    } else {
        if !is_zero(&tangent) {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::AssertionError,
                "maybe_linearize_tracer received non-Zero for zero tangent",
            )));
        }
        Ok(primal)
    }
}

pub fn linearize_process_primitive(
    trace: &TraceRef<LinearizeTrace>,
    primitive: &PrimitiveRef,
    tracers: &[CoreIrValue],
    params: &JaxprParams,
    provider: &dyn AdProvider,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    ensure_ad_builtin_rules();
    let owner = trace.owner();
    let mut primals_in = Vec::with_capacity(tracers.len());
    let mut tangents_in = Vec::with_capacity(tracers.len());
    for t in tracers {
        let (p, tan) = owner.to_primal_tangent_pair(t, provider)?;
        primals_in.push(p);
        tangents_in.push(tan);
    }
    let tangent_nzs: Vec<bool> = tangents_in.iter().map(|t| !is_zero(t)).collect();
    let has_ref_arg = {
        let mut found = false;
        for x in &primals_in {
            if provider.is_abstract_ref(&typeof_core(provider, x)?) {
                found = true;
                break;
            }
        }
        found
    };
    if !tangent_nzs.iter().any(|&b| b) && !is_linearize_on_zero_tangents(primitive) && !has_ref_arg
    {
        let out = bind_primitive_with_parent(
            owner.parent_trace.as_ref(),
            primitive,
            &primals_in,
            params,
            provider,
        )?;
        return if primitive.multiple_results() {
            unpack_multi_values(&out)
        } else {
            Ok(vec![out])
        };
    }

    let mut out = if let Some(rule) = get_linearize(primitive) {
        rule(
            owner.parent_trace.as_ref(),
            owner.is_vjp,
            &tangent_nzs,
            &primals_in,
            params,
            provider,
        )?
    } else {
        fallback_linearize_rule(
            owner.parent_trace.as_ref(),
            primitive,
            owner.is_vjp,
            &tangent_nzs,
            &primals_in,
            params,
            provider,
        )?
    };

    let sres_binders = if let Some(ref sres) = out.structured_res {
        owner.push_structured_residual(Arc::clone(sres));
        let src = provider.current_source_info();
        let t_trace = owner.tangent_trace();
        let mapped = tree_util::tree_map(
            |args| {
                let aval = typeof_core(provider, &args[0]).map_err(core_err_to_source)?;
                Ok(
                    Arc::new(partial_eval::dynamic_new_arg(t_trace, aval, src.clone()))
                        as CoreIrValue,
                )
            },
            sres,
            &[],
            None,
        )
        .map_err(CoreIrError::Source)?;
        Some(mapped)
    } else {
        None
    };

    let t_trace_val: CoreIrValue = Arc::new(owner.tangent_trace().clone());
    let tangent_out = (out.linearized)(
        Some(&t_trace_val),
        &out.residuals,
        sres_binders,
        &tangents_in,
        provider,
    )?;

    if primitive.multiple_results() {
        let p_outs = unpack_multi_values(&out.primal_out)?;
        let t_outs = unpack_multi_values(&tangent_out)?;
        let mut res = Vec::with_capacity(p_outs.len());
        for ((p, nz), t) in p_outs.into_iter().zip(out.tangent_nzs_out).zip(t_outs) {
            let staged_t = stage_tangent_into_dynamic(owner.tangent_trace(), t, provider)?;
            res.push(maybe_linearize_tracer(trace, p, nz, staged_t, provider)?);
        }
        Ok(res)
    } else {
        let nz = out.tangent_nzs_out.first().copied().unwrap_or(false);
        let staged_t = stage_tangent_into_dynamic(owner.tangent_trace(), tangent_out, provider)?;
        Ok(vec![maybe_linearize_tracer(
            trace,
            out.primal_out,
            nz,
            staged_t,
            provider,
        )?])
    }
}

fn stage_tangent_into_dynamic(
    tangent_trace: &TraceRef<DynamicJaxprTrace>,
    t: CoreIrValue,
    provider: &dyn AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    if is_zero(&t) {
        return Ok(t);
    }
    if (&*t as &dyn Any)
        .downcast_ref::<partial_eval::DynamicJaxprTracer>()
        .is_some()
    {
        return Ok(t);
    }
    let tracer = partial_eval::dynamic_to_jaxpr_tracer(
        tangent_trace,
        DynamicJaxprValue::Known(t),
        provider.current_source_info(),
        provider,
    )?;
    Ok(Arc::new(tracer))
}

pub fn fallback_linearize_rule(
    parent_trace: Option<&CoreIrValue>,
    prim: &PrimitiveRef,
    _is_vjp: bool,
    nonzeros: &[bool],
    primals: &[CoreIrValue],
    params: &JaxprParams,
    provider: &dyn AdProvider,
) -> Result<LinearizeRuleOutput, CoreIrError> {
    let jvp = get_jvp(prim).ok_or_else(|| {
        let name = prim.name().unwrap_or_else(|_| "<primitive>".to_owned());
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("Differentiation rule for '{name}' not implemented"),
        ))
    })?;
    let prim_name = prim.name().unwrap_or_else(|_| "<primitive>".to_owned());
    let dbg = DebugInfo::new("linearize_prim_jvp", prim_name, None, ResultPaths::Unknown);
    linearize_from_jvp(
        parent_trace,
        jvp,
        prim.multiple_results(),
        nonzeros,
        false,
        false,
        primals,
        params,
        dbg,
        provider,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn linearize_from_jvp(
    parent_trace: Option<&CoreIrValue>,
    jvp: JvpRule,
    multiple_results: bool,
    nonzeros: &[bool],
    user_facing_symbolic_zeros: bool,
    instantiate_input_zeros: bool,
    primals: &[CoreIrValue],
    params: &JaxprParams,
    dbg: DebugInfo,
    provider: &dyn AdProvider,
) -> Result<LinearizeRuleOutput, CoreIrError> {
    let name_stack = provider.current_name_stack();
    let trace = JaxprTrace::new(parent_trace.cloned(), name_stack, TraceTag::new());
    let trace_val: CoreIrValue = Arc::new(trace.clone());

    let mut tangent_avals = Vec::with_capacity(primals.len());
    for p in primals {
        tangent_avals.push(typeof_core(provider, p)?.to_tangent_aval()?);
    }

    let eff_nonzeros: Vec<bool> = tangent_avals
        .iter()
        .zip(nonzeros.iter().copied())
        .map(|(a, nz)| nz && !provider.is_float0(a))
        .collect();

    let make_zero = |aval: &AbstractValueRef| -> Result<CoreIrValue, CoreIrError> {
        if instantiate_input_zeros {
            ad_util::zeros_like_aval(aval, provider)
        } else if user_facing_symbolic_zeros {
            Ok(Arc::new(SymbolicZero::new(aval.clone())))
        } else {
            Ok(Arc::new(Zero::new(aval.clone())))
        }
    };

    let mut tangent_args = Vec::with_capacity(tangent_avals.len());
    let mut in_tracers = Vec::new();
    for (a, nz) in tangent_avals.iter().zip(eff_nonzeros.iter().copied()) {
        if nz {
            let t = partial_eval::new_arg(&trace, PartialVal::unknown(a.clone()), provider)?;
            in_tracers.push(t.clone());
            tangent_args.push(Arc::new(t) as CoreIrValue);
        } else {
            tangent_args.push(make_zero(a)?);
        }
    }

    let (raw_primals_out, raw_tangents_out) =
        jvp(Some(&trace_val), primals, &tangent_args, params, provider)?;

    let p_outs_raw = if multiple_results {
        unpack_multi_values(&raw_primals_out)?
    } else {
        vec![raw_primals_out]
    };
    let t_outs_raw = if multiple_results {
        unpack_multi_values(&raw_tangents_out)?
    } else {
        vec![raw_tangents_out]
    };

    let mut out_primals = Vec::with_capacity(p_outs_raw.len());
    for p in p_outs_raw {
        let pv = if let Some(t) = (&*p as &dyn Any).downcast_ref::<partial_eval::JaxprTracer>() {
            t.pval().clone()
        } else {
            PartialVal::known(p)
        };
        let Some(known) = pv.get_known() else {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "Linearization failed to produce known values for all output primals. \
                 This is typically caused by attempting to differentiate a function \
                 uses an operation that does not support reverse-mode autodiff.",
            )));
        };
        out_primals.push(known);
    }

    let mut out_tangent_avals = Vec::with_capacity(out_primals.len());
    for p in &out_primals {
        out_tangent_avals.push(typeof_core(provider, p)?.to_tangent_aval()?);
    }

    let mut out_nzs = Vec::with_capacity(t_outs_raw.len());
    let mut out_nz_tracers = Vec::new();
    for t in &t_outs_raw {
        let is_zero_marker = if user_facing_symbolic_zeros {
            is_symbolic_zero(t)
        } else {
            is_zero(t)
        };
        if is_zero_marker {
            out_nzs.push(false);
        } else {
            let tracer =
                partial_eval::to_jaxpr_tracer(&trace, JaxprValue::Known(Arc::clone(t)), provider)?;
            if tracer.pval().is_known() {
                out_nzs.push(false);
            } else {
                out_nzs.push(true);
                out_nz_tracers.push(tracer);
            }
        }
    }

    let effects = trace.owner().effect_handles();
    let (jaxpr, out_consts, _) = partial_eval::tracers_to_jaxpr(
        &in_tracers,
        &out_nz_tracers,
        &effects,
        dbg.with_unknown_names(),
        provider,
    )
    .map_err(|e| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::RuntimeError,
            e.to_string(),
        ))
    })?;

    let (jaxpr, out_consts) = dce_consts(&jaxpr, &out_consts, provider).map_err(|e| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::RuntimeError,
            e.to_string(),
        ))
    })?;

    let captured_nonzeros = eff_nonzeros;
    let captured_out_nzs = out_nzs.clone();
    let captured_out_avals = out_tangent_avals;
    let captured_jaxpr = jaxpr;
    let linearized: LinearizedFn = Box::new(
        move |tangent_parent, residuals, _sres, tangents, provider| {
            let nz_tangents_in: Vec<CoreIrValue> = tangents
                .iter()
                .zip(captured_nonzeros.iter().copied())
                .filter(|&(_, nz)| nz)
                .map(|(t, _)| Arc::clone(t))
                .collect();
            let mut eval_prov = ParentDispatchEvalProvider {
                ad_provider: provider,
                parent_trace: tangent_parent,
            };
            let nz_tangents_out = core::eval_jaxpr(
                &captured_jaxpr,
                residuals,
                &nz_tangents_in,
                true,
                &mut eval_prov,
            )
            .map_err(|e| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::RuntimeError,
                    e.to_string(),
                ))
            })?;
            let mut nz_iter = nz_tangents_out.into_iter();
            let mut all_out = Vec::with_capacity(captured_out_nzs.len());
            for (aval, nz) in captured_out_avals
                .iter()
                .zip(captured_out_nzs.iter().copied())
            {
                if nz {
                    all_out.push(nz_iter.next().expect("nz tangent out"));
                } else {
                    all_out.push(Arc::new(Zero::new(aval.clone())));
                }
            }
            Ok(pack_multi_values(multiple_results, all_out))
        },
    );

    let primal_out = pack_multi_values(multiple_results, out_primals);
    Ok(LinearizeRuleOutput {
        primal_out,
        tangent_nzs_out: out_nzs,
        residuals: out_consts,
        structured_res: None,
        linearized,
    })
}

struct AdDceProvider<'a>(&'a dyn AdProvider);

impl DceProvider for AdDceProvider<'_> {
    fn is_abstract_ref(&self, aval: &AbstractValueRef) -> bool {
        self.0.is_abstract_ref(aval)
    }
}

pub fn dce_consts(
    jaxpr: &Jaxpr,
    consts: &[CoreIrValue],
    provider: &dyn AdProvider,
) -> Result<(Jaxpr, Vec<CoreIrValue>), JaxprError> {
    let out_len = jaxpr
        .outvars()
        .read()
        .expect("Jaxpr outvars lock poisoned")
        .len();
    let total_in = jaxpr
        .invars()
        .read()
        .expect("Jaxpr invars lock poisoned")
        .len();
    let mut instantiate = vec![false; consts.len()];
    instantiate.extend(std::iter::repeat_n(
        true,
        total_in.saturating_sub(consts.len()),
    ));
    let dce_prov = AdDceProvider(provider);
    let (new_jaxpr, used_inputs) = partial_eval::dce_jaxpr(
        jaxpr,
        BoolOrMask::Mask(vec![true; out_len]),
        BoolOrMask::Mask(instantiate),
        BoolOrMask::All(true),
        &dce_prov,
        provider,
    )?;
    let used_consts: Vec<CoreIrValue> = consts
        .iter()
        .zip(used_inputs.iter().take(consts.len()).copied())
        .filter(|&(_, used)| used)
        .map(|(c, _)| Arc::clone(c))
        .collect();
    Ok((new_jaxpr, used_consts))
}

// ---------------------------------------------------------------------------
// Gradient Accumulators & Backward Pass
// ---------------------------------------------------------------------------

pub struct ValAccumInner {
    aval: AbstractValueRef,
    val: CoreIrValue,
}

pub struct RefAccumInner {
    aval: AbstractValueRef,
    ref_val: Option<CoreIrValue>,
}

/// Cotangent accumulator used in `backward_pass3` and `fancy_transposes`.
#[derive(Clone)]
pub enum GradAccum {
    Val(Arc<Mutex<ValAccumInner>>),
    Ref(Arc<Mutex<RefAccumInner>>),
    Null(AbstractValueRef),
}

impl GradAccum {
    pub fn val(
        aval: AbstractValueRef,
        init: Option<CoreIrValue>,
        provider: &dyn AdProvider,
    ) -> Result<Self, CoreIrError> {
        let initial = match init {
            Some(v) => v,
            None => Arc::new(Zero::new(aval.clone())),
        };
        let acc = Self::Val(Arc::new(Mutex::new(ValAccumInner {
            aval,
            val: initial.clone(),
        })));
        ct_check(&acc, &initial, provider)?;
        Ok(acc)
    }

    pub fn reference(aval: AbstractValueRef, ref_val: Option<CoreIrValue>) -> Self {
        Self::Ref(Arc::new(Mutex::new(RefAccumInner { aval, ref_val })))
    }

    pub fn null(aval: AbstractValueRef) -> Self {
        Self::Null(aval)
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null(_))
    }

    pub fn aval(&self) -> AbstractValueRef {
        match self {
            Self::Val(inner) => inner.lock().expect("ValAccum lock poisoned").aval.clone(),
            Self::Ref(inner) => inner.lock().expect("RefAccum lock poisoned").aval.clone(),
            Self::Null(aval) => aval.clone(),
        }
    }

    pub fn accum(
        &self,
        x: Option<CoreIrValue>,
        provider: &dyn AdProvider,
    ) -> Result<(), CoreIrError> {
        let Some(ct) = x else {
            return Ok(());
        };
        match self {
            Self::Val(inner) => {
                ct_check(self, &ct, provider)?;
                let old_val = {
                    let guard = inner.lock().expect("ValAccum lock poisoned");
                    Arc::clone(&guard.val)
                };
                let summed = add_tangents(None, old_val, ct, provider)?;
                let mut guard = inner.lock().expect("ValAccum lock poisoned");
                let prev = std::mem::replace(&mut guard.val, summed);
                drop(guard);
                drop(prev);
                Ok(())
            }
            Self::Ref(inner) => {
                if is_zero(&ct) {
                    return Ok(());
                }
                let existing = {
                    inner
                        .lock()
                        .expect("RefAccum lock poisoned")
                        .ref_val
                        .clone()
                };
                if let Some(ref_val) = existing {
                    ct_check(self, &ct, provider)?;
                    provider.ref_addupdate(&ref_val, ct)
                } else {
                    let new_r = provider.new_ref(ct)?;
                    let mut guard = inner.lock().expect("RefAccum lock poisoned");
                    let prev = guard.ref_val.replace(new_r);
                    drop(guard);
                    drop(prev);
                    Ok(())
                }
            }
            Self::Null(_) => Ok(()),
        }
    }

    pub fn freeze(&self, provider: &dyn AdProvider) -> Result<CoreIrValue, CoreIrError> {
        match self {
            Self::Val(inner) => Ok(Arc::clone(
                &inner.lock().expect("ValAccum lock poisoned").val,
            )),
            Self::Ref(inner) => {
                let (aval, ref_val) = {
                    let guard = inner.lock().expect("RefAccum lock poisoned");
                    (guard.aval.clone(), guard.ref_val.clone())
                };
                match ref_val {
                    None => Ok(Arc::new(Zero::new(aval))),
                    Some(r) => provider.freeze_ref(&r),
                }
            }
            Self::Null(_) => Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::AssertionError,
                "cannot freeze NullAccum",
            ))),
        }
    }

    pub fn inst(&self, provider: &dyn AdProvider) -> Result<Option<CoreIrValue>, CoreIrError> {
        match self {
            Self::Ref(inner) => {
                let (aval, existing) = {
                    let guard = inner.lock().expect("RefAccum lock poisoned");
                    (guard.aval.clone(), guard.ref_val.clone())
                };
                if let Some(r) = existing {
                    return Ok(Some(r));
                }
                let zero = ad_util::zeros_like_aval(&aval, provider)?;
                let new_r = provider.new_ref(zero)?;
                let mut guard = inner.lock().expect("RefAccum lock poisoned");
                guard.ref_val = Some(Arc::clone(&new_r));
                Ok(Some(new_r))
            }
            _ => Ok(None),
        }
    }
}

pub fn ct_check(
    accum: &GradAccum,
    ct: &CoreIrValue,
    provider: &dyn AdProvider,
) -> Result<(), CoreIrError> {
    if provider.disable_bwd_checks() {
        return Ok(());
    }
    let ct_aval = typeof_core(provider, ct)?;
    let acc_aval = accum.aval();
    if !provider.typematch_no_dtype_check(&ct_aval, &acc_aval) {
        let exp_str = acc_aval.str_short(false, false).unwrap_or_default();
        let got_str = ct_aval.str_short(false, false).unwrap_or_default();
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("Expected cotangent type {exp_str} but got {got_str}"),
        )));
    }
    Ok(())
}

#[derive(Clone)]
pub enum AccumSpecKind {
    Val,
    Ref,
    AliasedRef(usize),
    Null,
    Value,
}

#[derive(Clone)]
pub struct AccumSpec {
    pub kind: AccumSpecKind,
    pub aval: AbstractValueRef,
}

pub fn project_accums(
    args: &[CoreIrValue],
    provider: &dyn AdProvider,
) -> Result<(Vec<CoreIrValue>, Vec<AccumSpec>), CoreIrError> {
    let mut result = Vec::new();
    let mut specs = Vec::with_capacity(args.len());
    let mut ref_idx: HashMap<usize, usize> = HashMap::new();
    for x in args {
        if let Some(acc) = (&**x as &dyn Any).downcast_ref::<GradAccum>() {
            match acc {
                GradAccum::Val(_) => specs.push(AccumSpec {
                    kind: AccumSpecKind::Val,
                    aval: acc.aval(),
                }),
                GradAccum::Ref(_) => {
                    let ref_val = acc.inst(provider)?.expect("RefAccum has ref");
                    let referent = provider.get_referent_value(Arc::clone(&ref_val));
                    let key = Arc::as_ptr(&referent) as *const () as usize;
                    if let Some(&idx) = ref_idx.get(&key) {
                        specs.push(AccumSpec {
                            kind: AccumSpecKind::AliasedRef(idx),
                            aval: acc.aval(),
                        });
                    } else {
                        ref_idx.insert(key, result.len());
                        result.push(ref_val);
                        specs.push(AccumSpec {
                            kind: AccumSpecKind::Ref,
                            aval: acc.aval(),
                        });
                    }
                }
                GradAccum::Null(aval) => specs.push(AccumSpec {
                    kind: AccumSpecKind::Null,
                    aval: aval.clone(),
                }),
            }
        } else {
            let aval = typeof_core(provider, x)?;
            result.push(Arc::clone(x));
            specs.push(AccumSpec {
                kind: AccumSpecKind::Value,
                aval,
            });
        }
    }
    Ok((result, specs))
}

pub fn unproject_accums(
    specs: &[AccumSpec],
    result: &[CoreIrValue],
    provider: &dyn AdProvider,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let mut args = Vec::with_capacity(specs.len());
    let mut res_iter = result.iter();
    for spec in specs {
        match spec.kind {
            AccumSpecKind::Val => {
                args.push(
                    Arc::new(GradAccum::val(spec.aval.clone(), None, provider)?) as CoreIrValue
                );
            }
            AccumSpecKind::Ref => {
                let r = res_iter.next().ok_or_else(|| {
                    CoreIrError::Source(SourceError::new(
                        SourceErrorClass::AssertionError,
                        "unproject_accums exhausted result",
                    ))
                })?;
                args.push(Arc::new(GradAccum::reference(
                    spec.aval.clone(),
                    Some(Arc::clone(r)),
                )));
            }
            AccumSpecKind::AliasedRef(idx) => {
                args.push(Arc::new(GradAccum::reference(
                    spec.aval.clone(),
                    Some(Arc::clone(&result[idx])),
                )));
            }
            AccumSpecKind::Null => {
                args.push(Arc::new(GradAccum::null(spec.aval.clone())));
            }
            AccumSpecKind::Value => {
                let v = res_iter.next().ok_or_else(|| {
                    CoreIrError::Source(SourceError::new(
                        SourceErrorClass::AssertionError,
                        "unproject_accums exhausted result",
                    ))
                })?;
                args.push(Arc::clone(v));
            }
        }
    }
    if res_iter.next().is_some() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "unproject_accums had trailing values",
        )));
    }
    Ok(args)
}

pub fn accum_typeof(
    x: &CoreIrValue,
    provider: &dyn AdProvider,
) -> Result<AbstractValueRef, CoreIrError> {
    if let Some(acc) = (&**x as &dyn Any).downcast_ref::<GradAccum>() {
        Ok(acc.aval())
    } else {
        typeof_core(provider, x)
    }
}

pub(super) fn merge_rule_logs(
    logs: &mut IndexMap<String, CoreIrValue>,
    eqn_logs: Option<IndexMap<String, CoreIrValue>>,
    primitive: &PrimitiveRef,
) -> Result<(), CoreIrError> {
    let Some(eqn_logs) = eqn_logs else {
        return Ok(());
    };
    let prim_name = primitive
        .name()
        .unwrap_or_else(|_| "<primitive>".to_owned());
    for (key, val) in eqn_logs {
        if logs.contains_key(&key) {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "Duplicate backward-pass log key '{key}' from the fancy transpose \
                     rule for '{prim_name}'. Each key must be unique within a backward pass."
                ),
            )));
        }
        logs.insert(key, val);
    }
    Ok(())
}

