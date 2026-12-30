use super::*;

/// Runtime capable of evaluating known primitive applications, required by
/// `partial_eval_jaxpr_nounits*` to run the known part of a jaxpr.
pub trait PartialEvalEvalRuntime: PartialEvalRuntime + PartialEvalValueProvider {
    fn eval_primitive(
        &self,
        primitive: &PrimitiveRef,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, CoreIrError>;
}

/// Recorded `(out_unknowns, jaxpr_unknown, res_avals, fwds)` split produced
/// while tracing the known part.
type TracedUnknownSplit = (Vec<bool>, Jaxpr, Vec<AbstractValueRef>, Vec<Option<usize>>);

/// Rematerialization decision for one residual (`pe.RematCases`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RematCases {
    Recompute,
    Saveable,
    Offloadable { src: String, dst: String },
}

/// Source `ensure_enum`: normalize a policy result to [`RematCases`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RematPolicyResult {
    Bool(bool),
    Cases(RematCases),
}

pub fn ensure_enum(case: RematPolicyResult) -> RematCases {
    match case {
        RematPolicyResult::Bool(true) => RematCases::Saveable,
        RematPolicyResult::Bool(false) => RematCases::Recompute,
        RematPolicyResult::Cases(case) => case,
    }
}

/// Forwarding specification for [`partial_eval_jaxpr_nounits_fwd`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FwdSpec {
    All(bool),
    PerInput(Vec<bool>),
}

impl From<bool> for FwdSpec {
    fn from(value: bool) -> Self {
        Self::All(value)
    }
}

impl From<Vec<bool>> for FwdSpec {
    fn from(values: Vec<bool>) -> Self {
        Self::PerInput(values)
    }
}

/// Output of [`partial_eval_jaxpr_nounits_fwd`].
pub struct PartialEvalJaxprFwdResult {
    pub jaxpr_known: Jaxpr,
    pub jaxpr_unknown: Jaxpr,
    pub out_unknowns: Vec<bool>,
    pub res_avals: Vec<AbstractValueRef>,
    pub fwds: Vec<Option<usize>>,
}

fn jaxpr_value_to_core(value: JaxprValue) -> CoreIrValue {
    match value {
        JaxprValue::Known(value) => value,
        JaxprValue::Tracer(tracer) => Arc::new(tracer) as CoreIrValue,
    }
}

struct KnownBindingProvider<'a> {
    trace: &'a TraceRef<JaxprTrace>,
    runtime: &'a dyn PartialEvalEvalRuntime,
}

impl JaxprEvalProvider for KnownBindingProvider<'_> {
    fn enable_checks(&self) -> bool {
        self.runtime.enable_checks()
    }

    fn current_name_stack(&self) -> NameStack {
        self.runtime.current_name_stack()
    }

    fn bind_primitive(
        &mut self,
        eqn: &JaxprEqn,
        args: &[CoreIrValue],
        bind_params: JaxprParams,
        _source_info: &SourceInfo,
    ) -> Result<EvalOutput, CoreIrError> {
        let primitive = eqn.primitive();
        let Some(prim) = primitive.as_primitive() else {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ProviderError,
                "partial_eval_jaxpr_nounits requires a registered primitive",
            )));
        };
        let runtime = self.runtime;
        let inputs: Vec<JaxprValue> = args
            .iter()
            .map(|arg| JaxprValue::Known(Arc::clone(arg)))
            .collect();
        let out = default_process_primitive(
            self.trace,
            &prim,
            inputs,
            bind_params,
            runtime,
            runtime,
            move |p, consts, _avals, params| {
                // A known value may still be a tracer from the enclosing dynamic
                // trace; re-dispatch through that trace instead of binding
                // concretely (source relies on tracer dynamic dispatch).
                let parent_dyn_trace = consts.iter().find_map(|constant| {
                    constant
                        .downcast_ref::<DynamicJaxprTracer>()
                        .map(|tracer| tracer.trace().clone())
                });
                if let Some(dynamic_trace) = parent_dyn_trace {
                    let inputs: Vec<DynamicJaxprValue> = consts
                        .iter()
                        .map(
                            |constant| match constant.downcast_ref::<DynamicJaxprTracer>() {
                                Some(tracer) => DynamicJaxprValue::Tracer(tracer.clone()),
                                None => DynamicJaxprValue::Known(Arc::clone(constant)),
                            },
                        )
                        .collect();
                    let out = dynamic_default_process_primitive(
                        &dynamic_trace,
                        p,
                        inputs,
                        params.clone(),
                        None,
                        runtime,
                        runtime,
                    )?;
                    return Ok(match out {
                        DynamicPrimitiveEvalOutput::Single(value) => {
                            PrimitiveEvalOutput::Single(JaxprValue::Known(Arc::new(value)))
                        }
                        DynamicPrimitiveEvalOutput::Multiple(values) => {
                            PrimitiveEvalOutput::Multiple(
                                values
                                    .into_iter()
                                    .map(|value| JaxprValue::Known(Arc::new(value) as CoreIrValue))
                                    .collect(),
                            )
                        }
                    });
                }
                let value = runtime.eval_primitive(&PrimitiveRef::from(p), &consts, &params)?;
                if p.multiple_results() {
                    let tuple = value.downcast_ref::<JaxprTuple>().ok_or_else(|| {
                        CoreIrError::Source(SourceError::new(
                            SourceErrorClass::TypeError,
                            "multiple-result primitive impl must return JaxprTuple",
                        ))
                    })?;
                    Ok(PrimitiveEvalOutput::Multiple(
                        tuple
                            .items()
                            .iter()
                            .map(|item| JaxprValue::Known(Arc::clone(item)))
                            .collect(),
                    ))
                } else {
                    Ok(PrimitiveEvalOutput::Single(JaxprValue::Known(value)))
                }
            },
        )?;
        Ok(match out {
            PrimitiveEvalOutput::Single(value) => EvalOutput::Single(jaxpr_value_to_core(value)),
            PrimitiveEvalOutput::Multiple(values) => {
                EvalOutput::Multiple(values.into_iter().map(jaxpr_value_to_core).collect())
            }
        })
    }
}

/// Type of a value that may be a partially-evaluated tracer.
pub fn typeof_value(
    provider: &dyn PartialEvalValueProvider,
    value: &CoreIrValue,
) -> Result<AbstractValueRef, CoreIrError> {
    if let Some(tracer) = value.downcast_ref::<JaxprTracer>() {
        return Ok(tracer.aval());
    }
    if let Some(tracer) = value.downcast_ref::<DynamicJaxprTracer>() {
        return Ok(tracer.aval());
    }
    provider.typeof_val(value)
}

fn core_value_identity(value: &CoreIrValue) -> usize {
    Arc::as_ptr(value) as *const () as usize
}

struct ForwardedDummy;

/// Source `_include_consts_in_fwds`: rewrite forwarded residual references to
/// cover leading `consts`.
fn include_consts_in_fwds(
    consts: &[CoreIrValue],
    fwds: &[Option<usize>],
    residuals: &[CoreIrValue],
) -> Result<(Vec<Option<usize>>, Vec<CoreIrValue>), JaxprError> {
    if fwds.iter().all(Option::is_none) {
        return Ok((fwds.to_vec(), residuals.to_vec()));
    }
    let max = fwds
        .iter()
        .flatten()
        .max()
        .copied()
        .ok_or_else(|| JaxprError::Assertion {
            message: "forwarded indices are empty".to_owned(),
        })?;
    let dummys: Vec<CoreIrValue> = (0..=max)
        .map(|_| Arc::new(ForwardedDummy) as CoreIrValue)
        .collect();
    let mut idx_map: HashMap<usize, usize> = HashMap::new();
    for (index, constant) in consts.iter().enumerate() {
        idx_map.insert(core_value_identity(constant), index);
    }
    for (index, dummy) in dummys.iter().enumerate() {
        idx_map.insert(core_value_identity(dummy), consts.len() + index);
    }
    let mut residuals_iter = residuals.iter();
    let mut new_residuals: Vec<CoreIrValue> = Vec::new();
    let mut new_fwds: Vec<Option<usize>> = Vec::with_capacity(fwds.len());
    for fwd in fwds {
        match fwd {
            Some(index) => new_residuals.push(Arc::clone(&dummys[*index])),
            None => new_residuals.push(
                residuals_iter
                    .next()
                    .ok_or_else(|| JaxprError::Assertion {
                        message: "forwarded residuals underflow".to_owned(),
                    })?
                    .clone(),
            ),
        }
    }
    if residuals_iter.next().is_some() {
        return Err(JaxprError::Assertion {
            message: "forwarded residuals overflow".to_owned(),
        });
    }
    for residual in &new_residuals {
        new_fwds.push(idx_map.get(&core_value_identity(residual)).copied());
    }
    let kept_residuals = new_residuals
        .into_iter()
        .filter(|residual| !idx_map.contains_key(&core_value_identity(residual)))
        .collect();
    Ok((new_fwds, kept_residuals))
}

/// Source `partial_eval_jaxpr_nounits_fwd`: unzip a jaxpr into known and
/// unknown parts, optionally forwarding known-input residuals.
pub fn partial_eval_jaxpr_nounits_fwd(
    jaxpr: &Jaxpr,
    unknowns: &[bool],
    instantiate: Instantiate,
    fwd: FwdSpec,
    provider: &dyn PartialEvalEvalRuntime,
) -> Result<PartialEvalJaxprFwdResult, JaxprError> {
    let in_avals = jaxpr.in_avals();
    if unknowns.len() != in_avals.len() {
        return Err(JaxprError::Assertion {
            message: format!(
                "unknowns mask length {} does not match {} invars",
                unknowns.len(),
                in_avals.len()
            ),
        });
    }
    let consts = jaxpr
        .consts()
        .read()
        .expect("Jaxpr consts lock poisoned")
        .clone();
    let dbg = jaxpr.debug_info().with_unknown_names();
    let known_avals: Vec<AbstractValueRef> = in_avals
        .iter()
        .zip(unknowns.iter())
        .filter_map(|(aval, unknown)| (!*unknown).then_some(aval.clone()))
        .collect();
    let fwd_spec = fwd;

    let cell: RefCell<Option<TracedUnknownSplit>> = RefCell::new(None);

    let (jaxpr_known_open, _known_out_avals, known_consts) = trace_to_jaxpr_dynamic(
        |_dyn_trace, known_args| {
            let mut pvals = Vec::with_capacity(in_avals.len());
            let mut known_index = 0;
            for (aval, unknown) in in_avals.iter().zip(unknowns.iter()) {
                if *unknown {
                    pvals.push(PartialVal::unknown(aval.clone()));
                } else {
                    pvals.push(PartialVal::known(Arc::clone(&known_args[known_index])));
                    known_index += 1;
                }
            }
            let sub = trace_to_subjaxpr_nounits_fwd(
                |trace, args| {
                    let values: Vec<CoreIrValue> =
                        args.into_iter().map(jaxpr_value_to_core).collect();
                    let mut eval_provider = KnownBindingProvider {
                        trace,
                        runtime: provider,
                    };
                    let outs = core::eval_jaxpr(jaxpr, &consts, &values, true, &mut eval_provider)?;
                    Ok(outs.into_iter().map(JaxprValue::Known).collect())
                },
                TraceTag::new(),
                dbg.clone(),
                instantiate.clone(),
                &pvals,
                provider,
                provider,
            )?;
            let out_unknowns: Vec<bool> =
                sub.out_pvals.iter().map(|pval| !pval.is_known()).collect();
            let jaxpr_unknown = convert_constvars_jaxpr(&sub.jaxpr)?;
            let mut fwds = sub.fwds.clone();
            let mut residuals = sub.pruned_consts.clone();
            match &fwd_spec {
                FwdSpec::All(false) => {
                    let mut iter = residuals.into_iter();
                    let mut replaced = Vec::with_capacity(fwds.len());
                    for fwd in &fwds {
                        match fwd {
                            Some(index) => replaced.push(Arc::clone(&known_args[*index])),
                            None => {
                                replaced.push(iter.next().ok_or_else(|| JaxprError::Assertion {
                                    message: "forwarded residuals underflow".to_owned(),
                                })?)
                            }
                        }
                    }
                    residuals = replaced;
                    fwds = vec![None; fwds.len()];
                }
                FwdSpec::All(true) => {}
                FwdSpec::PerInput(mask) => {
                    if mask.len() != known_args.len() {
                        return Err(JaxprError::Assertion {
                            message: format!(
                                "fwd mask length {} does not match {} known inputs",
                                mask.len(),
                                known_args.len()
                            ),
                        });
                    }
                    let mut iter = residuals.into_iter();
                    let mut new_residuals = Vec::new();
                    let mut new_fwds = Vec::new();
                    for fwd in &fwds {
                        match fwd {
                            None => {
                                new_residuals.push(iter.next().ok_or_else(|| {
                                    JaxprError::Assertion {
                                        message: "forwarded residuals underflow".to_owned(),
                                    }
                                })?);
                                new_fwds.push(None);
                            }
                            Some(index) => {
                                if mask[*index] {
                                    new_fwds.push(Some(*index));
                                } else {
                                    new_residuals.push(Arc::clone(&known_args[*index]));
                                    new_fwds.push(None);
                                }
                            }
                        }
                    }
                    if iter.next().is_some() {
                        return Err(JaxprError::Assertion {
                            message: "forwarded residuals overflow".to_owned(),
                        });
                    }
                    residuals = new_residuals;
                    fwds = new_fwds;
                }
            }
            let (fwds, residuals) = include_consts_in_fwds(&consts, &fwds, &residuals)?;
            let res_avals = residuals
                .iter()
                .map(|residual| typeof_value(provider, residual))
                .collect::<Result<Vec<_>, _>>()
                .map_err(JaxprError::Core)?;
            cell.replace(Some((out_unknowns, jaxpr_unknown, res_avals, fwds)));
            let mut outs = Vec::new();
            for pval in &sub.out_pvals {
                if let Some(known) = pval.get_known() {
                    outs.push(known);
                }
            }
            outs.extend(residuals);
            Ok(outs)
        },
        &known_avals,
        None,
        false,
        false,
        dbg.clone(),
        None,
        provider,
        provider,
    )?;

    let (out_unknowns, jaxpr_unknown, res_avals, fwds) =
        cell.into_inner().ok_or_else(|| JaxprError::Assertion {
            message: "partial_eval_jaxpr_nounits_fwd tracing did not run".to_owned(),
        })?;
    let jaxpr_known = if known_consts.is_empty() {
        jaxpr_known_open
    } else {
        jaxpr_known_open.with_consts(known_consts)?
    };
    if provider.enable_checks() {
        provider
            .check_jaxpr(&jaxpr_known)
            .map_err(JaxprError::Source)?;
        provider
            .check_jaxpr(&jaxpr_unknown)
            .map_err(JaxprError::Source)?;
    }
    Ok(PartialEvalJaxprFwdResult {
        jaxpr_known,
        jaxpr_unknown,
        out_unknowns,
        res_avals,
        fwds,
    })
}

/// Source `partial_eval_jaxpr_nounits`: the non-forwarding wrapper.
pub fn partial_eval_jaxpr_nounits(
    jaxpr: &Jaxpr,
    unknowns: &[bool],
    instantiate: Instantiate,
    provider: &dyn PartialEvalEvalRuntime,
) -> Result<PartialEvalJaxprFwdResult, JaxprError> {
    partial_eval_jaxpr_nounits_fwd(jaxpr, unknowns, instantiate, FwdSpec::All(true), provider)
}

/// Source `trace_to_jaxpr_nocache`: trace a flat callable into a closed jaxpr,
/// returning `(closed_jaxpr, out_avals)`.
///
/// `debug_info` must already carry the caller's result paths; RustTree flattening
/// happens at the API layer above this seam.
#[allow(clippy::too_many_arguments)]
pub fn trace_to_jaxpr_nocache<F>(
    fun: F,
    in_avals: &[AbstractValueRef],
    debug_info: DebugInfo,
    requires_low: bool,
    no_tracing: bool,
    parent_trace: Option<&CoreIrValue>,
    provider: &dyn PartialEvalValueProvider,
    runtime: &dyn PartialEvalRuntime,
) -> Result<(Jaxpr, Vec<AbstractValueRef>), JaxprError>
where
    F: FnOnce(&TraceRef<DynamicJaxprTrace>, &[CoreIrValue]) -> Result<Vec<CoreIrValue>, JaxprError>,
{
    if no_tracing {
        return Err(JaxprError::Source(SourceError::new(
            SourceErrorClass::RuntimeError,
            "re-tracing function <fun> for `jit`, but 'no_tracing' is set",
        )));
    }
    if runtime.enable_checks() {
        debug_info
            .try_assert_arg_names(in_avals.len())
            .map_err(JaxprError::Source)?;
    }
    let trace = DynamicJaxprTrace::new(
        Some(debug_info.clone()),
        parent_trace.cloned(),
        requires_low,
        false,
    );
    let src = runtime.current_source_info();
    let mut in_tracers = Vec::with_capacity(in_avals.len());
    for aval in in_avals {
        if requires_low {
            let lo_avals = aval.lo_ty();
            let mut lo_tracers = Vec::with_capacity(lo_avals.len());
            for lo_aval in lo_avals {
                lo_tracers
                    .push(Arc::new(dynamic_new_arg(&trace, lo_aval, src.clone())) as CoreIrValue);
            }
            in_tracers.push(aval.raise_val(&lo_tracers).map_err(JaxprError::Core)?);
        } else {
            in_tracers
                .push(Arc::new(dynamic_new_arg(&trace, aval.clone(), src.clone())) as CoreIrValue);
        }
    }
    let _active = push_active_dynamic_trace(Some(trace.clone()));
    let ans = fun(&trace, &in_tracers)?;
    for value in &ans {
        if typeof_value(provider, value).is_err() {
            return Err(JaxprError::Core(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                format!(
                    "function {} traced for {} returned a value which is not a valid JAX type",
                    debug_info.func_src_info(),
                    debug_info.traced_for()
                ),
            ))));
        }
    }
    let out_avals: Vec<AbstractValueRef> = ans
        .iter()
        .map(|value| typeof_value(provider, value))
        .collect::<Result<_, _>>()
        .map_err(JaxprError::Core)?;

    let mut out_tracers = Vec::new();
    if requires_low {
        for (aval, value) in out_avals.iter().zip(ans.iter()) {
            for lo_value in aval
                .lower_val(Arc::clone(value))
                .map_err(JaxprError::Core)?
            {
                out_tracers.push(
                    dynamic_to_jaxpr_tracer(
                        &trace,
                        DynamicJaxprValue::Known(lo_value),
                        src.clone(),
                        provider,
                    )
                    .map_err(JaxprError::Core)?,
                );
            }
        }
    } else {
        for value in &ans {
            out_tracers.push(
                dynamic_to_jaxpr_tracer(
                    &trace,
                    DynamicJaxprValue::Known(Arc::clone(value)),
                    src.clone(),
                    provider,
                )
                .map_err(JaxprError::Core)?,
            );
        }
    }
    let (jaxpr_raw, consts) = trace.owner().to_jaxpr(&out_tracers, debug_info, runtime)?;
    trace.owner().invalidate();
    let jaxpr = if consts.is_empty() {
        jaxpr_raw
    } else {
        jaxpr_raw.with_consts(consts)?
    };
    if runtime.enable_checks() {
        runtime.check_jaxpr(&jaxpr).map_err(JaxprError::Source)?;
    }
    Ok((jaxpr, out_avals))
}

/// Result tuple of a policy-driven partial-evaluation rule.
pub struct PartialEvalCustomResult {
    pub known_eqn: Option<JaxprEqn>,
    pub staged_eqn: Option<JaxprEqn>,
    pub unks_out: Vec<bool>,
    pub inst_out: Vec<bool>,
    pub residuals: Vec<Var>,
}

/// Rule registered for one primitive during policy-driven partial evaluation.
pub type PartialEvalCustomRule = Arc<
    dyn Fn(
            &crate::_src::ad_checkpoint::RematPolicy,
            &[bool],
            &[bool],
            &JaxprEqn,
        ) -> Result<PartialEvalCustomResult, CoreIrError>
        + Send
        + Sync,
>;

static PARTIAL_EVAL_CUSTOM_RULES: LazyLock<RwLock<HashMap<usize, PartialEvalCustomRule>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

pub fn register_partial_eval_custom_rule(prim: &Primitive, rule: PartialEvalCustomRule) {
    PARTIAL_EVAL_CUSTOM_RULES
        .write()
        .expect("partial_eval_jaxpr_custom_rules lock poisoned")
        .insert(prim.allocation_id(), rule);
}

pub fn get_partial_eval_custom_rule(prim: &PrimitiveRef) -> Option<PartialEvalCustomRule> {
    PARTIAL_EVAL_CUSTOM_RULES
        .read()
        .expect("partial_eval_jaxpr_custom_rules lock poisoned")
        .get(&prim.allocation_id())
        .cloned()
}

/// Output of [`partial_eval_jaxpr_stateful`].
pub struct PartialEvalCustomOutput {
    pub jaxpr_known: Jaxpr,
    pub jaxpr_staged: Jaxpr,
    pub out_unknowns: Vec<bool>,
    pub out_inst: Vec<bool>,
    pub num_res: usize,
    pub num_res_ref: usize,
}

#[derive(Default)]
struct CustomEnv {
    // Variables are hashed by allocation identity: their aval lives behind a
    // lock, so the `Var` value itself is not a stable map key.
    values: HashMap<usize, (bool, bool)>,
    residuals: Vec<Var>,
    residual_set: HashSet<usize>,
    residual_refs: Vec<Var>,
    residual_ref_set: HashSet<usize>,
}

impl CustomEnv {
    fn read(&self, atom: &Atom) -> Result<(bool, bool), JaxprError> {
        match atom {
            Atom::Var(var) => self
                .values
                .get(&var.allocation_id())
                .copied()
                .ok_or_else(|| JaxprError::Assertion {
                    message: "partial_eval_jaxpr_custom read of an unbound variable".to_owned(),
                }),
            Atom::Literal(_) => Ok((false, true)),
        }
    }

    fn write(&mut self, unknown: bool, instantiated: bool, var: &Var) -> Result<(), JaxprError> {
        if unknown && !instantiated {
            return Err(JaxprError::Assertion {
                message: "partial_eval_jaxpr_custom cannot write (unknown, not instantiated)"
                    .to_owned(),
            });
        }
        self.values
            .insert(var.allocation_id(), (unknown, instantiated));
        Ok(())
    }

    fn ensure_instantiated(&mut self, instantiated: bool, atom: &Atom) {
        if let Atom::Var(var) = atom
            && !instantiated
            && self.residual_set.insert(var.allocation_id())
        {
            self.residuals.push(var.clone());
        }
    }

    fn add_residual(&mut self, var: &Var, is_ref: bool) {
        if is_ref {
            if self.residual_ref_set.insert(var.allocation_id()) {
                self.residual_refs.push(var.clone());
            }
        } else if self.residual_set.insert(var.allocation_id()) {
            self.residuals.push(var.clone());
        }
    }
}

fn atom_avals(eqn: &JaxprEqn) -> Vec<AbstractValueRef> {
    eqn.invars()
        .read()
        .expect("Jaxpr eqn invars lock poisoned")
        .iter()
        .map(Atom::aval)
        .collect()
}

/// Source `partial_eval_jaxpr_stateful`: split a jaxpr into known and staged
/// parts using a remat policy, returning residual counts.
#[allow(clippy::too_many_arguments)]
pub fn partial_eval_jaxpr_stateful(
    jaxpr: &Jaxpr,
    in_unknowns: &[bool],
    in_inst: &[bool],
    ensure_out_unknowns: &[bool],
    ensure_out_inst: &[bool],
    saveable: Option<&crate::_src::ad_checkpoint::RematPolicy>,
    runtime: &dyn PartialEvalRuntime,
) -> Result<PartialEvalCustomOutput, JaxprError> {
    let invars = jaxpr
        .invars()
        .read()
        .expect("Jaxpr invars lock poisoned")
        .clone();
    let constvars = jaxpr
        .constvars()
        .read()
        .expect("Jaxpr constvars lock poisoned")
        .clone();
    let outvars = jaxpr
        .outvars()
        .read()
        .expect("Jaxpr outvars lock poisoned")
        .clone();
    let eqns = jaxpr
        .eqns()
        .read()
        .expect("Jaxpr eqns lock poisoned")
        .clone();
    if in_unknowns.len() != invars.len()
        || in_inst.len() != invars.len()
        || ensure_out_unknowns.len() != outvars.len()
        || ensure_out_inst.len() != outvars.len()
    {
        return Err(JaxprError::Assertion {
            message: "partial_eval_jaxpr_stateful mask lengths do not match the jaxpr".to_owned(),
        });
    }
    let default_policy = crate::_src::ad_checkpoint::everything_saveable();
    let policy = saveable.unwrap_or(&default_policy);

    let mut env = CustomEnv::default();
    for (var, (unknown, instantiated)) in invars.iter().zip(in_unknowns.iter().zip(in_inst.iter()))
    {
        env.write(*unknown, *instantiated, var)?;
    }
    for var in &constvars {
        env.write(false, true, var)?;
    }

    let mut known_eqns = Vec::new();
    let mut staged_eqns = Vec::new();
    for eqn in &eqns {
        let mut unks_in = Vec::new();
        let mut inst_in = Vec::new();
        for atom in eqn
            .invars()
            .read()
            .expect("Jaxpr eqn invars lock poisoned")
            .iter()
        {
            let (unknown, instantiated) = env.read(atom)?;
            unks_in.push(unknown);
            inst_in.push(instantiated);
        }
        let outvars_eqn = eqn
            .outvars()
            .read()
            .expect("Jaxpr eqn outvars lock poisoned")
            .clone();
        if let Some(rule) = get_partial_eval_custom_rule(&eqn.primitive()) {
            let result = rule(policy, &unks_in, &inst_in, eqn).map_err(JaxprError::Core)?;
            if let Some(known) = result.known_eqn {
                known_eqns.push(known);
            }
            if let Some(staged) = result.staged_eqn {
                staged_eqns.push(staged);
            }
            for residual in &result.residuals {
                let is_ref = residual.aval().ref_parts().is_some();
                env.add_residual(residual, is_ref);
            }
            for (var, (unknown, instantiated)) in outvars_eqn
                .iter()
                .zip(result.unks_out.iter().zip(result.inst_out.iter()))
            {
                env.write(*unknown, *instantiated, var)?;
            }
        } else if unks_in.iter().any(|unknown| *unknown) {
            let mut inputs = Vec::with_capacity(outvars_eqn.len());
            for (atom, instantiated) in eqn
                .invars()
                .read()
                .expect("Jaxpr eqn invars lock poisoned")
                .iter()
                .zip(inst_in.iter())
            {
                env.ensure_instantiated(*instantiated, atom);
                inputs.push(atom.clone());
            }
            staged_eqns.push(eqn.replace(core::JaxprEqnReplacement {
                invars: Some(inputs),
                ..core::JaxprEqnReplacement::default()
            }));
            for var in &outvars_eqn {
                env.write(true, true, var)?;
            }
        } else {
            known_eqns.push(eqn.clone());
            let avals = atom_avals(eqn);
            let decision = ensure_enum(policy(&crate::_src::ad_checkpoint::PolicyCall {
                primitive: &eqn.primitive(),
                avals: &avals,
                params: &eqn.params(),
            }));
            let effectful = !eqn.effects().is_empty();
            match decision {
                _ if effectful || matches!(decision, RematCases::Saveable) => {
                    // Effectful primitives run once in the known jaxpr and their
                    // outputs stay available there.
                    for var in &outvars_eqn {
                        env.write(false, false, var)?;
                    }
                }
                RematCases::Offloadable { .. } => {
                    return Err(JaxprError::Core(CoreIrError::Source(SourceError::new(
                        SourceErrorClass::ProviderError,
                        "remat offload requires the untranslated device_put lowering",
                    ))));
                }
                RematCases::Recompute => {
                    let mut inputs = Vec::with_capacity(outvars_eqn.len());
                    for (atom, instantiated) in eqn
                        .invars()
                        .read()
                        .expect("Jaxpr eqn invars lock poisoned")
                        .iter()
                        .zip(inst_in.iter())
                    {
                        env.ensure_instantiated(*instantiated, atom);
                        inputs.push(atom.clone());
                    }
                    staged_eqns.push(eqn.replace(core::JaxprEqnReplacement {
                        invars: Some(inputs),
                        ..core::JaxprEqnReplacement::default()
                    }));
                    for var in &outvars_eqn {
                        env.write(false, true, var)?;
                    }
                }
                RematCases::Saveable => unreachable!("handled by the guard arm"),
            }
        }
    }

    let mut out_unknowns = Vec::with_capacity(outvars.len());
    let mut out_inst = Vec::with_capacity(outvars.len());
    for atom in &outvars {
        let (unknown, instantiated) = env.read(atom)?;
        out_unknowns.push(unknown);
        out_inst.push(instantiated);
    }
    for (unknown, ensure) in out_unknowns.iter_mut().zip(ensure_out_unknowns.iter()) {
        *unknown |= *ensure;
    }
    for (instantiated, ensure) in out_inst.iter_mut().zip(ensure_out_inst.iter()) {
        *instantiated |= *ensure;
    }
    for ((atom, instantiated), ensure) in outvars
        .iter()
        .zip(out_inst.iter())
        .zip(ensure_out_inst.iter())
    {
        if *ensure {
            env.ensure_instantiated(*instantiated, atom);
        }
    }

    let ins_known: Vec<Var> = invars
        .iter()
        .zip(in_unknowns.iter())
        .filter_map(|(var, unknown)| (!*unknown).then_some(var.clone()))
        .collect();
    let outs_known: Vec<Atom> = outvars
        .iter()
        .zip(out_unknowns.iter())
        .filter_map(|(atom, unknown)| (!*unknown).then_some(atom.clone()))
        .collect();
    let ins_known_set: HashSet<usize> = ins_known.iter().map(Var::allocation_id).collect();
    let mut non_input_refs = Vec::new();
    for residual in &env.residual_refs {
        if !ins_known_set.contains(&residual.allocation_id()) {
            non_input_refs.push(residual.clone());
        }
    }
    let mut ins_known_and_refs = ins_known.clone();
    ins_known_and_refs.extend(non_input_refs.iter().cloned());
    let mut known_outvars = outs_known;
    known_outvars.extend(env.residuals.iter().cloned().map(Atom::Var));
    let known_effects =
        make_jaxpr_effects(&constvars, &ins_known_and_refs, &known_outvars, &known_eqns)?;
    let jaxpr_known = jaxpr.replace(
        runtime,
        JaxprReplacement {
            invars: Some(Some(ins_known_and_refs)),
            outvars: Some(Some(known_outvars)),
            eqns: Some(Some(known_eqns)),
            effects: Some(known_effects),
            debug_info: Some(jaxpr.debug_info().with_unknown_names()),
            ..JaxprReplacement::default()
        },
    )?;
    if runtime.enable_checks() {
        runtime
            .check_jaxpr(&jaxpr_known)
            .map_err(JaxprError::Source)?;
    }

    // Source `partition_list(inst_in, invars)[1]`: the staged side binds the
    // inputs marked instantiated (`in_inst == true`).
    let ins_staged: Vec<Var> = invars
        .iter()
        .zip(in_inst.iter())
        .filter_map(|(var, instantiated)| (*instantiated).then_some(var.clone()))
        .collect();
    let outs_staged: Vec<Atom> = outvars
        .iter()
        .zip(out_inst.iter())
        .filter_map(|(atom, instantiated)| (*instantiated).then_some(atom.clone()))
        .collect();
    let mut staged_invars = env.residuals.clone();
    staged_invars.extend(non_input_refs.iter().cloned());
    staged_invars.extend(ins_staged);
    let staged_effects =
        make_jaxpr_effects(&constvars, &staged_invars, &outs_staged, &staged_eqns)?;
    let jaxpr_staged = jaxpr.replace(
        runtime,
        JaxprReplacement {
            invars: Some(Some(staged_invars)),
            outvars: Some(Some(outs_staged)),
            eqns: Some(Some(staged_eqns)),
            effects: Some(staged_effects),
            debug_info: Some(jaxpr.debug_info().with_unknown_names()),
            ..JaxprReplacement::default()
        },
    )?;
    if runtime.enable_checks() {
        runtime
            .check_jaxpr(&jaxpr_staged)
            .map_err(JaxprError::Source)?;
    }

    Ok(PartialEvalCustomOutput {
        jaxpr_known,
        jaxpr_staged,
        out_unknowns,
        out_inst,
        num_res: env.residuals.len(),
        num_res_ref: non_input_refs.len(),
    })
}

/// Source `partial_eval_jaxpr_custom`: the stateful split, rejecting residual
/// refs (the source raises `ValueError` for stateful jaxprs).
pub fn partial_eval_jaxpr_custom(
    jaxpr: &Jaxpr,
    in_unknowns: &[bool],
    in_inst: &[bool],
    ensure_out_unknowns: &[bool],
    ensure_out_inst: &[bool],
    saveable: Option<&crate::_src::ad_checkpoint::RematPolicy>,
    runtime: &dyn PartialEvalRuntime,
) -> Result<PartialEvalCustomOutput, JaxprError> {
    let out = partial_eval_jaxpr_stateful(
        jaxpr,
        in_unknowns,
        in_inst,
        ensure_out_unknowns,
        ensure_out_inst,
        saveable,
        runtime,
    )?;
    if out.num_res_ref != 0 {
        return Err(JaxprError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "Cannot use `partial_eval_jaxpr_custom` with stateful jaxprs.",
        )));
    }
    Ok(out)
}

/// Updates the known/staged primitive params after a nested split.
pub type ParamsUpdater = Arc<
    dyn Fn(
            &[bool],
            &[bool],
            &[bool],
            &[bool],
            usize,
            JaxprParams,
            JaxprParams,
        ) -> Result<(JaxprParams, JaxprParams), CoreIrError>
        + Send
        + Sync,
>;

/// Source `ResAvalUpdater`.
pub type ResAvalUpdater = dyn Fn(&JaxprParams, AbstractValueRef) -> AbstractValueRef;

/// Source `_default_res_aval_updater`.
pub fn default_res_aval_updater(_params: &JaxprParams, aval: AbstractValueRef) -> AbstractValueRef {
    aval
}

/// Identity params updater for callers that need no param rewriting.
pub fn identity_params_updater() -> ParamsUpdater {
    Arc::new(|_, _, _, _, _, known, staged| Ok((known, staged)))
}

fn read_jaxpr_param(eqn: &JaxprEqn, name: &str) -> Result<Jaxpr, CoreIrError> {
    let value = eqn
        .params()
        .read()
        .expect("JaxprParams lock poisoned")
        .get(name)
        .cloned();
    value
        .and_then(|value| value.downcast_ref::<Jaxpr>().cloned())
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                format!("partial-eval rule requires a `{name}` jaxpr parameter"),
            ))
        })
}

fn with_jaxpr_param(params: &JaxprParams, name: &str, jaxpr: Jaxpr) -> JaxprParams {
    let mut map = params.read().expect("JaxprParams lock poisoned").clone();
    map.insert(name.to_owned(), Arc::new(jaxpr) as CoreIrValue);
    Arc::new(RwLock::new(map))
}

/// Source `call_partial_eval_custom_rule`: split a jaxpr-parameter primitive
/// into known/staged equations and thread residuals between them.
#[allow(clippy::too_many_arguments)]
pub fn call_partial_eval_custom_rule(
    jaxpr_param_name: &str,
    params_updater: &ParamsUpdater,
    saveable: &crate::_src::ad_checkpoint::RematPolicy,
    unks_in: &[bool],
    inst_in: &[bool],
    eqn: &JaxprEqn,
    res_aval: Option<&ResAvalUpdater>,
    runtime: &dyn PartialEvalRuntime,
) -> Result<PartialEvalCustomResult, CoreIrError> {
    let jaxpr = read_jaxpr_param(eqn, jaxpr_param_name)?;
    let invars = eqn
        .invars()
        .read()
        .expect("Jaxpr eqn invars lock poisoned")
        .clone();
    let outvars = eqn
        .outvars()
        .read()
        .expect("Jaxpr eqn outvars lock poisoned")
        .clone();
    let split = partial_eval_jaxpr_custom(
        &jaxpr,
        unks_in,
        inst_in,
        &vec![false; outvars.len()],
        &vec![false; outvars.len()],
        Some(saveable),
        runtime,
    )
    .map_err(|error| match error {
        JaxprError::Core(error) => error,
        other => CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            other.to_string(),
        )),
    })?;
    let (ins_known, _) = util::partition_list(unks_in, &invars).map_err(|error| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            error.to_string(),
        ))
    })?;
    let (out_binders_known, _) =
        util::partition_list(&split.out_unknowns, &outvars).map_err(|error| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::AssertionError,
                error.to_string(),
            ))
        })?;
    let (_, ins_staged) = util::partition_list(inst_in, &invars).map_err(|error| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            error.to_string(),
        ))
    })?;
    let (_, out_binders_staged) =
        util::partition_list(&split.out_inst, &outvars).map_err(|error| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::AssertionError,
                error.to_string(),
            ))
        })?;
    let params_known = with_jaxpr_param(&eqn.params(), jaxpr_param_name, split.jaxpr_known.clone());
    let params_staged =
        with_jaxpr_param(&eqn.params(), jaxpr_param_name, split.jaxpr_staged.clone());
    let not_unks_out: Vec<bool> = split.out_unknowns.iter().map(|unknown| !unknown).collect();
    let (params_known, params_staged) = params_updater(
        unks_in,
        inst_in,
        &not_unks_out,
        &split.out_inst,
        split.num_res,
        params_known,
        params_staged,
    )?;
    let residual_avals: Vec<AbstractValueRef> = split
        .jaxpr_staged
        .invars()
        .read()
        .expect("Jaxpr invars lock poisoned")
        .iter()
        .take(split.num_res)
        .map(|var| match res_aval {
            Some(updater) => updater(&params_known, var.aval()),
            None => default_res_aval_updater(&params_known, var.aval()),
        })
        .collect();
    let residuals: Vec<Var> = residual_avals
        .into_iter()
        .map(Var::from_abstract_value)
        .collect();

    let mut known_invars = ins_known.clone();
    let mut known_outvars = out_binders_known.clone();
    known_outvars.extend(residuals.iter().cloned());
    let known_effects = core::eqn_effects(&split.jaxpr_known, &known_invars);
    let eqn_known = new_jaxpr_eqn(
        std::mem::take(&mut known_invars),
        known_outvars,
        eqn.primitive(),
        params_known,
        known_effects,
        Some(runtime.current_source_info()),
        runtime
            .current_jaxpr_eqn_context()
            .map_err(CoreIrError::Source)?,
    );

    let mut staged_invars: Vec<Atom> = residuals.iter().cloned().map(Atom::Var).collect();
    staged_invars.extend(ins_staged.clone());
    let staged_effects = core::eqn_effects(&split.jaxpr_staged, &staged_invars);
    let eqn_staged = new_jaxpr_eqn(
        staged_invars,
        out_binders_staged,
        eqn.primitive(),
        params_staged,
        staged_effects,
        Some(runtime.current_source_info()),
        runtime
            .current_jaxpr_eqn_context()
            .map_err(CoreIrError::Source)?,
    );

    let mut new_vars: Vec<Var> = invars
        .iter()
        .zip(inst_in.iter())
        .filter_map(|(atom, instantiated)| match atom {
            Atom::Var(var) if !instantiated => Some(var.clone()),
            _ => None,
        })
        .collect();
    new_vars.extend(residuals);
    Ok(PartialEvalCustomResult {
        known_eqn: Some(eqn_known),
        staged_eqn: Some(eqn_staged),
        unks_out: split.out_unknowns,
        inst_out: split.out_inst,
        residuals: new_vars,
    })
}

