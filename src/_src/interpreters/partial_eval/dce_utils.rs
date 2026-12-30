use super::*;

/// Source `prune_jaxpr_outputs`: drop outputs whose `used_outputs` entry is
/// false, filtering `debug_info.result_paths` alongside.
pub fn prune_jaxpr_outputs(
    runtime: &dyn PartialEvalRuntime,
    jaxpr: &Jaxpr,
    used_outputs: &[bool],
) -> Result<Jaxpr, JaxprError> {
    let outvars = jaxpr
        .outvars()
        .read()
        .expect("Jaxpr outvars lock poisoned")
        .clone();
    if outvars.len() != used_outputs.len() {
        return Err(JaxprError::Assertion {
            message: format!(
                "prune_jaxpr_outputs mask length {} does not match {} outvars",
                used_outputs.len(),
                outvars.len()
            ),
        });
    }
    let kept: Vec<Atom> = outvars
        .into_iter()
        .zip(used_outputs.iter())
        .filter_map(|(atom, keep)| keep.then_some(atom))
        .collect();
    let dbg = jaxpr.debug_info();
    let result_paths = match dbg.filter_result_paths(used_outputs) {
        Some(paths) => ResultPaths::Known(paths.into()),
        None => ResultPaths::Unknown,
    };
    let new_dbg = dbg.replace(crate::_src::linear_util::DebugInfoReplacement {
        result_paths: Some(result_paths),
        ..crate::_src::linear_util::DebugInfoReplacement::default()
    });
    let pruned = jaxpr.replace(
        runtime,
        JaxprReplacement {
            outvars: Some(Some(kept)),
            debug_info: Some(new_dbg),
            ..JaxprReplacement::default()
        },
    )?;
    if runtime.enable_checks() {
        runtime.check_jaxpr(&pruned).map_err(JaxprError::Source)?;
    }
    Ok(pruned)
}

/// Source `dedup_jaxpr_outputs`: prune duplicate outputs, mapping each original
/// output position to the kept position (or `None` when it is a fresh value).
pub fn dedup_jaxpr_outputs(
    runtime: &dyn PartialEvalRuntime,
    jaxpr: &Jaxpr,
    num_kept_prefix: usize,
    fwdable_prefix: Option<&[bool]>,
) -> Result<(Jaxpr, Vec<Option<usize>>), JaxprError> {
    let outvars = jaxpr
        .outvars()
        .read()
        .expect("Jaxpr outvars lock poisoned")
        .clone();
    if num_kept_prefix > outvars.len() {
        return Err(JaxprError::Assertion {
            message: "num_kept_prefix exceeds jaxpr outvars".to_owned(),
        });
    }
    let fwdable: Vec<bool> = match fwdable_prefix {
        Some(flags) => {
            if flags.len() != num_kept_prefix {
                return Err(JaxprError::Assertion {
                    message: format!(
                        "fwdable_prefix length {} does not match num_kept_prefix {}",
                        flags.len(),
                        num_kept_prefix
                    ),
                });
            }
            flags.to_vec()
        }
        None => vec![true; num_kept_prefix],
    };
    let mut kept: Vec<Atom> = outvars[..num_kept_prefix].to_vec();
    let mut out_fwd: Vec<Option<usize>> = vec![None; num_kept_prefix];
    for atom in &outvars[num_kept_prefix..] {
        let found = kept.iter().enumerate().find_map(|(index, candidate)| {
            let eligible = index >= num_kept_prefix || fwdable[index];
            (eligible && candidate == atom).then_some(index)
        });
        match found {
            Some(index) => out_fwd.push(Some(index)),
            None => {
                out_fwd.push(None);
                kept.push(atom.clone());
            }
        }
    }
    let used: Vec<bool> = out_fwd.iter().map(Option::is_none).collect();
    let pruned = prune_jaxpr_outputs(runtime, jaxpr, &used)?;
    Ok((pruned, out_fwd))
}

/// Source `close_jaxpr`: since 0.12.1 merged `Jaxpr` and `ClosedJaxpr`, every
/// jaxpr is already closed (constvars are the inputs with attached consts).
pub fn close_jaxpr(jaxpr: Jaxpr) -> Jaxpr {
    jaxpr
}

/// Source `_move_to_front`, using the shared strict sequence partition helper.
///
/// The source calls `safe_zip` independently for each sequence. Keeping this
/// as a result-returning helper preserves that phase and avoids Rust's
/// truncating iterator `zip` silently dropping a binder or mask entry.
pub fn _move_to_front<T: Clone>(items: &[T], to_move: &[bool]) -> Result<Vec<T>, JaxprError> {
    if items.len() != to_move.len() {
        let relation = if to_move.len() < items.len() {
            "shorter"
        } else {
            "longer"
        };
        return Err(JaxprError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("safe_zip() argument 2 is {relation} than argument 1"),
        )));
    }
    let (kept, moved) =
        util::partition_list(to_move, items).map_err(|error| JaxprError::Assertion {
            message: error.to_string(),
        })?;
    Ok(moved.into_iter().chain(kept).collect())
}

/// Source `_move_binders_to_front`: the cached body used by the public helper.
///
/// Rust currently has no weak-reference LRU equivalent for Jaxpr handles, so
/// caching remains an explicit frontier; the body itself retains the source
/// validation, two independent sequence passes, and replacement semantics.
pub fn _move_binders_to_front(
    runtime: &dyn JaxprConstructionRuntime,
    jaxpr: &Jaxpr,
    to_move: &[bool],
) -> Result<Jaxpr, JaxprError> {
    let in_avals = jaxpr.in_avals();
    if in_avals.len() != to_move.len() {
        return Err(JaxprError::Assertion {
            message: String::new(),
        });
    }
    let invars = jaxpr
        .invars()
        .read()
        .expect("Jaxpr invars lock poisoned")
        .clone();
    let new_invars = _move_to_front(&invars, to_move)?;
    let dbg = jaxpr.debug_info();
    let new_arg_names = match dbg.arg_names() {
        None => None,
        Some(names) => Some(_move_to_front(names, to_move)?),
    };
    let new_dbg = dbg.replace(crate::_src::linear_util::DebugInfoReplacement {
        arg_names: Some(new_arg_names),
        ..crate::_src::linear_util::DebugInfoReplacement::default()
    });
    jaxpr.replace(
        runtime,
        JaxprReplacement {
            invars: Some(Some(new_invars)),
            debug_info: Some(new_dbg),
            ..JaxprReplacement::default()
        },
    )
}

/// Source `move_binders_to_front`: move the invars selected by `to_move` to the
/// front, permuting `debug_info.arg_names` alongside them.
pub fn move_binders_to_front(
    runtime: &dyn JaxprConstructionRuntime,
    jaxpr: &Jaxpr,
    to_move: &[bool],
) -> Result<Jaxpr, JaxprError> {
    _move_binders_to_front(runtime, jaxpr, to_move)
}

/// Source `move_binders_to_back`: pad the mask and forward the complement.
pub fn move_binders_to_back(
    runtime: &dyn JaxprConstructionRuntime,
    jaxpr: &Jaxpr,
    to_move: &[bool],
) -> Result<Jaxpr, JaxprError> {
    let invar_count = jaxpr
        .invars()
        .read()
        .expect("Jaxpr invars lock poisoned")
        .len();
    if to_move.len() > invar_count {
        return Err(JaxprError::Assertion {
            message: String::new(),
        });
    }
    let mut padded = to_move.to_vec();
    padded.resize(invar_count, false);
    let inverted: Vec<bool> = padded.iter().map(|mv| !mv).collect();
    _move_binders_to_front(runtime, jaxpr, &inverted)
}
/// Callback result for a source forwarding rule. `None` means that an output
/// is not forwarded; the optional replacement is intentionally ignored by
/// `_jaxpr_forwarding`, matching the source caller.
pub type ForwardingRuleResult = (Vec<Option<BigInt>>, Option<JaxprEqn>);

/// Rule registered for one primitive during Jaxpr forwarding analysis.
pub type ForwardingRule =
    Arc<dyn Fn(&JaxprEqn) -> Result<ForwardingRuleResult, JaxprError> + Send + Sync>;

static FORWARDING_RULES: LazyLock<RwLock<IndexMap<PrimitiveRef, ForwardingRule>>> =
    LazyLock::new(|| RwLock::new(IndexMap::new()));

/// Register or replace the source forwarding rule for a primitive.
pub fn register_forwarding_rule(primitive: &Primitive, rule: ForwardingRule) {
    let old = FORWARDING_RULES
        .write()
        .expect("forwarding_rules lock poisoned")
        .insert(primitive.as_primitive_ref(), rule);
    // A callback can run arbitrary code from Drop. Never run it while holding
    // the registry lock; source dict replacement likewise releases its old
    // value before user code can be re-entered.
    drop(old);
}

/// Remove one source forwarding rule, dropping its callback outside the lock.
pub fn remove_forwarding_rule(primitive: &PrimitiveRef) -> bool {
    let removed = FORWARDING_RULES
        .write()
        .expect("forwarding_rules lock poisoned")
        .shift_remove(primitive);
    let present = removed.is_some();
    drop(removed);
    present
}

/// Clear the mutable source forwarding registry, releasing callbacks outside
/// its lock so destructors may safely re-enter registration.
pub fn clear_forwarding_rules() {
    let old = {
        let mut rules = FORWARDING_RULES
            .write()
            .expect("forwarding_rules lock poisoned");
        std::mem::take(&mut *rules)
    };
    drop(old);
}

/// Snapshot a primitive's forwarding callback before invoking it.
pub fn get_forwarding_rule(primitive: &PrimitiveRef) -> Option<ForwardingRule> {
    FORWARDING_RULES
        .read()
        .expect("forwarding_rules lock poisoned")
        .get(primitive)
        .cloned()
}

fn forwarding_safe_zip_error(left: usize, right: usize) -> JaxprError {
    let relation = if right < left { "shorter" } else { "longer" };
    JaxprError::Source(SourceError::new(
        SourceErrorClass::ValueError,
        format!("safe_zip() argument 2 is {relation} than argument 1"),
    ))
}

fn forwarding_index(index: &BigInt, len: usize) -> Result<usize, JaxprError> {
    let min = BigInt::from(isize::MIN);
    let max = BigInt::from(isize::MAX);
    if index < &min || index > &max {
        return Err(JaxprError::Source(SourceError::new(
            SourceErrorClass::IndexError,
            "cannot fit 'int' into an index-sized integer",
        )));
    }
    let mut normalized = index.clone();
    if normalized.sign() == Sign::Minus {
        normalized += BigInt::from(len);
    }
    let length = BigInt::from(len);
    if normalized.sign() == Sign::Minus || normalized >= length {
        return Err(JaxprError::Source(SourceError::new(
            SourceErrorClass::IndexError,
            "list index out of range",
        )));
    }
    usize::try_from(normalized).map_err(|_| {
        JaxprError::Source(SourceError::new(
            SourceErrorClass::IndexError,
            "list index out of range",
        ))
    })
}

/// Source `_jaxpr_forwarding`: identify outputs forwarded from Jaxpr inputs.
///
/// Equation and callback locks are never held while a user rule runs. The
/// callback receives an equation with prior forwarding substitutions applied;
/// its replacement return value is deliberately ignored by this analysis.
pub fn _jaxpr_forwarding(jaxpr: &Jaxpr) -> Result<Vec<Option<usize>>, JaxprError> {
    let initial_invars = jaxpr
        .invars()
        .read()
        .expect("Jaxpr invars lock poisoned")
        .clone();
    let mut fwds: HashMap<usize, Atom> = initial_invars
        .iter()
        .cloned()
        .map(|var| (var.allocation_id(), Atom::Var(var)))
        .collect();
    let eqns_handle = jaxpr.eqns();
    let mut eqn_index = 0;

    loop {
        let eqn = {
            let eqns = eqns_handle.read().expect("Jaxpr equations lock poisoned");
            eqns.get(eqn_index).cloned()
        };
        let Some(eqn) = eqn else {
            break;
        };
        eqn_index += 1;

        let Some(rule) = get_forwarding_rule(&eqn.primitive()) else {
            continue;
        };
        let original_inputs = eqn
            .invars()
            .read()
            .expect("Jaxpr equation invars lock poisoned")
            .clone();
        let substituted_inputs: Vec<Atom> = original_inputs
            .iter()
            .map(|atom| match atom {
                Atom::Literal(_) => atom.clone(),
                Atom::Var(var) => fwds
                    .get(&var.allocation_id())
                    .cloned()
                    .unwrap_or_else(|| atom.clone()),
            })
            .collect();
        let substituted = eqn.replace(core::JaxprEqnReplacement {
            invars: Some(substituted_inputs),
            ..core::JaxprEqnReplacement::default()
        });
        let (indices, _replacement) = rule(&substituted)?;
        // The rule receives a live shared invars list and may mutate it. Read
        // it only after the callback returns, before applying its indices.
        let substituted_inputs = substituted
            .invars()
            .read()
            .expect("Jaxpr equation invars lock poisoned")
            .clone();
        let outputs = eqn
            .outvars()
            .read()
            .expect("Jaxpr equation outvars lock poisoned")
            .clone();
        if outputs.len() != indices.len() {
            return Err(forwarding_safe_zip_error(outputs.len(), indices.len()));
        }
        for (output, index) in outputs.iter().zip(indices.iter()) {
            let Some(index) = index else {
                continue;
            };
            let index = forwarding_index(index, substituted_inputs.len())?;
            fwds.insert(output.allocation_id(), substituted_inputs[index].clone());
        }
    }

    // The source rebuilds this map after the scan, so live invar reordering is
    // visible and duplicate variables retain their last input index.
    let final_invars = jaxpr
        .invars()
        .read()
        .expect("Jaxpr invars lock poisoned")
        .clone();
    let idxs: HashMap<usize, usize> = final_invars
        .iter()
        .cloned()
        .enumerate()
        .map(|(index, var)| (var.allocation_id(), index))
        .collect();
    let outvars = jaxpr
        .outvars()
        .read()
        .expect("Jaxpr outvars lock poisoned")
        .clone();
    Ok(outvars
        .iter()
        .map(|atom| match atom {
            Atom::Literal(_) => None,
            Atom::Var(var) => match fwds.get(&var.allocation_id()) {
                Some(Atom::Var(forwarded)) => idxs.get(&forwarded.allocation_id()).copied(),
                _ => None,
            },
        })
        .collect())
}
/// Move the leading `invars` selected by `which` after the unselected leading `invars`.
pub fn move_envvars(
    runtime: &dyn JaxprConstructionRuntime,
    jaxpr: &Jaxpr,
    which: &[bool],
) -> Result<Jaxpr, JaxprError> {
    if jaxpr.num_consts() != 0 {
        return Err(JaxprError::Assertion {
            message: "move_envvars requires a jaxpr without attached consts".to_owned(),
        });
    }
    let invars = jaxpr
        .invars()
        .read()
        .expect("Jaxpr invars lock poisoned")
        .clone();
    if which.len() > invars.len() {
        return Err(JaxprError::Assertion {
            message: "which mask length exceeds jaxpr invars".to_owned(),
        });
    }
    let (keep, env) = util::partition_list(which, &invars[..which.len()]).map_err(|error| {
        JaxprError::Assertion {
            message: error.to_string(),
        }
    })?;
    let mut new_invars = Vec::with_capacity(invars.len());
    new_invars.extend(keep);
    new_invars.extend(env);
    new_invars.extend_from_slice(&invars[which.len()..]);
    jaxpr.replace(
        runtime,
        JaxprReplacement {
            invars: Some(Some(new_invars)),
            ..JaxprReplacement::default()
        },
    )
}

/// Detach attached constants from `jaxpr` and return `(detached_jaxpr, consts)`.
pub fn separate_consts(jaxpr: &Jaxpr) -> Result<(Jaxpr, Vec<CoreIrValue>), JaxprError> {
    let consts = jaxpr
        .consts()
        .read()
        .expect("Jaxpr consts lock poisoned")
        .clone();
    Ok((convert_constvars_jaxpr(jaxpr)?, consts))
}

/// Expose constant binders as leading `invars` when `jaxpr` has attached `consts`.
pub fn convert_constvars_jaxpr(jaxpr: &Jaxpr) -> Result<Jaxpr, JaxprError> {
    if jaxpr.num_consts() == 0 {
        Ok(jaxpr.clone())
    } else {
        _detach_consts(jaxpr)
    }
}

fn _detach_consts(jaxpr: &Jaxpr) -> Result<Jaxpr, JaxprError> {
    jaxpr.with_consts(Vec::new())
}

/// Specification of which outputs should be instantiated as unknown tracers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Instantiate {
    All(bool),
    PerOutput(Vec<bool>),
}

impl From<bool> for Instantiate {
    fn from(value: bool) -> Self {
        Self::All(value)
    }
}

impl From<Vec<bool>> for Instantiate {
    fn from(values: Vec<bool>) -> Self {
        Self::PerOutput(values)
    }
}

/// Output tuple returned by `trace_to_subjaxpr_nounits_with_trace`.
pub type SubjaxprOutput = (Vec<JaxprTracer>, Jaxpr, Vec<CoreIrValue>, Vec<JaxprTracer>);

pub fn trace_to_subjaxpr_nounits_with_trace<F>(
    f: F,
    trace: &TraceRef<JaxprTrace>,
    instantiate: Instantiate,
    in_pvals: &[PartialVal],
    debug_info: DebugInfo,
    provider: &dyn PartialEvalValueProvider,
    runtime: &dyn PartialEvalRuntime,
) -> Result<SubjaxprOutput, JaxprError>
where
    F: FnOnce(&TraceRef<JaxprTrace>, Vec<JaxprValue>) -> Result<Vec<JaxprValue>, JaxprError>,
{
    let in_knowns: Vec<bool> = in_pvals.iter().map(PartialVal::is_known).collect();
    let mut in_consts = Vec::new();
    let mut in_tracers = Vec::new();
    for pval in in_pvals {
        if let Some(known) = pval.get_known() {
            in_consts.push(known);
        } else {
            in_tracers.push(new_arg(trace, pval.clone(), provider).map_err(JaxprError::Core)?);
        }
    }
    let merged = util::merge_lists(&in_knowns, &in_tracers, &in_consts).map_err(|error| {
        JaxprError::Assertion {
            message: error.to_string(),
        }
    })?;
    let in_args: Vec<JaxprValue> = merged
        .into_iter()
        .map(|item| match item {
            MergeValue::False(tracer) => JaxprValue::Tracer(tracer),
            MergeValue::True(known) => JaxprValue::Known(known),
        })
        .collect();

    let ans = f(trace, in_args)?;
    let instantiate_mask = match instantiate {
        Instantiate::All(value) => vec![value; ans.len()],
        Instantiate::PerOutput(mask) => {
            if mask.len() != ans.len() {
                return Err(JaxprError::Assertion {
                    message: format!(
                        "instantiate length {} does not match output count {}",
                        mask.len(),
                        ans.len()
                    ),
                });
            }
            mask
        }
    };

    let mut out_tracers = Vec::with_capacity(ans.len());
    for (val, inst) in ans.into_iter().zip(instantiate_mask) {
        let tracer = to_jaxpr_tracer(trace, val, provider).map_err(JaxprError::Core)?;
        if inst {
            out_tracers
                .push(instantiate_const(trace, &tracer, provider).map_err(JaxprError::Core)?);
        } else {
            out_tracers.push(tracer);
        }
    }
    let out_tracers_unknown: Vec<JaxprTracer> = out_tracers
        .iter()
        .filter(|tracer| !tracer.is_known())
        .cloned()
        .collect();
    let effect_handles = trace.owner().effect_handles();
    let (jaxpr, out_consts, env) = tracers_to_jaxpr(
        &in_tracers,
        &out_tracers_unknown,
        &effect_handles,
        debug_info.with_unknown_names(),
        runtime,
    )?;
    Ok((out_tracers, jaxpr, out_consts, env))
}

pub fn trace_to_jaxpr_nounits<F>(
    f: F,
    pvals: &[PartialVal],
    instantiate: Instantiate,
    debug_info: DebugInfo,
    provider: &dyn PartialEvalValueProvider,
    runtime: &dyn PartialEvalRuntime,
) -> Result<(Jaxpr, Vec<PartialVal>, Vec<CoreIrValue>), JaxprError>
where
    F: FnOnce(&TraceRef<JaxprTrace>, Vec<JaxprValue>) -> Result<Vec<JaxprValue>, JaxprError>,
{
    let current_name_stack = runtime.current_name_stack();
    let trace = JaxprTrace::new(None, current_name_stack, TraceTag::new());
    let result = trace_to_subjaxpr_nounits_with_trace(
        f,
        &trace,
        instantiate,
        pvals,
        debug_info,
        provider,
        runtime,
    );
    trace.invalidate();
    let (out_tracers, jaxpr, consts, env) = result?;
    if !env.is_empty() {
        return Err(JaxprError::Assertion {
            message: "trace_to_jaxpr_nounits expected empty env".to_owned(),
        });
    }
    let out_pvals = out_tracers
        .into_iter()
        .map(|tracer| tracer.pval().clone())
        .collect();
    Ok((jaxpr, out_pvals, consts))
}

/// Forwarded residual metadata returned alongside the traced subjaxpr.
pub struct SubjaxprFwdResult {
    pub jaxpr: Jaxpr,
    pub fwds: Vec<Option<usize>>,
    pub out_pvals: Vec<PartialVal>,
    pub pruned_consts: Vec<CoreIrValue>,
    pub env: Vec<JaxprTracer>,
}

pub fn trace_to_subjaxpr_nounits_fwd<F>(
    f: F,
    tag: TraceTag,
    debug_info: DebugInfo,
    instantiate: Instantiate,
    in_pvals: &[PartialVal],
    provider: &dyn PartialEvalValueProvider,
    runtime: &dyn PartialEvalRuntime,
) -> Result<SubjaxprFwdResult, JaxprError>
where
    F: FnOnce(&TraceRef<JaxprTrace>, Vec<JaxprValue>) -> Result<Vec<JaxprValue>, JaxprError>,
{
    let current_name_stack = runtime.current_name_stack();
    let trace = JaxprTrace::new(None, current_name_stack, tag);
    let result = trace_to_subjaxpr_nounits_with_trace(
        f,
        &trace,
        instantiate,
        in_pvals,
        debug_info,
        provider,
        runtime,
    );
    trace.invalidate();
    let (out_tracers, jaxpr, out_consts, env) = result?;
    let out_pvals = out_tracers
        .into_iter()
        .map(|tracer| tracer.pval().clone())
        .collect();

    let in_consts: Vec<CoreIrValue> = in_pvals.iter().filter_map(PartialVal::get_known).collect();
    let mut id_map: IndexMap<usize, usize> = IndexMap::new();
    for (idx, c) in in_consts.iter().enumerate() {
        id_map.insert(Arc::as_ptr(c) as *const () as usize, idx);
    }
    let fwds: Vec<Option<usize>> = out_consts
        .iter()
        .map(|c| id_map.get(&(Arc::as_ptr(c) as *const () as usize)).copied())
        .collect();
    let pruned_consts: Vec<CoreIrValue> = out_consts
        .into_iter()
        .zip(fwds.iter())
        .filter_map(|(c, fwd)| if fwd.is_none() { Some(c) } else { None })
        .collect();

    Ok(SubjaxprFwdResult {
        jaxpr,
        fwds,
        out_pvals,
        pruned_consts,
        env,
    })
}

/// Effect types that do not prevent dead-code elimination of an equation.
#[allow(non_upper_case_globals)]
pub static dceable_effects: EffectTypeSet = EffectTypeSet::new();

/// Custom dead-code elimination rule signature.
pub type DceRule = Arc<
    dyn Fn(&[bool], &[bool], &JaxprEqn) -> Result<(Vec<bool>, Option<JaxprEqn>), JaxprError>
        + Send
        + Sync,
>;

/// Provider seam for reference/effect/rule lookups used by Jaxpr DCE.
pub trait DceProvider: Send + Sync {
    fn is_abstract_ref(&self, _aval: &AbstractValueRef) -> bool {
        false
    }

    fn is_ref_effect_for(&self, _effect: &EffectValue, _var: &Var) -> bool {
        false
    }

    fn has_internal_mutable_array_effect(&self, _effects: &Effects) -> bool {
        false
    }

    fn is_dceable_effect(&self, effect: &EffectValue) -> bool {
        dceable_effects.contains(effect)
    }

    fn custom_dce_rule(&self, _primitive: &PrimitiveRef) -> Option<DceRule> {
        None
    }
}

/// Default DCE provider with no mutable-reference extensions or custom rules.
pub struct DefaultDceProvider;

impl DceProvider for DefaultDceProvider {}

/// Boolean flag or per-element mask (`bool | Sequence[bool]`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BoolOrMask {
    All(bool),
    Mask(Vec<bool>),
}

impl From<bool> for BoolOrMask {
    fn from(value: bool) -> Self {
        Self::All(value)
    }
}

impl From<Vec<bool>> for BoolOrMask {
    fn from(values: Vec<bool>) -> Self {
        Self::Mask(values)
    }
}

fn expand_bool_or_mask(spec: BoolOrMask, len: usize, label: &str) -> Result<Vec<bool>, JaxprError> {
    match spec {
        BoolOrMask::All(flag) => Ok(vec![flag; len]),
        BoolOrMask::Mask(mask) => {
            if mask.len() != len {
                return Err(JaxprError::Assertion {
                    message: format!(
                        "{label} length {} does not match expected {len}",
                        mask.len()
                    ),
                });
            }
            Ok(mask)
        }
    }
}

/// Source `has_effects`: whether `eqn` has effects that prevent it from being DCE'd.
pub fn has_effects(eqn: &JaxprEqn, live_ins: Option<&[bool]>, provider: &dyn DceProvider) -> bool {
    let effs = eqn.effects();
    let Some(live_ins) = live_ins else {
        return effs.iter().any(|eff| !provider.is_dceable_effect(eff));
    };
    if live_ins.iter().all(|&live| live) {
        return effs.iter().any(|eff| !provider.is_dceable_effect(eff));
    }
    let invars = eqn.invars();
    let invars_guard = invars.read().expect("JaxprEqn invars lock poisoned");
    let dead: Vec<Var> = invars_guard
        .iter()
        .zip(live_ins.iter().copied())
        .filter_map(|(atom, live)| match atom {
            Atom::Var(var) if !live => Some(var.clone()),
            _ => None,
        })
        .collect();
    effs.iter().any(|eff| {
        !provider.is_dceable_effect(eff)
            && !dead.iter().any(|var| provider.is_ref_effect_for(eff, var))
    })
}

/// Source `_default_dce_rule`.
pub fn default_dce_rule(
    used_outs: &[bool],
    live_ins: &[bool],
    eqn: &JaxprEqn,
    provider: &dyn DceProvider,
) -> (Vec<bool>, Option<JaxprEqn>) {
    let in_len = eqn
        .invars()
        .read()
        .expect("JaxprEqn invars lock poisoned")
        .len();
    if !used_outs.iter().any(|&used| used) && !has_effects(eqn, Some(live_ins), provider) {
        (vec![false; in_len], None)
    } else {
        (vec![true; in_len], Some(eqn.clone()))
    }
}

/// Source `dce_jaxpr`: run dead-code elimination on `jaxpr` and return
/// `(new_jaxpr, used_inputs)`.
pub fn dce_jaxpr(
    jaxpr: &Jaxpr,
    used_outputs: BoolOrMask,
    instantiate: BoolOrMask,
    live_inputs: BoolOrMask,
    provider: &dyn DceProvider,
    runtime: &dyn PartialEvalRuntime,
) -> Result<(Jaxpr, Vec<bool>), JaxprError> {
    let orig_invars = jaxpr
        .invars()
        .read()
        .expect("Jaxpr invars lock poisoned")
        .clone();
    let orig_outvars = jaxpr
        .outvars()
        .read()
        .expect("Jaxpr outvars lock poisoned")
        .clone();
    let orig_eqns = jaxpr
        .eqns()
        .read()
        .expect("Jaxpr eqns lock poisoned")
        .clone();
    let constvars = jaxpr
        .constvars()
        .read()
        .expect("Jaxpr constvars lock poisoned")
        .clone();

    let used_outputs = expand_bool_or_mask(used_outputs, orig_outvars.len(), "used_outputs")?;
    let instantiate = expand_bool_or_mask(instantiate, orig_invars.len(), "instantiate")?;
    let live_inputs = expand_bool_or_mask(live_inputs, orig_invars.len(), "live_inputs")?;

    let mut env: HashMap<usize, bool> = HashMap::new();
    let read = |env: &HashMap<usize, bool>, v: &Var| -> bool {
        env.get(&v.allocation_id()).copied().unwrap_or(false)
    };
    let write = |env: &mut HashMap<usize, bool>, atom: &Atom, b: bool| {
        if let Atom::Var(var) = atom {
            let entry = env.entry(var.allocation_id()).or_insert(false);
            *entry = *entry || b;
        }
    };

    let may_have_dead_refs = provider.has_internal_mutable_array_effect(&jaxpr.effects())
        || !live_inputs.iter().all(|&live| live);
    let live_at_exit: HashSet<usize> = if may_have_dead_refs {
        constvars
            .iter()
            .map(Var::allocation_id)
            .chain(
                orig_invars
                    .iter()
                    .zip(live_inputs.iter().copied())
                    .filter_map(|(var, live)| live.then_some(var.allocation_id())),
            )
            .collect()
    } else {
        HashSet::new()
    };

    for (outvar, used) in orig_outvars.iter().zip(used_outputs.iter().copied()) {
        write(&mut env, outvar, used);
    }

    let mut new_eqns_rev: Vec<JaxprEqn> = Vec::new();
    for eqn in orig_eqns.iter().rev() {
        let eqn_outvars = eqn.outvars();
        let out_guard = eqn_outvars.read().expect("JaxprEqn outvars lock poisoned");
        let used_outs: Vec<bool> = out_guard.iter().map(|v| read(&env, v)).collect();
        drop(out_guard);

        let eqn_invars = eqn.invars();
        let in_guard = eqn_invars.read().expect("JaxprEqn invars lock poisoned");
        let live_ins: Vec<bool> = if may_have_dead_refs {
            in_guard
                .iter()
                .map(|atom| match atom {
                    Atom::Literal(_) => true,
                    Atom::Var(var) => {
                        read(&env, var)
                            || live_at_exit.contains(&var.allocation_id())
                            || !provider.is_abstract_ref(&var.aval())
                    }
                })
                .collect()
        } else {
            vec![true; in_guard.len()]
        };
        drop(in_guard);

        let (used_ins, new_eqn) = match provider.custom_dce_rule(&eqn.primitive()) {
            Some(rule) => rule(&used_outs, &live_ins, eqn)?,
            None => default_dce_rule(&used_outs, &live_ins, eqn, provider),
        };
        if let Some(new_eqn) = new_eqn {
            new_eqns_rev.push(new_eqn);
        }
        let eqn_invars = eqn.invars();
        let in_guard = eqn_invars.read().expect("JaxprEqn invars lock poisoned");
        for (invar, used_in) in in_guard.iter().zip(used_ins.iter().copied()) {
            write(&mut env, invar, used_in);
        }
    }

    let used_inputs: Vec<bool> = orig_invars
        .iter()
        .zip(instantiate.iter().copied())
        .map(|(var, inst)| inst || read(&env, var))
        .collect();

    let invars: Vec<Var> = orig_invars
        .into_iter()
        .zip(used_inputs.iter().copied())
        .filter_map(|(v, used)| used.then_some(v))
        .collect();
    let outvars: Vec<Atom> = orig_outvars
        .into_iter()
        .zip(used_outputs.iter().copied())
        .filter_map(|(v, used)| used.then_some(v))
        .collect();
    new_eqns_rev.reverse();
    let eqns = new_eqns_rev;

    let jaxpr_effects = make_jaxpr_effects(&constvars, &invars, &outvars, &eqns)?;
    if used_inputs.iter().all(|&b| b)
        && used_outputs.iter().all(|&b| b)
        && eqns.len() == orig_eqns.len()
        && eqns
            .iter()
            .zip(orig_eqns.iter())
            .all(|(new_eqn, orig_eqn)| new_eqn.is_same(orig_eqn))
        && jaxpr_effects == *jaxpr.effects()
    {
        return Ok((jaxpr.clone(), used_inputs));
    }

    let orig_dbg = jaxpr.debug_info();
    let arg_names = orig_dbg.filter_arg_names(&used_inputs);
    let result_paths = match orig_dbg.filter_result_paths(&used_outputs) {
        Some(paths) => ResultPaths::known(paths),
        None => ResultPaths::Unknown,
    };
    let dbg = DebugInfo::new(
        orig_dbg.traced_for().as_ref(),
        orig_dbg.func_src_info().as_ref(),
        arg_names,
        result_paths,
    );
    let new_jaxpr = jaxpr.replace(
        runtime,
        JaxprReplacement {
            invars: Some(Some(invars)),
            outvars: Some(Some(outvars)),
            eqns: Some(Some(eqns)),
            effects: Some(jaxpr_effects),
            debug_info: Some(dbg),
            ..JaxprReplacement::default()
        },
    )?;
    if runtime.enable_checks() {
        runtime
            .check_jaxpr(&new_jaxpr)
            .map_err(JaxprError::Source)?;
    }
    Ok((new_jaxpr, used_inputs))
}

/// Source `dce_jaxpr_consts`: run DCE including attached `consts`, returning
/// `(new_jaxpr, used_consts, used_inputs)`.
pub fn dce_jaxpr_consts(
    jaxpr: &Jaxpr,
    used_outputs: &[bool],
    instantiate: BoolOrMask,
    provider: &dyn DceProvider,
    runtime: &dyn PartialEvalRuntime,
) -> Result<(Jaxpr, Vec<bool>, Vec<bool>), JaxprError> {
    let num_constvars = jaxpr
        .constvars()
        .read()
        .expect("Jaxpr constvars lock poisoned")
        .len();
    let (new_jaxpr, used_inputs_) = dce_jaxpr(
        &convert_constvars_jaxpr(jaxpr)?,
        BoolOrMask::Mask(used_outputs.to_vec()),
        instantiate,
        BoolOrMask::All(true),
        provider,
        runtime,
    )?;
    let parts = util::split_list(&used_inputs_, &[num_constvars]);
    let used_consts = parts[0].clone();
    let used_inputs = parts[1].clone();
    let orig_consts = jaxpr
        .consts()
        .read()
        .expect("Jaxpr consts lock poisoned")
        .clone();
    let retained_consts: Vec<CoreIrValue> = orig_consts
        .into_iter()
        .zip(used_consts.iter().copied())
        .filter_map(|(c, used)| used.then_some(c))
        .collect();
    let new_jaxpr = new_jaxpr.with_consts(retained_consts)?;
    Ok((new_jaxpr, used_consts, used_inputs))
}

/// Source `dce_jaxpr_closed_call_rule`: recursively DCE a closed `call_jaxpr`
/// parameter on a call equation.
pub fn dce_jaxpr_closed_call_rule(
    used_outputs: &[bool],
    live_ins: &[bool],
    eqn: &JaxprEqn,
    provider: &dyn DceProvider,
    runtime: &dyn PartialEvalRuntime,
) -> Result<(Vec<bool>, Option<JaxprEqn>), JaxprError> {
    let orig_invars = eqn
        .invars()
        .read()
        .expect("JaxprEqn invars lock poisoned")
        .clone();
    if !used_outputs.iter().any(|&used| used) && !has_effects(eqn, Some(live_ins), provider) {
        return Ok((vec![false; orig_invars.len()], None));
    }
    let jaxpr_ = {
        let params_handle = eqn.params();
        let params = params_handle.read().expect("JaxprEqn params lock poisoned");
        params
            .get("call_jaxpr")
            .and_then(|value| value.downcast_ref::<Jaxpr>())
            .cloned()
            .ok_or_else(|| JaxprError::Assertion {
                message: "closed_call DCE rule requires a Jaxpr in params[\"call_jaxpr\"]"
                    .to_owned(),
            })?
    };
    let (closed_jaxpr, used_inputs) = dce_jaxpr(
        &jaxpr_,
        BoolOrMask::Mask(used_outputs.to_vec()),
        BoolOrMask::All(false),
        BoolOrMask::Mask(live_ins.to_vec()),
        provider,
        runtime,
    )?;
    if closed_jaxpr == jaxpr_ && used_inputs.iter().all(|&b| b) && used_outputs.iter().all(|&b| b) {
        return Ok((used_inputs, Some(eqn.clone())));
    }
    let new_invars: Vec<Atom> = orig_invars
        .into_iter()
        .zip(used_inputs.iter().copied())
        .filter_map(|(v, used)| used.then_some(v))
        .collect();
    let orig_outvars = eqn
        .outvars()
        .read()
        .expect("JaxprEqn outvars lock poisoned")
        .clone();
    let new_outvars: Vec<Var> = orig_outvars
        .into_iter()
        .zip(used_outputs.iter().copied())
        .filter_map(|(v, used)| used.then_some(v))
        .collect();
    let effects = core::eqn_effects(&closed_jaxpr, &new_invars);
    let mut new_params = eqn
        .params()
        .read()
        .expect("JaxprEqn params lock poisoned")
        .clone();
    new_params.insert("call_jaxpr".to_owned(), Arc::new(closed_jaxpr));
    let resolved_effects = core::resolve_input_effects(&effects, &new_invars);
    let new_eqn = JaxprEqn::new(
        new_invars,
        new_outvars,
        eqn.primitive(),
        new_params,
        resolved_effects,
        eqn.source_info(),
        eqn.ctx(),
    );
    Ok((used_inputs, Some(new_eqn)))
}

