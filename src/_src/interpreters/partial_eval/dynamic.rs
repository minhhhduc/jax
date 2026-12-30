use super::*;

/// Equation staged during `DynamicJaxprTrace` execution, allowing automatic
/// refcount-based DCE when `auto_dce` is enabled.
#[derive(Clone)]
pub struct TracingEqn {
    pub in_tracers: Vec<DynamicJaxprTracer>,
    pub outvars: Vec<Var>,
    pub primitive: PrimitiveRef,
    pub params: JaxprParams,
    pub effects: Effects,
    pub source_info: SourceInfo,
    pub ctx: JaxprEqnContext,
}

impl TracingEqn {
    pub fn invars(&self) -> &[DynamicJaxprTracer] {
        &self.in_tracers
    }

    pub fn to_jaxpr_eqn(&self) -> JaxprEqn {
        let in_atoms: Vec<Atom> = self
            .in_tracers
            .iter()
            .map(DynamicJaxprTracer::val)
            .collect();
        JaxprEqn::new(
            in_atoms,
            self.outvars.clone(),
            self.primitive.clone(),
            self.params.clone(),
            self.effects.clone(),
            Arc::new(self.source_info.clone()),
            Arc::new(self.ctx.clone()),
        )
    }
}

enum TracingEqnEntry {
    Strong(Arc<TracingEqn>),
    Weak(Weak<TracingEqn>),
}

/// Value accepted by `DynamicJaxprTrace` staging and primitive dispatch.
#[derive(Clone)]
pub enum DynamicJaxprValue {
    Tracer(DynamicJaxprTracer),
    Known(CoreIrValue),
}

/// Output produced by `dynamic_default_process_primitive`.
pub enum DynamicPrimitiveEvalOutput {
    Single(DynamicJaxprTracer),
    Multiple(Vec<DynamicJaxprTracer>),
}

struct DynamicJaxprTracerInner {
    trace: TraceRef<DynamicJaxprTrace>,
    aval: AbstractValueRef,
    val: Atom,
    line_info: Option<SourceInfo>,
    debug_info: Option<DebugInfo>,
    parent: Option<Arc<TracingEqn>>,
    const_var: Option<Var>,
}

impl Drop for DynamicJaxprTracerInner {
    fn drop(&mut self) {
        if let Some(var) = &self.const_var {
            self.trace.owner().finalize_const(var);
        }
    }
}

/// Dynamic tracing handle used by `DynamicJaxprTrace` (`jit` / `make_jaxpr`).
#[derive(Clone)]
pub struct DynamicJaxprTracer {
    inner: Arc<DynamicJaxprTracerInner>,
}

/// Weak handle to a [`DynamicJaxprTracer`] stored in `constid_to_tracer`.
#[derive(Clone)]
pub struct DynamicJaxprTracerWeak {
    inner: Weak<DynamicJaxprTracerInner>,
}

impl DynamicJaxprTracerWeak {
    pub fn upgrade(&self) -> Option<DynamicJaxprTracer> {
        self.inner
            .upgrade()
            .map(|inner| DynamicJaxprTracer { inner })
    }
}

impl DynamicJaxprTracer {
    pub fn trace(&self) -> &TraceRef<DynamicJaxprTrace> {
        &self.inner.trace
    }

    pub fn aval(&self) -> AbstractValueRef {
        self.inner.aval.clone()
    }

    pub fn val(&self) -> Atom {
        self.inner.val.clone()
    }

    pub fn line_info(&self) -> Option<&SourceInfo> {
        self.inner.line_info.as_ref()
    }

    pub fn debug_info(&self) -> Option<&DebugInfo> {
        self.inner.debug_info.as_ref()
    }

    pub fn parent(&self) -> Option<&Arc<TracingEqn>> {
        self.inner.parent.as_ref()
    }

    pub fn allocation_id(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    pub fn same_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    pub fn downgrade(&self) -> DynamicJaxprTracerWeak {
        DynamicJaxprTracerWeak {
            inner: Arc::downgrade(&self.inner),
        }
    }

    pub fn short_repr(&self) -> Result<String, SourceError> {
        Ok(format!(
            "JitTracer({})",
            self.inner.aval.str_short(false, false)?
        ))
    }

    pub fn full_lower(&self, provider: &dyn PartialEvalValueProvider) -> DynamicJaxprValue {
        match &self.inner.val {
            Atom::Literal(literal) => DynamicJaxprValue::Known(literal.val()),
            Atom::Var(var) => match self.inner.trace.owner().get_const_by_var(var) {
                Some(maybe_const) => {
                    DynamicJaxprValue::Known(provider.full_lower_value(maybe_const))
                }
                None => DynamicJaxprValue::Tracer(self.clone()),
            },
        }
    }

    pub fn get_const(&self) -> Option<CoreIrValue> {
        dynamic_get_const(&self.inner.trace, self)
    }

    pub fn get_referent(&self, provider: &dyn PartialEvalValueProvider) -> DynamicJaxprValue {
        match &self.inner.val {
            Atom::Var(var) => match self.inner.trace.owner().get_const_by_var(var) {
                Some(val) => DynamicJaxprValue::Known(provider.get_referent_value(val)),
                None => DynamicJaxprValue::Tracer(self.clone()),
            },
            Atom::Literal(_) => DynamicJaxprValue::Tracer(self.clone()),
        }
    }

    pub fn origin_msg(&self) -> String {
        let Some(dbg) = self.debug_info() else {
            return String::new();
        };
        let (invar_pos, progenitor_eqns) = self.inner.trace.owner().find_progenitors(self);
        let mut origin = format!(
            "\nThe error occurred while tracing the function {} for {}. ",
            dbg.func_src_info(),
            dbg.traced_for()
        );
        if let Some(pos) = invar_pos
            && !pos.is_empty()
        {
            let names: Vec<String> = match dbg.arg_names() {
                Some(arg_names) => {
                    let mut collected = Vec::with_capacity(pos.len());
                    for &idx in &pos {
                        let Some(name) = arg_names.get(idx) else {
                            return String::new();
                        };
                        collected.push(name.clone());
                    }
                    collected
                }
                None => vec!["unknown".to_owned(); pos.len()],
            };
            let arg_info_str = match names.as_slice() {
                [single] => format!("the argument {single}"),
                [first, second] => format!("the arguments {first} and {second}"),
                [rest @ .., last] => format!("the arguments {}, and {last}", rest.join(", ")),
                [] => String::new(),
            };
            let plural = if pos.len() > 1 { "s" } else { "" };
            origin.push_str(&format!(
                "This concrete value was not available in Python because it depends on the value{plural} of {arg_info_str}."
            ));
        } else if let Some(eqns) = progenitor_eqns
            && !eqns.is_empty()
        {
            let mut msts = Vec::new();
            for eqn in eqns.iter().take(5) {
                let prim_name = eqn
                    .primitive()
                    .name()
                    .unwrap_or_else(|_| "<primitive>".to_owned());
                let si_ref = eqn.source_info();
                let line = (&*si_ref as &dyn std::any::Any)
                    .downcast_ref::<SourceInfo>()
                    .map(|si| si.name_stack().to_string())
                    .unwrap_or_default();
                msts.push(format!("  operation {prim_name}\n    from line {line}"));
            }
            origin.push_str("This value became a tracer due to JAX operations on these lines:\n\n");
            origin.push_str(&msts.join("\n\n"));
            if eqns.len() > 5 {
                origin.push_str("\n\n(Additional originating lines are not shown.)");
            }
        }
        origin
    }
}

/// Mutable tracing frame owned by [`DynamicJaxprTrace`].
pub struct JaxprStackFrame {
    gensym: core::GensymConstructor,
    constid_to_tracer: IndexMap<usize, DynamicJaxprTracerWeak>,
    constvar_to_val: IndexMap<usize, (Var, CoreIrValue)>,
    tracing_eqns: Vec<TracingEqnEntry>,
    invars: Vec<Var>,
    effects: Effects,
    debug_info: Option<DebugInfo>,
    is_high: bool,
    auto_dce: bool,
}

impl JaxprStackFrame {
    pub fn new(debug_info: Option<DebugInfo>, auto_dce: bool) -> Self {
        Self {
            gensym: core::gensym(),
            constid_to_tracer: IndexMap::new(),
            constvar_to_val: IndexMap::new(),
            tracing_eqns: Vec::new(),
            invars: Vec::new(),
            effects: Effects::new(),
            debug_info,
            is_high: false,
            auto_dce,
        }
    }

    pub fn newvar(&self, aval: impl IntoAbstractValue) -> Var {
        (self.gensym)(aval.into_abstract_value())
    }

    pub fn invars(&self) -> &[Var] {
        &self.invars
    }

    pub fn effects(&self) -> &Effects {
        &self.effects
    }

    pub fn is_high(&self) -> bool {
        self.is_high
    }

    pub fn auto_dce(&self) -> bool {
        self.auto_dce
    }

    pub fn const_count(&self) -> usize {
        self.constvar_to_val.len()
    }

    pub fn add_eqn(&mut self, eqn: Arc<TracingEqn>) {
        if !eqn.effects.is_empty() || !self.auto_dce {
            self.tracing_eqns.push(TracingEqnEntry::Strong(eqn));
        } else {
            self.tracing_eqns
                .push(TracingEqnEntry::Weak(Arc::downgrade(&eqn)));
        }
    }

    pub fn get_eqns(&self) -> Vec<JaxprEqn> {
        let mut eqns = Vec::new();
        for entry in &self.tracing_eqns {
            match entry {
                TracingEqnEntry::Strong(eqn) => eqns.push(eqn.to_jaxpr_eqn()),
                TracingEqnEntry::Weak(weak) => {
                    if let Some(eqn) = weak.upgrade() {
                        eqns.push(eqn.to_jaxpr_eqn());
                    }
                }
            }
        }
        eqns
    }

    pub fn to_jaxpr(
        &self,
        out_tracers: &[DynamicJaxprTracer],
        debug_info: DebugInfo,
        runtime: &dyn PartialEvalRuntime,
    ) -> Result<(Jaxpr, Vec<CoreIrValue>), JaxprError> {
        // Snapshot constvars/constvals before reading eqns so any weak eqn
        // upgrades keep consistent variable/constant pairing.
        let mut constvars = Vec::with_capacity(self.constvar_to_val.len());
        let mut constvals = Vec::with_capacity(self.constvar_to_val.len());
        for (var, val) in self.constvar_to_val.values() {
            constvars.push(var.clone());
            constvals.push(Arc::clone(val));
        }
        let eqns = self.get_eqns();
        let outvars: Vec<Atom> = out_tracers.iter().map(DynamicJaxprTracer::val).collect();
        let effs = make_jaxpr_effects(&constvars, &self.invars, &outvars, &eqns)?;
        let is_high = self.is_high
            || constvars.iter().any(|var| var.aval().is_high())
            || self.invars.iter().any(|var| var.aval().is_high())
            || outvars.iter().any(|atom| atom.aval().is_high());
        let jaxpr = Jaxpr::new_normal(
            runtime,
            constvars,
            self.invars.clone(),
            outvars,
            eqns,
            effs,
            Some(debug_info),
            is_high,
            None,
        )?;
        if runtime.enable_checks() {
            runtime.check_jaxpr(&jaxpr).map_err(JaxprError::Source)?;
        }
        Ok((jaxpr, constvals))
    }

    pub fn find_progenitors(
        &self,
        tracer: &DynamicJaxprTracer,
    ) -> (Option<Vec<usize>>, Option<Vec<JaxprEqn>>) {
        let eqns = self.get_eqns();
        let Atom::Var(var) = tracer.val() else {
            return (None, None);
        };
        let mut active_vars: HashSet<usize> = HashSet::new();
        active_vars.insert(var.allocation_id());
        for eqn in eqns.iter().rev() {
            let outvars_handle = eqn.outvars();
            let outvars = outvars_handle
                .read()
                .expect("JaxprEqn outvars lock poisoned");
            if outvars
                .iter()
                .any(|outvar| active_vars.contains(&outvar.allocation_id()))
            {
                for outvar in outvars.iter() {
                    active_vars.remove(&outvar.allocation_id());
                }
                let invars_handle = eqn.invars();
                let invars = invars_handle.read().expect("JaxprEqn invars lock poisoned");
                for invar in invars.iter() {
                    if let Atom::Var(in_var) = invar {
                        active_vars.insert(in_var.allocation_id());
                    }
                }
            }
        }
        let invar_positions: Vec<usize> = self
            .invars
            .iter()
            .enumerate()
            .filter_map(|(i, v)| active_vars.contains(&v.allocation_id()).then_some(i))
            .collect();
        let constvars: HashSet<usize> = active_vars
            .iter()
            .copied()
            .filter(|id| self.constvar_to_val.contains_key(id))
            .collect();
        let const_eqns: Vec<JaxprEqn> = eqns
            .into_iter()
            .filter(|eqn| {
                let invars_handle = eqn.invars();
                let invars = invars_handle.read().expect("JaxprEqn invars lock poisoned");
                invars.iter().any(|atom| match atom {
                    Atom::Literal(_) => true,
                    Atom::Var(v) => constvars.contains(&v.allocation_id()),
                })
            })
            .collect();
        (Some(invar_positions), Some(const_eqns))
    }
}

/// Dynamic Jaxpr trace (`jit`, `make_jaxpr`) staging [`DynamicJaxprTracer`]s
/// into a [`JaxprStackFrame`].
pub struct DynamicJaxprTrace {
    base: TraceBase<Self>,
    frame: RwLock<JaxprStackFrame>,
    tag: TraceTag,
    parent_trace: Option<CoreIrValue>,
}

impl TraceOwner for DynamicJaxprTrace {
    fn trace_base(&self) -> &TraceBase<Self> {
        &self.base
    }

    fn source_name(&self) -> &str {
        "DynamicJaxprTrace"
    }

    fn source_type_repr(&self) -> String {
        "<class 'jax._src.interpreters.partial_eval.DynamicJaxprTrace'>".to_owned()
    }

    fn invalidate(&self) {
        // Clear cyclic tracer/equation links without holding the frame lock
        // while dropping values whose Drop hooks call `finalize_const`.
        let cleared = {
            let mut frame = self
                .frame
                .write()
                .expect("DynamicJaxprTrace frame lock poisoned");
            (
                std::mem::take(&mut frame.tracing_eqns),
                std::mem::take(&mut frame.constid_to_tracer),
                std::mem::take(&mut frame.constvar_to_val),
            )
        };
        drop(cleared);
    }
}

impl DynamicJaxprTrace {
    pub fn new(
        debug_info: Option<DebugInfo>,
        parent_trace: Option<CoreIrValue>,
        lower: bool,
        auto_dce: bool,
    ) -> TraceRef<Self> {
        Self::new_with_tag(debug_info, parent_trace, lower, auto_dce, TraceTag::new())
    }

    /// Construct with an explicit trace tag (source `tangent_trace.tag = tag`).
    pub fn new_with_tag(
        debug_info: Option<DebugInfo>,
        parent_trace: Option<CoreIrValue>,
        lower: bool,
        auto_dce: bool,
        tag: TraceTag,
    ) -> TraceRef<Self> {
        TraceRef::new_cyclic(|weak| {
            let base = TraceBase::new(weak);
            base.set_requires_low(lower);
            Self {
                base,
                frame: RwLock::new(JaxprStackFrame::new(debug_info, auto_dce)),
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

    pub fn debug_info(&self) -> Option<DebugInfo> {
        self.frame
            .read()
            .expect("DynamicJaxprTrace frame lock poisoned")
            .debug_info
            .clone()
    }

    pub fn const_count(&self) -> usize {
        self.frame
            .read()
            .expect("DynamicJaxprTrace frame lock poisoned")
            .const_count()
    }

    pub fn eqn_count(&self) -> usize {
        self.frame
            .read()
            .expect("DynamicJaxprTrace frame lock poisoned")
            .get_eqns()
            .len()
    }

    pub fn to_jaxpr(
        &self,
        out_tracers: &[DynamicJaxprTracer],
        debug_info: DebugInfo,
        runtime: &dyn PartialEvalRuntime,
    ) -> Result<(Jaxpr, Vec<CoreIrValue>), JaxprError> {
        self.frame
            .read()
            .expect("DynamicJaxprTrace frame lock poisoned")
            .to_jaxpr(out_tracers, debug_info, runtime)
    }

    pub fn find_progenitors(
        &self,
        tracer: &DynamicJaxprTracer,
    ) -> (Option<Vec<usize>>, Option<Vec<JaxprEqn>>) {
        self.frame
            .read()
            .expect("DynamicJaxprTrace frame lock poisoned")
            .find_progenitors(tracer)
    }

    fn get_const_by_var(&self, var: &Var) -> Option<CoreIrValue> {
        self.frame
            .read()
            .expect("DynamicJaxprTrace frame lock poisoned")
            .constvar_to_val
            .get(&var.allocation_id())
            .map(|(_, val)| Arc::clone(val))
    }

    fn finalize_const(&self, var: &Var) {
        let removed = {
            let mut frame = self
                .frame
                .write()
                .expect("DynamicJaxprTrace frame lock poisoned");
            frame.constvar_to_val.shift_remove(&var.allocation_id())
        };
        drop(removed);
    }
}

pub fn dynamic_var_to_tracer(
    trace: &TraceRef<DynamicJaxprTrace>,
    var: Var,
    source_info: SourceInfo,
    parent: Option<Arc<TracingEqn>>,
) -> DynamicJaxprTracer {
    let aval = var.aval();
    let debug_info = trace.owner().debug_info();
    DynamicJaxprTracer {
        inner: Arc::new(DynamicJaxprTracerInner {
            trace: trace.clone(),
            aval,
            val: Atom::Var(var),
            line_info: Some(source_info),
            debug_info,
            parent,
            const_var: None,
        }),
    }
}

pub fn dynamic_new_arg(
    trace: &TraceRef<DynamicJaxprTrace>,
    aval: impl IntoAbstractValue,
    source_info: SourceInfo,
) -> DynamicJaxprTracer {
    let var = {
        let mut frame = trace
            .owner()
            .frame
            .write()
            .expect("DynamicJaxprTrace frame lock poisoned");
        let var = frame.newvar(aval);
        frame.invars.push(var.clone());
        var
    };
    dynamic_var_to_tracer(trace, var, source_info, None)
}

pub fn dynamic_new_const(
    trace: &TraceRef<DynamicJaxprTrace>,
    c: CoreIrValue,
    source_info: SourceInfo,
    aval: Option<AbstractValueRef>,
    provider: &dyn PartialEvalValueProvider,
) -> Result<DynamicJaxprTracer, CoreIrError> {
    let const_id = Arc::as_ptr(&c) as *const () as usize;
    if let Some(existing) = trace
        .owner()
        .frame
        .read()
        .expect("DynamicJaxprTrace frame lock poisoned")
        .constid_to_tracer
        .get(&const_id)
        .and_then(DynamicJaxprTracerWeak::upgrade)
    {
        return Ok(existing);
    }
    let aval = match aval {
        Some(aval) => aval,
        None => typeof_core_value(&c, provider)?,
    };
    let debug_info = trace.owner().debug_info();
    if provider.is_literalable(&c) {
        let val = Atom::Literal(Literal::new(c, aval.clone()));
        return Ok(DynamicJaxprTracer {
            inner: Arc::new(DynamicJaxprTracerInner {
                trace: trace.clone(),
                aval,
                val,
                line_info: Some(source_info),
                debug_info,
                parent: None,
                const_var: None,
            }),
        });
    }
    let mut frame = trace
        .owner()
        .frame
        .write()
        .expect("DynamicJaxprTrace frame lock poisoned");
    if let Some(existing) = frame
        .constid_to_tracer
        .get(&const_id)
        .and_then(DynamicJaxprTracerWeak::upgrade)
    {
        return Ok(existing);
    }
    let var = frame.newvar(aval.clone());
    let tracer = DynamicJaxprTracer {
        inner: Arc::new(DynamicJaxprTracerInner {
            trace: trace.clone(),
            aval,
            val: Atom::Var(var.clone()),
            line_info: Some(source_info),
            debug_info,
            parent: None,
            const_var: Some(var.clone()),
        }),
    };
    frame.constid_to_tracer.insert(const_id, tracer.downgrade());
    frame.constvar_to_val.insert(var.allocation_id(), (var, c));
    Ok(tracer)
}

pub fn dynamic_to_jaxpr_tracer(
    trace: &TraceRef<DynamicJaxprTrace>,
    x: DynamicJaxprValue,
    source_info: SourceInfo,
    provider: &dyn PartialEvalValueProvider,
) -> Result<DynamicJaxprTracer, CoreIrError> {
    match x {
        DynamicJaxprValue::Tracer(tracer) if tracer.trace().same_identity(trace) => Ok(tracer),
        DynamicJaxprValue::Tracer(tracer) => {
            dynamic_new_const(trace, Arc::new(tracer), source_info, None, provider)
        }
        DynamicJaxprValue::Known(val) => {
            if let Some(tracer) = val.downcast_ref::<DynamicJaxprTracer>()
                && tracer.trace().same_identity(trace)
            {
                return Ok(tracer.clone());
            }
            dynamic_new_const(trace, val, source_info, None, provider)
        }
    }
}

pub fn dynamic_get_const(
    trace: &TraceRef<DynamicJaxprTrace>,
    tracer: &DynamicJaxprTracer,
) -> Option<CoreIrValue> {
    match tracer.val() {
        Atom::Literal(literal) => Some(literal.val()),
        Atom::Var(var) => trace.owner().get_const_by_var(&var),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn dynamic_make_eqn(
    trace: &TraceRef<DynamicJaxprTrace>,
    in_tracers: Vec<DynamicJaxprTracer>,
    out_avals: Vec<AbstractValueRef>,
    primitive: PrimitiveRef,
    params: JaxprParams,
    effects: Effects,
    source_info: Option<SourceInfo>,
    ctx: Option<JaxprEqnContext>,
    runtime: &dyn PartialEvalRuntime,
) -> Result<(Arc<TracingEqn>, Vec<DynamicJaxprTracer>), SourceError> {
    let source_info = source_info.unwrap_or_else(|| runtime.current_source_info());
    let ctx = match ctx {
        Some(ctx) => ctx,
        None => runtime.current_jaxpr_eqn_context()?,
    };
    let outvars = {
        let frame = trace
            .owner()
            .frame
            .read()
            .expect("DynamicJaxprTrace frame lock poisoned");
        out_avals
            .into_iter()
            .map(|aval| frame.newvar(aval))
            .collect::<Vec<_>>()
    };
    let in_atoms: Vec<Atom> = in_tracers.iter().map(DynamicJaxprTracer::val).collect();
    let effects = if effects.is_empty() {
        effects
    } else {
        core::resolve_input_effects(&effects, &in_atoms)
    };
    let eqn = Arc::new(TracingEqn {
        in_tracers,
        outvars: outvars.clone(),
        primitive,
        params,
        effects,
        source_info: source_info.clone(),
        ctx,
    });
    let out_tracers = outvars
        .into_iter()
        .map(|var| dynamic_var_to_tracer(trace, var, source_info.clone(), Some(Arc::clone(&eqn))))
        .collect();
    Ok((eqn, out_tracers))
}

#[allow(clippy::too_many_arguments)]
pub fn dynamic_emit_eqn(
    trace: &TraceRef<DynamicJaxprTrace>,
    in_tracers: Vec<DynamicJaxprTracer>,
    out_avals: Vec<AbstractValueRef>,
    primitive: PrimitiveRef,
    params: JaxprParams,
    effects: Effects,
    source_info: Option<SourceInfo>,
    ctx: Option<JaxprEqnContext>,
    runtime: &dyn PartialEvalRuntime,
) -> Result<Vec<DynamicJaxprTracer>, SourceError> {
    let (eqn, out_tracers) = dynamic_make_eqn(
        trace,
        in_tracers,
        out_avals,
        primitive,
        params,
        effects,
        source_info,
        ctx,
        runtime,
    )?;
    trace
        .owner()
        .frame
        .write()
        .expect("DynamicJaxprTrace frame lock poisoned")
        .add_eqn(eqn);
    Ok(out_tracers)
}

pub fn dynamic_default_process_primitive(
    trace: &TraceRef<DynamicJaxprTrace>,
    primitive: &Primitive,
    inputs: Vec<DynamicJaxprValue>,
    params: JaxprParams,
    source_info: Option<SourceInfo>,
    provider: &dyn PartialEvalValueProvider,
    runtime: &dyn PartialEvalRuntime,
) -> Result<DynamicPrimitiveEvalOutput, CoreIrError> {
    let source_info = source_info.unwrap_or_else(|| runtime.current_source_info());
    let mut tracers = Vec::with_capacity(inputs.len());
    for input in inputs {
        tracers.push(dynamic_to_jaxpr_tracer(
            trace,
            input,
            source_info.clone(),
            provider,
        )?);
    }
    let avals: Vec<AbstractValueRef> = tracers.iter().map(DynamicJaxprTracer::aval).collect();
    let is_high = primitive.is_high(&avals, &params);
    {
        let mut frame = trace
            .owner()
            .frame
            .write()
            .expect("DynamicJaxprTrace frame lock poisoned");
        frame.is_high |= is_high;
    }

    let aval_args: Vec<CoreIrValue> = avals
        .into_iter()
        .map(|aval| Arc::new(aval) as CoreIrValue)
        .collect();
    let abstract_result = primitive.abstract_eval(&aval_args, &params)?;
    let pair = abstract_result
        .downcast_ref::<JaxprTuple>()
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "primitive abstract_eval must return a (out_aval, effects) pair",
            ))
        })?;
    let items = pair.items();
    if items.len() != 2 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "primitive abstract_eval pair must contain exactly 2 elements",
        )));
    }
    let effs = unpack_effects(&items[1])?;
    let out_avals = if primitive.multiple_results() {
        unpack_multi_avals(&items[0]).map_err(|_| {
            CoreIrError::ValueError {
                message: format!(
                    "{primitive}.abstract_eval() method should return a tuple or a list iff {primitive}.multiple_results."
                ),
            }
        })?
    } else {
        vec![unpack_single_aval(&items[0]).map_err(|_| {
            CoreIrError::ValueError {
                message: format!(
                    "{primitive}.abstract_eval() method should return a tuple or a list iff {primitive}.multiple_results."
                ),
            }
        })?]
    };

    let mut out_tracers = dynamic_emit_eqn(
        trace,
        tracers,
        out_avals,
        core::primitive_ref(primitive),
        params,
        effs,
        Some(source_info),
        None,
        runtime,
    )
    .map_err(CoreIrError::Source)?;
    if primitive.multiple_results() {
        Ok(DynamicPrimitiveEvalOutput::Multiple(out_tracers))
    } else {
        Ok(DynamicPrimitiveEvalOutput::Single(
            out_tracers.pop().expect("single out_tracer"),
        ))
    }
}
