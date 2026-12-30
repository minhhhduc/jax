//! Partial evaluation and Jaxpr tracing from `jax._src.interpreters.partial_eval`.
//!
//! Unresolved host-value operations (`typeof`, `valid_jaxtype`,
//! `is_literalable`, `full_lower`, `get_referent`) and ambient runtime lookups
//! (`current_jaxpr_eqn_context`, `current_source_info`, `check_jaxpr`) remain
//! behind explicit provider traits rather than guessing eager fallbacks.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, RwLock, Weak};

use indexmap::IndexMap;
use num_bigint::{BigInt, Sign};

use crate::_src::core::{
    self, AbstractValueRef, Atom, CoreIrError, CoreIrValue, DropVar, EvalOutput, IntoAbstractValue,
    IntoJaxprParams, Jaxpr, JaxprConstructionRuntime, JaxprEqn, JaxprEqnContext, JaxprError,
    JaxprEvalProvider, JaxprParams, JaxprReplacement, JaxprTuple, Literal, Primitive, PrimitiveRef,
    SourceError, SourceErrorClass, TraceBase, TraceOwner, TraceRef, TraceTag, Var,
    escaped_tracer_error, new_jaxpr_eqn,
};
use crate::_src::effects::{self, EffectTypeSet, EffectValue, Effects};
use crate::_src::linear_util::{DebugInfo, ResultPaths};
use crate::_src::source_info_util::{NameStack, SourceInfo};
use crate::_src::util::{self, MergeValue, ToposortNode};

thread_local! {
    static ACTIVE_DYNAMIC_TRACE: RefCell<Option<TraceRef<DynamicJaxprTrace>>> =
        const { RefCell::new(None) };
}

pub struct ActiveDynamicTraceGuard(Option<TraceRef<DynamicJaxprTrace>>);

impl Drop for ActiveDynamicTraceGuard {
    fn drop(&mut self) {
        let previous = self.0.take();
        ACTIVE_DYNAMIC_TRACE.with(|slot| {
            *slot.borrow_mut() = previous;
        });
    }
}

pub fn push_active_dynamic_trace(
    trace: Option<TraceRef<DynamicJaxprTrace>>,
) -> ActiveDynamicTraceGuard {
    let previous = ACTIVE_DYNAMIC_TRACE.with(|slot| slot.replace(trace));
    ActiveDynamicTraceGuard(previous)
}

pub fn current_active_dynamic_trace() -> Option<TraceRef<DynamicJaxprTrace>> {
    ACTIVE_DYNAMIC_TRACE.with(|slot| slot.borrow().clone())
}

/// Explicit provider boundary for host-value inspection and lowering rules
/// required by partial evaluation.
pub trait PartialEvalValueProvider: Send + Sync {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError>;
    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool;
    fn is_literalable(&self, val: &CoreIrValue) -> bool;

    fn full_lower_value(&self, val: CoreIrValue) -> CoreIrValue {
        val
    }

    fn get_referent_value(&self, val: CoreIrValue) -> CoreIrValue {
        val
    }
}

/// Runtime seam for ambient equation context, source info, and checked Jaxpr
/// validation during partial evaluation.
pub trait PartialEvalRuntime: JaxprConstructionRuntime {
    fn current_jaxpr_eqn_context(&self) -> Result<JaxprEqnContext, SourceError>;

    fn current_source_info(&self) -> SourceInfo {
        crate::_src::source_info_util::new_source_info()
    }

    fn current_name_stack(&self) -> NameStack {
        self.current_source_info().name_stack().clone()
    }

    fn check_jaxpr(&self, _jaxpr: &Jaxpr) -> Result<(), SourceError> {
        Ok(())
    }
}

#[derive(Clone)]
enum PartialValInner {
    Known(CoreIrValue),
    Unknown(AbstractValueRef),
}

/// Partial value: either a known constant value or an unknown abstract value.
#[derive(Clone)]
pub struct PartialVal(PartialValInner);

impl PartialVal {
    /// Construct a `PartialVal` from the source `(aval_opt, const_opt)` pair.
    ///
    /// Exactly one of `aval` or `const_val` must be `Some`. When runtime checks
    /// are enabled and a value provider is supplied, known constants are checked
    /// with `valid_jaxtype`.
    pub fn new(
        aval: Option<AbstractValueRef>,
        const_val: Option<CoreIrValue>,
        runtime: Option<&dyn PartialEvalRuntime>,
        provider: Option<&dyn PartialEvalValueProvider>,
    ) -> Result<Self, JaxprError> {
        match (aval, const_val) {
            (None, Some(const_val)) => {
                if runtime.is_some_and(JaxprConstructionRuntime::enable_checks)
                    && let Some(provider) = provider
                    && const_val.downcast_ref::<JaxprTracer>().is_none()
                    && !provider.valid_jaxtype(&const_val)
                {
                    return Err(JaxprError::Assertion {
                        message: "invalid jaxtype for known PartialVal".to_owned(),
                    });
                }
                Ok(Self::known(const_val))
            }
            (Some(aval), None) => Ok(Self::unknown(aval)),
            _ => Err(JaxprError::Assertion {
                message: "PartialVal requires exactly one of aval or const_val".to_owned(),
            }),
        }
    }

    pub fn known(const_val: CoreIrValue) -> Self {
        Self(PartialValInner::Known(const_val))
    }

    pub fn unknown(aval: impl IntoAbstractValue) -> Self {
        Self(PartialValInner::Unknown(aval.into_abstract_value()))
    }

    pub fn is_known(&self) -> bool {
        matches!(self.0, PartialValInner::Known(_))
    }

    pub fn get_known(&self) -> Option<CoreIrValue> {
        match &self.0 {
            PartialValInner::Known(val) => Some(Arc::clone(val)),
            PartialValInner::Unknown(_) => None,
        }
    }

    pub fn unknown_aval(&self) -> Option<AbstractValueRef> {
        match &self.0 {
            PartialValInner::Known(_) => None,
            PartialValInner::Unknown(aval) => Some(aval.clone()),
        }
    }

    pub fn get_aval(
        &self,
        provider: &dyn PartialEvalValueProvider,
    ) -> Result<AbstractValueRef, CoreIrError> {
        match &self.0 {
            PartialValInner::Known(val) => typeof_core_value(val, provider),
            PartialValInner::Unknown(aval) => Ok(aval.clone()),
        }
    }
}

fn typeof_core_value(
    val: &CoreIrValue,
    provider: &dyn PartialEvalValueProvider,
) -> Result<AbstractValueRef, CoreIrError> {
    if let Some(tracer) = val.downcast_ref::<JaxprTracer>() {
        return Ok(tracer.aval());
    }
    if let Some(tracer) = val.downcast_ref::<DynamicJaxprTracer>() {
        return Ok(tracer.aval());
    }
    provider.typeof_val(val)
}

impl fmt::Debug for PartialVal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            PartialValInner::Known(val) => formatter
                .debug_tuple("PartialVal::Known")
                .field(&(Arc::as_ptr(val) as *const () as usize))
                .finish(),
            PartialValInner::Unknown(aval) => formatter
                .debug_tuple("PartialVal::Unknown")
                .field(aval)
                .finish(),
        }
    }
}

/// Partition partial values into `(knowns, unknown_avals, known_consts)`.
pub fn partition_pvals(
    pvals: &[PartialVal],
) -> (Vec<bool>, Vec<AbstractValueRef>, Vec<CoreIrValue>) {
    let mut knowns = Vec::with_capacity(pvals.len());
    let mut avals = Vec::new();
    let mut consts = Vec::new();
    for pval in pvals {
        match &pval.0 {
            PartialValInner::Known(val) => {
                knowns.push(true);
                consts.push(Arc::clone(val));
            }
            PartialValInner::Unknown(aval) => {
                knowns.push(false);
                avals.push(aval.clone());
            }
        }
    }
    (knowns, avals, consts)
}

#[derive(Clone)]
pub struct FreeVar {
    pub val: JaxprTracer,
}

#[derive(Clone)]
pub struct ConstVar {
    pub val: CoreIrValue,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LambdaBinding;

#[derive(Clone)]
pub struct JaxprEqnRecipe {
    pub eqn_id: u64,
    pub in_tracers: Vec<JaxprTracer>,
    pub out_tracer_refs: Vec<JaxprTracerWeak>,
    pub out_avals: Vec<AbstractValueRef>,
    pub primitive: PrimitiveRef,
    pub params: JaxprParams,
    pub effects: Effects,
    pub source_info: SourceInfo,
    pub ctx: JaxprEqnContext,
}

#[derive(Clone)]
pub enum JaxprTracerRecipe {
    JaxprEqnRecipe(Arc<JaxprEqnRecipe>),
    LambdaBinding,
    FreeVar(FreeVar),
    ConstVar(ConstVar),
    Literal(Literal),
}

struct EffectHandleInner {
    parents: Vec<JaxprTracer>,
    recipe: Arc<JaxprEqnRecipe>,
}

/// Keeps an effectful equation reachable in `tracers_to_jaxpr` even if none of
/// its output tracers remain live.
#[derive(Clone)]
pub struct EffectHandle {
    inner: Arc<EffectHandleInner>,
}

impl EffectHandle {
    pub fn new(parents: Vec<JaxprTracer>, recipe: Arc<JaxprEqnRecipe>) -> Self {
        Self {
            inner: Arc::new(EffectHandleInner { parents, recipe }),
        }
    }

    pub fn parents(&self) -> &[JaxprTracer] {
        &self.inner.parents
    }

    pub fn recipe(&self) -> &Arc<JaxprEqnRecipe> {
        &self.inner.recipe
    }

    pub fn allocation_id(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    pub fn same_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

/// Source-typed value accepted by `JaxprTrace` staging and primitive dispatch.
#[derive(Clone)]
pub enum JaxprValue {
    Tracer(JaxprTracer),
    Known(CoreIrValue),
}

struct JaxprTracerInner {
    trace: TraceRef<JaxprTrace>,
    aval: AbstractValueRef,
    pval: PartialVal,
    recipe: RwLock<Option<JaxprTracerRecipe>>,
}

/// Allocation-identity tracer staged during `JaxprTrace` execution.
#[derive(Clone)]
pub struct JaxprTracer {
    inner: Arc<JaxprTracerInner>,
}

/// Weak handle retained in `JaxprEqnRecipe::out_tracer_refs` so dropped outputs
/// turn into [`DropVar`]s when constructing the final Jaxpr.
#[derive(Clone)]
pub struct JaxprTracerWeak {
    inner: Weak<JaxprTracerInner>,
}

impl JaxprTracerWeak {
    pub fn upgrade(&self) -> Option<JaxprTracer> {
        self.inner.upgrade().map(|inner| JaxprTracer { inner })
    }

    pub fn same_identity(&self, other: &Self) -> bool {
        self.inner.ptr_eq(&other.inner)
    }
}

impl JaxprTracer {
    pub fn new(
        trace: TraceRef<JaxprTrace>,
        pval: PartialVal,
        recipe: Option<JaxprTracerRecipe>,
        provider: &dyn PartialEvalValueProvider,
    ) -> Result<Self, CoreIrError> {
        let aval = pval.get_aval(provider)?;
        Ok(Self::with_aval(trace, aval, pval, recipe))
    }

    pub fn new_unknown(
        trace: TraceRef<JaxprTrace>,
        aval: impl IntoAbstractValue,
        recipe: Option<JaxprTracerRecipe>,
    ) -> Self {
        let aval = aval.into_abstract_value();
        Self::with_aval(trace, aval.clone(), PartialVal::unknown(aval), recipe)
    }

    fn with_aval(
        trace: TraceRef<JaxprTrace>,
        aval: AbstractValueRef,
        pval: PartialVal,
        recipe: Option<JaxprTracerRecipe>,
    ) -> Self {
        Self {
            inner: Arc::new(JaxprTracerInner {
                trace,
                aval,
                pval,
                recipe: RwLock::new(recipe),
            }),
        }
    }

    pub fn trace(&self) -> &TraceRef<JaxprTrace> {
        &self.inner.trace
    }

    pub fn aval(&self) -> AbstractValueRef {
        self.inner.aval.clone()
    }

    pub fn pval(&self) -> &PartialVal {
        &self.inner.pval
    }

    pub fn recipe(&self) -> Option<JaxprTracerRecipe> {
        self.inner
            .recipe
            .read()
            .expect("JaxprTracer recipe lock poisoned")
            .clone()
    }

    pub fn set_recipe(&self, recipe: Option<JaxprTracerRecipe>) {
        let old = {
            let mut guard = self
                .inner
                .recipe
                .write()
                .expect("JaxprTracer recipe lock poisoned");
            std::mem::replace(&mut *guard, recipe)
        };
        drop(old);
    }

    pub fn downgrade(&self) -> JaxprTracerWeak {
        JaxprTracerWeak {
            inner: Arc::downgrade(&self.inner),
        }
    }

    pub fn allocation_id(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    pub fn same_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    pub fn parents(&self) -> Vec<JaxprTracer> {
        match self.recipe() {
            Some(JaxprTracerRecipe::JaxprEqnRecipe(recipe)) => recipe.in_tracers.clone(),
            _ => Vec::new(),
        }
    }

    pub fn is_known(&self) -> bool {
        self.inner.pval.is_known()
    }

    pub fn full_lower(&self, provider: &dyn PartialEvalValueProvider) -> JaxprValue {
        match self.inner.pval.get_known() {
            Some(known) => JaxprValue::Known(provider.full_lower_value(known)),
            None => JaxprValue::Tracer(self.clone()),
        }
    }

    pub fn get_referent(&self, provider: &dyn PartialEvalValueProvider) -> JaxprValue {
        if let Some(known) = self.inner.pval.get_known() {
            return JaxprValue::Known(provider.get_referent_value(known));
        }
        match self.recipe() {
            Some(JaxprTracerRecipe::FreeVar(fv)) => fv.val.get_referent(provider),
            Some(JaxprTracerRecipe::ConstVar(cv)) => {
                JaxprValue::Known(provider.get_referent_value(cv.val))
            }
            Some(JaxprTracerRecipe::Literal(lit)) => {
                JaxprValue::Known(provider.get_referent_value(lit.val()))
            }
            _ => JaxprValue::Tracer(self.clone()),
        }
    }

    pub fn try_repr(&self) -> Result<String, SourceError> {
        Ok(format!(
            "Traced<{}:{}>",
            self.inner.aval.str_short(false, false)?,
            self.inner.trace.repr()
        ))
    }
}

impl fmt::Debug for JaxprTracer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.try_repr() {
            Ok(repr) => formatter.write_str(&repr),
            Err(error) => write!(formatter, "Traced(<repr error: {error}>)"),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn new_eqn_recipe(
    trace: &TraceRef<JaxprTrace>,
    in_tracers: Vec<JaxprTracer>,
    out_tracers: &[JaxprTracer],
    primitive: PrimitiveRef,
    params: impl IntoJaxprParams,
    effects: Effects,
    source_info: SourceInfo,
    ctx: Option<JaxprEqnContext>,
    runtime: &dyn PartialEvalRuntime,
) -> Result<Arc<JaxprEqnRecipe>, SourceError> {
    let out_avals = out_tracers.iter().map(JaxprTracer::aval).collect();
    let ctx = match ctx {
        Some(ctx) => ctx,
        None => runtime.current_jaxpr_eqn_context()?,
    };
    let eqn_id = trace.owner().next_eqn_id();
    let out_tracer_refs = out_tracers.iter().map(JaxprTracer::downgrade).collect();
    Ok(Arc::new(JaxprEqnRecipe {
        eqn_id,
        in_tracers,
        out_tracer_refs,
        out_avals,
        primitive,
        params: params.into_jaxpr_params(),
        effects,
        source_info,
        ctx,
    }))
}

/// Output of `default_process_primitive`, distinguishing single-result and
/// multiple-result primitives.
pub enum PrimitiveEvalOutput {
    Single(JaxprValue),
    Multiple(Vec<JaxprValue>),
}

/// Trace that stages unknown computations into equation recipes for `tracers_to_jaxpr`.
pub struct JaxprTrace {
    base: TraceBase<Self>,
    name_stack: NameStack,
    tag: TraceTag,
    parent_trace: Option<CoreIrValue>,
    effect_handles: RwLock<Vec<EffectHandle>>,
    counter: AtomicU64,
}

impl TraceOwner for JaxprTrace {
    fn trace_base(&self) -> &TraceBase<Self> {
        &self.base
    }

    fn source_name(&self) -> &str {
        "JaxprTrace"
    }

    fn source_type_repr(&self) -> String {
        "<class 'jax._src.interpreters.partial_eval.JaxprTrace'>".to_owned()
    }
}

impl JaxprTrace {
    pub fn new(
        parent_trace: Option<CoreIrValue>,
        name_stack: NameStack,
        tag: TraceTag,
    ) -> TraceRef<Self> {
        TraceRef::new_cyclic(|weak| {
            let base = TraceBase::new(weak);
            // Source `JaxprTrace.__init__` sets `self.requires_low = False`.
            base.set_requires_low(false);
            Self {
                base,
                name_stack,
                tag,
                parent_trace,
                effect_handles: RwLock::new(Vec::new()),
                counter: AtomicU64::new(0),
            }
        })
    }

    pub fn tag(&self) -> &TraceTag {
        &self.tag
    }

    pub fn name_stack(&self) -> &NameStack {
        &self.name_stack
    }

    pub fn parent_trace(&self) -> Option<&CoreIrValue> {
        self.parent_trace.as_ref()
    }

    pub fn effect_handles(&self) -> Vec<EffectHandle> {
        self.effect_handles
            .read()
            .expect("JaxprTrace effect_handles lock poisoned")
            .clone()
    }

    pub fn push_effect_handle(&self, handle: EffectHandle) {
        self.effect_handles
            .write()
            .expect("JaxprTrace effect_handles lock poisoned")
            .push(handle);
    }

    pub fn next_eqn_id(&self) -> u64 {
        self.counter.fetch_add(1, Ordering::Relaxed)
    }

    pub fn current_truncated_name_stack(&self, current: &NameStack) -> NameStack {
        let prefix_len = self.name_stack.stack().len();
        let current_entries = current.stack();
        if prefix_len >= current_entries.len() {
            NameStack::new()
        } else {
            NameStack::from_entries(current_entries[prefix_len..].iter().cloned())
        }
    }
}

pub fn to_jaxpr_tracer(
    trace: &TraceRef<JaxprTrace>,
    x: JaxprValue,
    provider: &dyn PartialEvalValueProvider,
) -> Result<JaxprTracer, CoreIrError> {
    let owner = trace.owner();
    let tracer_opt = match &x {
        JaxprValue::Tracer(tracer) => Some(tracer.clone()),
        JaxprValue::Known(val) => val.downcast_ref::<JaxprTracer>().cloned(),
    };
    if let Some(tracer) = tracer_opt
        && tracer.trace().owner().tag().same_identity(owner.tag())
    {
        if tracer.trace().same_identity(trace) {
            return Ok(tracer);
        }
        return Ok(JaxprTracer::with_aval(
            trace.clone(),
            tracer.aval(),
            tracer.pval().clone(),
            Some(JaxprTracerRecipe::FreeVar(FreeVar { val: tracer })),
        ));
    }
    let val = match x {
        JaxprValue::Known(val) => val,
        JaxprValue::Tracer(tracer) => Arc::new(tracer),
    };
    new_const(trace, val, provider)
}

pub fn stage_value(
    trace: &TraceRef<JaxprTrace>,
    val: JaxprValue,
    provider: &dyn PartialEvalValueProvider,
) -> Result<JaxprTracer, CoreIrError> {
    to_jaxpr_tracer(trace, val, provider)
}

pub fn new_const(
    trace: &TraceRef<JaxprTrace>,
    val: CoreIrValue,
    provider: &dyn PartialEvalValueProvider,
) -> Result<JaxprTracer, CoreIrError> {
    let pval = PartialVal::known(val);
    let aval = pval.get_aval(provider)?;
    Ok(JaxprTracer::with_aval(trace.clone(), aval, pval, None))
}

pub fn new_instantiated_literal(
    trace: &TraceRef<JaxprTrace>,
    val: CoreIrValue,
    provider: &dyn PartialEvalValueProvider,
) -> Result<JaxprTracer, CoreIrError> {
    let aval = typeof_core_value(&val, provider)?;
    let literal = Literal::new(val, aval.clone());
    Ok(JaxprTracer::with_aval(
        trace.clone(),
        aval.clone(),
        PartialVal::unknown(aval),
        Some(JaxprTracerRecipe::Literal(literal)),
    ))
}

pub fn new_instantiated_const(
    trace: &TraceRef<JaxprTrace>,
    val: CoreIrValue,
    provider: &dyn PartialEvalValueProvider,
) -> Result<JaxprTracer, CoreIrError> {
    let aval = typeof_core_value(&val, provider)?;
    Ok(JaxprTracer::with_aval(
        trace.clone(),
        aval.clone(),
        PartialVal::unknown(aval),
        Some(JaxprTracerRecipe::ConstVar(ConstVar { val })),
    ))
}

pub fn new_arg(
    trace: &TraceRef<JaxprTrace>,
    pval: PartialVal,
    provider: &dyn PartialEvalValueProvider,
) -> Result<JaxprTracer, CoreIrError> {
    match pval.get_known() {
        Some(const_val) => new_const(trace, const_val, provider),
        None => {
            let aval = pval.get_aval(provider)?;
            Ok(JaxprTracer::with_aval(
                trace.clone(),
                aval.clone(),
                PartialVal::unknown(aval),
                Some(JaxprTracerRecipe::LambdaBinding),
            ))
        }
    }
}

pub fn instantiate_const(
    trace: &TraceRef<JaxprTrace>,
    tracer: &JaxprTracer,
    provider: &dyn PartialEvalValueProvider,
) -> Result<JaxprTracer, CoreIrError> {
    match tracer.pval().get_known() {
        None => Ok(tracer.clone()),
        Some(const_val) => {
            if provider.is_literalable(&const_val) {
                new_instantiated_literal(trace, const_val, provider)
            } else {
                new_instantiated_const(trace, const_val, provider)
            }
        }
    }
}

fn unpack_effects(value: &CoreIrValue) -> Result<Effects, CoreIrError> {
    if let Some(effects) = value.downcast_ref::<Effects>() {
        return Ok(effects.clone());
    }
    if let Some(effects) = value.downcast_ref::<&'static Effects>() {
        return Ok((*effects).clone());
    }
    Err(CoreIrError::Source(SourceError::new(
        SourceErrorClass::TypeError,
        "primitive abstract_eval did not return an Effects value",
    )))
}

fn unpack_single_aval(value: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
    value
        .downcast_ref::<AbstractValueRef>()
        .cloned()
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "single-result primitive abstract_eval did not return an AbstractValueRef",
            ))
        })
}

fn unpack_multi_avals(value: &CoreIrValue) -> Result<Vec<AbstractValueRef>, CoreIrError> {
    if let Some(avals) = value.downcast_ref::<Vec<AbstractValueRef>>() {
        return Ok(avals.clone());
    }
    if let Some(tuple) = value.downcast_ref::<JaxprTuple>() {
        let mut avals = Vec::with_capacity(tuple.items().len());
        for item in tuple.items().iter() {
            avals.push(unpack_single_aval(item)?);
        }
        return Ok(avals);
    }
    Err(CoreIrError::Source(SourceError::new(
        SourceErrorClass::TypeError,
        "multiple-result primitive abstract_eval did not return AbstractValueRef sequence",
    )))
}

#[allow(clippy::too_many_arguments)]
pub fn default_process_primitive<F>(
    trace: &TraceRef<JaxprTrace>,
    primitive: &Primitive,
    inputs: Vec<JaxprValue>,
    params: JaxprParams,
    provider: &dyn PartialEvalValueProvider,
    runtime: &dyn PartialEvalRuntime,
    bind_known: F,
) -> Result<PrimitiveEvalOutput, CoreIrError>
where
    F: FnOnce(
        &Primitive,
        Vec<CoreIrValue>,
        Vec<AbstractValueRef>,
        JaxprParams,
    ) -> Result<PrimitiveEvalOutput, CoreIrError>,
{
    let mut tracers = Vec::with_capacity(inputs.len());
    for input in inputs {
        tracers.push(to_jaxpr_tracer(trace, input, provider)?);
    }

    let mut known_consts = Vec::with_capacity(tracers.len());
    let mut all_known = true;
    for tracer in &tracers {
        if let Some(known) = tracer.pval().get_known() {
            known_consts.push(known);
        } else {
            all_known = false;
            break;
        }
    }
    if all_known {
        let avals = tracers.iter().map(JaxprTracer::aval).collect();
        return bind_known(primitive, known_consts, avals, params);
    }

    let mut inst_tracers = Vec::with_capacity(tracers.len());
    for tracer in &tracers {
        inst_tracers.push(instantiate_const(trace, tracer, provider)?);
    }
    let aval_args: Vec<CoreIrValue> = inst_tracers
        .iter()
        .map(|tracer| Arc::new(tracer.aval()) as CoreIrValue)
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

    let owner = trace.owner();
    let truncated = owner.current_truncated_name_stack(&runtime.current_name_stack());
    let source_info = runtime.current_source_info().replace(None, Some(truncated));
    let kept = !effects::partial_eval_kept_effects
        .filter_in(effs.clone())
        .is_empty();
    let primitive_ref = core::primitive_ref(primitive);

    if primitive.multiple_results() {
        let out_avals = unpack_multi_avals(&items[0])?;
        let out_tracers: Vec<JaxprTracer> = out_avals
            .into_iter()
            .map(|aval| JaxprTracer::new_unknown(trace.clone(), aval, None))
            .collect();
        let eqn = new_eqn_recipe(
            trace,
            inst_tracers.clone(),
            &out_tracers,
            primitive_ref,
            params,
            effs,
            source_info,
            None,
            runtime,
        )
        .map_err(CoreIrError::Source)?;
        if kept {
            owner.push_effect_handle(EffectHandle::new(inst_tracers, Arc::clone(&eqn)));
        }
        let recipe = JaxprTracerRecipe::JaxprEqnRecipe(eqn);
        for tracer in &out_tracers {
            tracer.set_recipe(Some(recipe.clone()));
        }
        Ok(PrimitiveEvalOutput::Multiple(
            out_tracers.into_iter().map(JaxprValue::Tracer).collect(),
        ))
    } else {
        let out_aval = unpack_single_aval(&items[0])?;
        let out_tracer = JaxprTracer::new_unknown(trace.clone(), out_aval, None);
        let eqn = new_eqn_recipe(
            trace,
            inst_tracers.clone(),
            std::slice::from_ref(&out_tracer),
            primitive_ref,
            params,
            effs,
            source_info,
            None,
            runtime,
        )
        .map_err(CoreIrError::Source)?;
        if kept {
            owner.push_effect_handle(EffectHandle::new(inst_tracers, Arc::clone(&eqn)));
        }
        out_tracer.set_recipe(Some(JaxprTracerRecipe::JaxprEqnRecipe(eqn)));
        Ok(PrimitiveEvalOutput::Single(JaxprValue::Tracer(out_tracer)))
    }
}

/// Source `make_jaxpr_effects`: collect equation effects and verify every
/// `JaxprInputEffect` points to a Jaxpr input or a locally allocated mutable
/// array.
pub fn make_jaxpr_effects(
    constvars: &[Var],
    invars: &[Var],
    _outvars: &[Atom],
    eqns: &[JaxprEqn],
) -> Result<Effects, JaxprError> {
    let mut jaxpr_effects = Effects::new();
    let input_vars: HashSet<usize> = constvars
        .iter()
        .chain(invars.iter())
        .map(Var::allocation_id)
        .collect();
    let mut mut_arrays: HashSet<usize> = HashSet::new();
    for eqn in eqns {
        if eqn.primitive().ref_allocating() {
            let outvars_handle = eqn.outvars();
            let outvars = outvars_handle
                .read()
                .expect("JaxprEqn outvars lock poisoned");
            if outvars.len() != 1 {
                return Err(JaxprError::Assertion {
                    message: "ref_allocating primitive must have exactly one outvar".to_owned(),
                });
            }
            mut_arrays.insert(outvars[0].allocation_id());
        }
        let effs = eqn.effects();
        for eff in effs.iter() {
            if let Some(input_eff) = eff.as_effect().jaxpr_input_effect_var() {
                let input_id = input_eff.input().allocation_id();
                if mut_arrays.contains(&input_id) {
                    continue;
                }
                if !input_vars.contains(&input_id) {
                    return Err(JaxprError::ValueError {
                        message: format!(
                            "`JaxprInputEffect` {:?} does not have a corresponding jaxpr input.\n Equation: {:?}\n\n Effects: {:?}",
                            input_eff.input(),
                            eqn.primitive(),
                            effs
                        ),
                    });
                }
            }
            jaxpr_effects.insert(eff.clone());
        }
    }
    Ok(jaxpr_effects)
}

#[derive(Clone)]
enum ReachableNode {
    Tracer(JaxprTracer),
    EffectHandle(EffectHandle),
}

impl ToposortNode for ReachableNode {
    type Id = (u8, usize);

    fn toposort_id(&self) -> Self::Id {
        match self {
            Self::Tracer(tracer) => (0, tracer.allocation_id()),
            Self::EffectHandle(handle) => (1, handle.allocation_id()),
        }
    }

    fn toposort_parents(&self) -> Vec<Self> {
        match self {
            Self::Tracer(tracer) => tracer.parents().into_iter().map(Self::Tracer).collect(),
            Self::EffectHandle(handle) => {
                handle.parents().iter().cloned().map(Self::Tracer).collect()
            }
        }
    }
}

/// Source `tracers_to_jaxpr`: convert traced outputs and kept effect handles
/// into a closed `Jaxpr` along with detached `const_vals` and `env_vals`.
#[allow(clippy::mutable_key_type)]
pub fn tracers_to_jaxpr(
    in_tracers: &[JaxprTracer],
    out_tracers: &[JaxprTracer],
    effect_handles: &[EffectHandle],
    debug_info: DebugInfo,
    runtime: &dyn PartialEvalRuntime,
) -> Result<(Jaxpr, Vec<CoreIrValue>, Vec<JaxprTracer>), JaxprError> {
    let gensym = core::gensym();
    let mut t_to_var: IndexMap<usize, Var> = IndexMap::new();
    let mut consts: IndexMap<Var, CoreIrValue> = IndexMap::new();
    let mut env: IndexMap<Var, JaxprTracer> = IndexMap::new();
    let mut constid_to_var: IndexMap<usize, Var> = IndexMap::new();

    let get_atom = |tracer: &JaxprTracer, map: &IndexMap<usize, Var>| -> Result<Atom, JaxprError> {
        if let Some(JaxprTracerRecipe::Literal(literal)) = tracer.recipe() {
            Ok(Atom::Literal(literal))
        } else {
            map.get(&tracer.allocation_id())
                .cloned()
                .map(Atom::Var)
                .ok_or_else(|| JaxprError::Assertion {
                    message: format!(
                        "tracer {} missing from variable map",
                        tracer.allocation_id()
                    ),
                })
        }
    };

    let newvar =
        |tracer: &JaxprTracer, map: &mut IndexMap<usize, Var>| -> Result<Var, JaxprError> {
            let var = gensym(tracer.aval());
            let id = tracer.allocation_id();
            if map.contains_key(&id) {
                return Err(JaxprError::Assertion {
                    message: "tracer already assigned a Var".to_owned(),
                });
            }
            map.insert(id, var.clone());
            Ok(var)
        };

    let mut processed_eqn_ids: HashSet<u64> = HashSet::new();
    let mut eqns: Vec<JaxprEqn> = Vec::new();
    let mut is_high = false;

    let reachable_inputs = in_tracers
        .iter()
        .cloned()
        .map(ReachableNode::Tracer)
        .chain(out_tracers.iter().cloned().map(ReachableNode::Tracer))
        .chain(
            effect_handles
                .iter()
                .cloned()
                .map(ReachableNode::EffectHandle),
        );
    let sorted = util::toposort(reachable_inputs);

    let mut tracers: Vec<JaxprTracer> = sorted
        .into_iter()
        .filter_map(|node| match node {
            ReachableNode::Tracer(tracer) => Some(tracer),
            ReachableNode::EffectHandle(_) => None,
        })
        .collect();
    tracers.sort_by_key(|tracer| match tracer.recipe() {
        Some(JaxprTracerRecipe::JaxprEqnRecipe(recipe)) => recipe.eqn_id as i128,
        _ => -1,
    });

    for tracer in &tracers {
        match tracer.recipe() {
            Some(JaxprTracerRecipe::JaxprEqnRecipe(recipe)) => {
                if processed_eqn_ids.insert(recipe.eqn_id) {
                    let mut in_atoms = Vec::with_capacity(recipe.in_tracers.len());
                    for in_tracer in &recipe.in_tracers {
                        in_atoms.push(get_atom(in_tracer, &t_to_var)?);
                    }
                    let mut outvars = Vec::with_capacity(recipe.out_tracer_refs.len());
                    for (aval, rf) in recipe.out_avals.iter().zip(recipe.out_tracer_refs.iter()) {
                        match rf.upgrade() {
                            None => outvars.push(DropVar::new(aval.clone()).as_var()),
                            Some(out_tracer) => {
                                outvars.push(newvar(&out_tracer, &mut t_to_var)?);
                            }
                        }
                    }
                    eqns.push(new_jaxpr_eqn(
                        in_atoms.clone(),
                        outvars,
                        recipe.primitive.clone(),
                        recipe.params.clone(),
                        recipe.effects.clone(),
                        Some(recipe.source_info.clone()),
                        recipe.ctx.clone(),
                    ));
                    let in_avals: Vec<AbstractValueRef> = in_atoms.iter().map(Atom::aval).collect();
                    is_high |= recipe.primitive.is_high(&in_avals, &recipe.params);
                }
            }
            Some(JaxprTracerRecipe::LambdaBinding) => {
                if !in_tracers
                    .iter()
                    .any(|in_tracer| tracer.same_identity(in_tracer))
                {
                    let aval_short = tracer
                        .aval()
                        .str_short(false, false)
                        .unwrap_or_else(|_| "<aval>".to_owned());
                    let detail = tracer
                        .try_repr()
                        .map(|repr| format!("Tracer not in input tracers: {repr}"))
                        .ok();
                    return Err(JaxprError::Source(escaped_tracer_error(
                        &aval_short,
                        "JaxprTracer",
                        None,
                        detail.as_deref(),
                    )));
                }
                newvar(tracer, &mut t_to_var)?;
            }
            Some(JaxprTracerRecipe::ConstVar(const_var)) => {
                let const_id = Arc::as_ptr(&const_var.val) as *const () as usize;
                let var = match constid_to_var.get(&const_id) {
                    Some(existing) => existing.clone(),
                    None => {
                        let var = newvar(tracer, &mut t_to_var)?;
                        constid_to_var.insert(const_id, var.clone());
                        consts.insert(var.clone(), Arc::clone(&const_var.val));
                        var
                    }
                };
                t_to_var.insert(tracer.allocation_id(), var);
            }
            Some(JaxprTracerRecipe::FreeVar(free_var)) => {
                let var = newvar(tracer, &mut t_to_var)?;
                env.insert(var, free_var.val);
            }
            Some(JaxprTracerRecipe::Literal(_)) => {}
            None => {
                return Err(JaxprError::Assertion {
                    message: "JaxprTracer recipe cannot be None during tracers_to_jaxpr".to_owned(),
                });
            }
        }
    }

    let mut invars: Vec<Var> = Vec::with_capacity(env.len() + in_tracers.len());
    let mut env_vals = Vec::with_capacity(env.len());
    for (var, free_tracer) in env {
        invars.push(var);
        env_vals.push(free_tracer);
    }
    for in_tracer in in_tracers {
        match get_atom(in_tracer, &t_to_var)? {
            Atom::Var(var) => invars.push(var),
            Atom::Literal(_) => {
                return Err(JaxprError::Assertion {
                    message: "input tracer cannot lower to Literal".to_owned(),
                });
            }
        }
    }

    let mut const_vars = Vec::with_capacity(consts.len());
    let mut const_vals = Vec::with_capacity(consts.len());
    for (var, val) in consts {
        const_vars.push(var);
        const_vals.push(val);
    }

    let mut outvars = Vec::with_capacity(out_tracers.len());
    for out_tracer in out_tracers {
        outvars.push(get_atom(out_tracer, &t_to_var)?);
    }

    let jaxpr_effects = make_jaxpr_effects(&const_vars, &invars, &outvars, &eqns)?;
    is_high |= const_vars.iter().any(|var| var.aval().is_high())
        || invars.iter().any(|var| var.aval().is_high())
        || outvars.iter().any(|atom| atom.aval().is_high());

    let jaxpr = Jaxpr::new_normal(
        runtime,
        const_vars,
        invars,
        outvars,
        eqns,
        jaxpr_effects,
        Some(debug_info),
        is_high,
        None,
    )?;
    if runtime.enable_checks() {
        runtime.check_jaxpr(&jaxpr).map_err(JaxprError::Source)?;
    }
    Ok((jaxpr, const_vals, env_vals))
}

/// Source `trace_to_jaxpr_dynamic`: trace a flattened callable into a jaxpr with
/// dynamic (non-staged) input avals.
///
/// Returns `(jaxpr, out_avals, consts)`. `keep_inputs` controls which inputs are
/// bound as dynamic variables; dropped inputs are still validated by the caller.
#[allow(clippy::too_many_arguments)]
pub fn trace_to_jaxpr_dynamic<F>(
    fun: F,
    in_avals: &[AbstractValueRef],
    keep_inputs: Option<&[bool]>,
    lower: bool,
    auto_dce: bool,
    debug_info: DebugInfo,
    parent_trace: Option<&CoreIrValue>,
    provider: &dyn PartialEvalValueProvider,
    runtime: &dyn PartialEvalRuntime,
) -> Result<(Jaxpr, Vec<AbstractValueRef>, Vec<CoreIrValue>), JaxprError>
where
    F: FnOnce(&TraceRef<DynamicJaxprTrace>, &[CoreIrValue]) -> Result<Vec<CoreIrValue>, JaxprError>,
{
    if runtime.enable_checks() {
        debug_info
            .try_assert_arg_names(in_avals.len())
            .map_err(JaxprError::Source)?;
    }
    let keep: Vec<bool> = match keep_inputs {
        Some(mask) => {
            if mask.len() != in_avals.len() {
                return Err(JaxprError::Assertion {
                    message: format!(
                        "keep_inputs length {} does not match {} in_avals",
                        mask.len(),
                        in_avals.len()
                    ),
                });
            }
            mask.to_vec()
        }
        None => vec![true; in_avals.len()],
    };
    let trace = DynamicJaxprTrace::new(
        Some(debug_info.clone()),
        parent_trace.cloned(),
        lower,
        auto_dce,
    );
    let src = runtime.current_source_info();
    let mut in_tracers = Vec::new();
    for (aval, keep) in in_avals.iter().zip(keep.iter()) {
        if *keep {
            in_tracers
                .push(Arc::new(dynamic_new_arg(&trace, aval.clone(), src.clone())) as CoreIrValue);
        }
    }
    let _active = push_active_dynamic_trace(Some(trace.clone()));
    let ans = fun(&trace, &in_tracers)?;

    for (index, value) in ans.iter().enumerate() {
        if typeof_value(provider, value).is_err() {
            let extra = debug_info
                .resolve_result_paths()
                .ok()
                .and_then(|resolved| match resolved.result_paths() {
                    ResultPaths::Known(paths) => paths
                        .get(index)
                        .map(|path| format!(" at output component {path}")),
                    _ => None,
                })
                .unwrap_or_default();
            return Err(JaxprError::Core(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                format!(
                    "function {} traced for {} returned a value{} which is not a valid JAX type",
                    debug_info.func_src_info(),
                    debug_info.traced_for(),
                    extra
                ),
            ))));
        }
    }

    let mut out_tracers = Vec::with_capacity(ans.len());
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
    // Dropped inputs have no invars, so their arg names must be dropped too.
    let bound_dbg = debug_info.replace(crate::_src::linear_util::DebugInfoReplacement {
        arg_names: Some(debug_info.arg_names().map(|names| {
            names
                .iter()
                .zip(keep.iter())
                .filter(|(_, keep)| **keep)
                .map(|(name, _)| name.clone())
                .collect::<Vec<String>>()
        })),
        ..crate::_src::linear_util::DebugInfoReplacement::default()
    });
    let (jaxpr, consts) = trace.owner().to_jaxpr(&out_tracers, bound_dbg, runtime)?;
    trace.owner().invalidate();
    if runtime.enable_checks() {
        runtime.check_jaxpr(&jaxpr).map_err(JaxprError::Source)?;
    }
    let out_avals = jaxpr.out_avals();
    Ok((jaxpr, out_avals, consts))
}


mod dce_utils;
mod dynamic;
mod pe_custom;

pub use self::dce_utils::*;
pub use self::dynamic::*;
pub use self::pe_custom::*;
