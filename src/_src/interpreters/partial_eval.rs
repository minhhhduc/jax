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

use super::super::core::{
    self, AbstractValueRef, Atom, CoreIrError, CoreIrValue, DropVar, EvalOutput, IntoAbstractValue,
    IntoJaxprParams, Jaxpr, JaxprConstructionRuntime, JaxprEqn, JaxprEqnContext, JaxprError,
    JaxprEvalProvider, JaxprParams, JaxprReplacement, JaxprTuple, Literal, Primitive, PrimitiveRef,
    SourceError, SourceErrorClass, TraceBase, TraceOwner, TraceRef, TraceTag, Var,
    escaped_tracer_error, new_jaxpr_eqn,
};
use super::super::effects::{self, EffectTypeSet, EffectValue, Effects};
use super::super::linear_util::{DebugInfo, ResultPaths};
use super::super::source_info_util::{NameStack, SourceInfo};
use super::super::util::{self, MergeValue, ToposortNode};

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
    let bound_dbg = debug_info.replace(super::super::linear_util::DebugInfoReplacement {
        arg_names: Some(debug_info.arg_names().map(|names| {
            names
                .iter()
                .zip(keep.iter())
                .filter(|(_, keep)| **keep)
                .map(|(name, _)| name.clone())
                .collect::<Vec<String>>()
        })),
        ..super::super::linear_util::DebugInfoReplacement::default()
    });
    let (jaxpr, consts) = trace.owner().to_jaxpr(&out_tracers, bound_dbg, runtime)?;
    trace.owner().invalidate();
    if runtime.enable_checks() {
        runtime.check_jaxpr(&jaxpr).map_err(JaxprError::Source)?;
    }
    let out_avals = jaxpr.out_avals();
    Ok((jaxpr, out_avals, consts))
}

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
            &super::super::ad_checkpoint::RematPolicy,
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
    saveable: Option<&super::super::ad_checkpoint::RematPolicy>,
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
    let default_policy = super::super::ad_checkpoint::everything_saveable();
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
            let decision = ensure_enum(policy(&super::super::ad_checkpoint::PolicyCall {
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
    saveable: Option<&super::super::ad_checkpoint::RematPolicy>,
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
    saveable: &super::super::ad_checkpoint::RematPolicy,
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
    let new_dbg = dbg.replace(super::super::linear_util::DebugInfoReplacement {
        result_paths: Some(result_paths),
        ..super::super::linear_util::DebugInfoReplacement::default()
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
    let new_dbg = dbg.replace(super::super::linear_util::DebugInfoReplacement {
        arg_names: Some(new_arg_names),
        ..super::super::linear_util::DebugInfoReplacement::default()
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
