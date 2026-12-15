//! Partial evaluation and Jaxpr tracing from `jax._src.interpreters.partial_eval`.
//!
//! Unresolved host-value operations (`typeof`, `valid_jaxtype`,
//! `is_literalable`, `full_lower`, `get_referent`) and ambient runtime lookups
//! (`current_jaxpr_eqn_context`, `current_source_info`, `check_jaxpr`) remain
//! behind explicit provider traits rather than guessing eager fallbacks.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock, Weak};

use indexmap::IndexMap;

use super::super::core::{
    self, AbstractValueRef, Atom, CoreIrError, CoreIrValue, DropVar, IntoAbstractValue,
    IntoJaxprParams, Jaxpr, JaxprConstructionRuntime, JaxprEqn, JaxprEqnContext, JaxprError,
    JaxprParams, JaxprReplacement, JaxprTuple, Literal, Primitive, PrimitiveRef, SourceError,
    SourceErrorClass, TraceBase, TraceOwner, TraceRef, TraceTag, Var, escaped_tracer_error,
    new_jaxpr_eqn,
};
use super::super::effects::{self, EffectTypeSet, EffectValue, Effects};
use super::super::linear_util::{DebugInfo, ResultPaths};
use super::super::source_info_util::{NameStack, SourceInfo};
use super::super::util::{self, MergeValue, ToposortNode};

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
