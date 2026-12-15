//! Partial evaluation and Jaxpr tracing from `jax._src.interpreters.partial_eval`.
//!
//! Unresolved host-value operations (`typeof`, `valid_jaxtype`,
//! `is_literalable`, `full_lower`, `get_referent`) and ambient runtime lookups
//! (`current_jaxpr_eqn_context`, `current_source_info`, `check_jaxpr`) remain
//! behind explicit provider traits rather than guessing eager fallbacks.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, RwLock, Weak};

use indexmap::IndexMap;

use super::super::core::{
    self, AbstractValueRef, Atom, CoreIrError, CoreIrValue, DropVar, IntoAbstractValue,
    IntoJaxprParams, Jaxpr, JaxprConstructionRuntime, JaxprEqn, JaxprEqnContext,
    JaxprEqnReplacement, JaxprError, JaxprParams, JaxprReplacement, JaxprTuple, Literal, Primitive,
    PrimitiveRef, SourceError, SourceErrorClass, TraceBase, TraceOwner, TraceRef, TraceTag, Var,
    escaped_tracer_error, new_jaxpr_eqn,
};
use super::super::effects::{self, EffectTypeSet, EffectValue, Effects};
use super::super::linear_util::{DebugInfo, DebugInfoReplacement, ResultPaths, WrappedFun};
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
        TraceRef::new_cyclic(|weak| {
            let base = TraceBase::new(weak);
            base.set_requires_low(lower);
            Self {
                base,
                frame: RwLock::new(JaxprStackFrame::new(debug_info, auto_dce)),
                tag: TraceTag::new(),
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

/// Source `RematCases`: checkpointing / rematerialization policy for a primitive.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum RematCases {
    Recompute,
    Saveable,
    Offloadable { src: String, dst: String },
}

pub const RECOMPUTE: RematCases = RematCases::Recompute;
pub const SAVEABLE: RematCases = RematCases::Saveable;

impl RematCases {
    pub fn offloadable(src: impl Into<String>, dst: impl Into<String>) -> Self {
        Self::Offloadable {
            src: src.into(),
            dst: dst.into(),
        }
    }
}

/// Input accepted by [`ensure_enum`], matching Python `bool | RematCases`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RematCaseInput {
    Bool(bool),
    Case(RematCases),
}

impl From<bool> for RematCaseInput {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<RematCases> for RematCaseInput {
    fn from(value: RematCases) -> Self {
        Self::Case(value)
    }
}

/// Source `ensure_enum`: normalize a boolean or explicit [`RematCases`] policy.
pub fn ensure_enum(case: impl Into<RematCaseInput>) -> RematCases {
    match case.into() {
        RematCaseInput::Bool(true) => RematCases::Saveable,
        RematCaseInput::Bool(false) => RematCases::Recompute,
        RematCaseInput::Case(case) => case,
    }
}

/// Rule registered in `const_fold_rules` for folding a primitive with at least one known constant.
pub type ConstFoldRule = Arc<
    dyn Fn(
            &[Option<CoreIrValue>],
            &JaxprParams,
            &[AbstractValueRef],
        ) -> Result<Option<Vec<CoreIrValue>>, JaxprError>
        + Send
        + Sync,
>;

/// Rule registered in `forwarding_rules` mapping outputs back to equation invar indices.
pub type ForwardingRule = Arc<
    dyn Fn(&JaxprEqn) -> Result<(Vec<Option<usize>>, Option<JaxprEqn>), JaxprError> + Send + Sync,
>;

/// Custom partial-evaluation rule for `partial_eval_jaxpr_nounits`.
pub type CustomPartialEvalRule = Arc<
    dyn Fn(
            &TraceRef<JaxprTrace>,
            &JaxprEqn,
            Vec<JaxprValue>,
            &dyn PartialEvalValueProvider,
            &dyn PartialEvalRuntime,
        ) -> Result<Vec<JaxprValue>, JaxprError>
        + Send
        + Sync,
>;

static CONST_FOLD_RULES: LazyLock<RwLock<HashMap<usize, ConstFoldRule>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static FORWARDING_RULES: LazyLock<RwLock<HashMap<usize, ForwardingRule>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static CUSTOM_PARTIAL_EVAL_RULES: LazyLock<RwLock<HashMap<usize, CustomPartialEvalRule>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// Register a constant-folding rule for `primitive` (keyed by allocation identity).
pub fn register_const_fold_rule(primitive: &PrimitiveRef, rule: ConstFoldRule) {
    let previous = {
        let mut guard = CONST_FOLD_RULES
            .write()
            .expect("CONST_FOLD_RULES lock poisoned");
        guard.insert(primitive.allocation_id(), rule)
    };
    drop(previous);
}

/// Register an input-to-output forwarding rule for `primitive`.
pub fn register_forwarding_rule(primitive: &PrimitiveRef, rule: ForwardingRule) {
    let previous = {
        let mut guard = FORWARDING_RULES
            .write()
            .expect("FORWARDING_RULES lock poisoned");
        guard.insert(primitive.allocation_id(), rule)
    };
    drop(previous);
}

/// Register a custom partial-evaluation rule for `primitive` in [`partial_eval_jaxpr_nounits`].
pub fn register_custom_partial_eval_rule(primitive: &PrimitiveRef, rule: CustomPartialEvalRule) {
    let previous = {
        let mut guard = CUSTOM_PARTIAL_EVAL_RULES
            .write()
            .expect("CUSTOM_PARTIAL_EVAL_RULES lock poisoned");
        guard.insert(primitive.allocation_id(), rule)
    };
    drop(previous);
}

/// Source `try_constant_folding`: invoke registered constant folding when any input is known.
pub fn try_constant_folding(
    primitive: &PrimitiveRef,
    tracers: &[DynamicJaxprTracer],
    params: &JaxprParams,
    out_avals: &[AbstractValueRef],
) -> Result<Option<Vec<CoreIrValue>>, JaxprError> {
    let rule = {
        let guard = CONST_FOLD_RULES
            .read()
            .expect("CONST_FOLD_RULES lock poisoned");
        guard.get(&primitive.allocation_id()).cloned()
    };
    let Some(rule) = rule else {
        return Ok(None);
    };
    let consts_in: Vec<Option<CoreIrValue>> = tracers
        .iter()
        .map(|tracer| dynamic_get_const(tracer.trace(), tracer))
        .collect();
    if consts_in.iter().any(Option::is_some) {
        rule(&consts_in, params, out_avals)
    } else {
        Ok(None)
    }
}

/// Source `_jaxpr_forwarding`: compute which `invars` index each output forwards from, if any.
pub fn jaxpr_forwarding(jaxpr: &Jaxpr) -> Result<Vec<Option<usize>>, JaxprError> {
    let invars = jaxpr
        .invars()
        .read()
        .expect("Jaxpr invars lock poisoned")
        .clone();
    let eqns = jaxpr
        .eqns()
        .read()
        .expect("Jaxpr eqns lock poisoned")
        .clone();
    let outvars = jaxpr
        .outvars()
        .read()
        .expect("Jaxpr outvars lock poisoned")
        .clone();

    let mut fwds: HashMap<usize, Atom> = invars
        .iter()
        .map(|var| (var.allocation_id(), Atom::Var(var.clone())))
        .collect();

    for eqn in &eqns {
        let rule = {
            let guard = FORWARDING_RULES
                .read()
                .expect("FORWARDING_RULES lock poisoned");
            guard.get(&eqn.primitive().allocation_id()).cloned()
        };
        let Some(rule) = rule else {
            continue;
        };
        let orig_invars = eqn
            .invars()
            .read()
            .expect("JaxprEqn invars lock poisoned")
            .clone();
        let new_invars: Vec<Atom> = orig_invars
            .iter()
            .map(|atom| match atom {
                Atom::Literal(_) => atom.clone(),
                Atom::Var(var) => fwds
                    .get(&var.allocation_id())
                    .cloned()
                    .unwrap_or_else(|| atom.clone()),
            })
            .collect();
        let eqn_sub = eqn.replace(JaxprEqnReplacement {
            invars: Some(new_invars.clone()),
            ..Default::default()
        });
        let (fwd_idx, _) = rule(&eqn_sub)?;
        let out_list = eqn
            .outvars()
            .read()
            .expect("JaxprEqn outvars lock poisoned")
            .clone();
        for (v_orig, idx) in out_list.iter().zip(fwd_idx) {
            if let Some(idx) = idx {
                fwds.insert(v_orig.allocation_id(), new_invars[idx].clone());
            }
        }
    }

    let idxs: HashMap<usize, usize> = invars
        .iter()
        .enumerate()
        .map(|(i, var)| (var.allocation_id(), i))
        .collect();

    Ok(outvars
        .iter()
        .map(|atom| match atom {
            Atom::Literal(_) => None,
            Atom::Var(var) => match fwds.get(&var.allocation_id()) {
                Some(Atom::Var(src)) => idxs.get(&src.allocation_id()).copied(),
                _ => None,
            },
        })
        .collect())
}

/// Source `prune_jaxpr_outputs`: keep only outputs whose mask bit is `true`.
pub fn prune_jaxpr_outputs(
    jaxpr: &Jaxpr,
    used_outputs: &[bool],
    runtime: &dyn PartialEvalRuntime,
) -> Result<Jaxpr, JaxprError> {
    let old_outvars = jaxpr
        .outvars()
        .read()
        .expect("Jaxpr outvars lock poisoned")
        .clone();
    if used_outputs.len() != old_outvars.len() {
        return Err(JaxprError::Assertion {
            message: format!(
                "prune_jaxpr_outputs used_outputs length {} does not match outvars {}",
                used_outputs.len(),
                old_outvars.len()
            ),
        });
    }
    let outvars: Vec<Atom> = old_outvars
        .into_iter()
        .zip(used_outputs.iter().copied())
        .filter_map(|(atom, keep)| keep.then_some(atom))
        .collect();
    let old_dbg = jaxpr.debug_info();
    let result_paths = match old_dbg.filter_result_paths(used_outputs) {
        Some(paths) => ResultPaths::Known(paths.into()),
        None => ResultPaths::Unknown,
    };
    let dbg = DebugInfo::new(
        old_dbg.traced_for().as_ref(),
        old_dbg.func_src_info().as_ref(),
        old_dbg.arg_names().map(|names| names.to_vec()),
        result_paths,
    );
    let new_jaxpr = jaxpr.replace(
        runtime,
        JaxprReplacement {
            outvars: Some(Some(outvars)),
            debug_info: Some(dbg),
            ..Default::default()
        },
    )?;
    if runtime.enable_checks() {
        runtime
            .check_jaxpr(&new_jaxpr)
            .map_err(JaxprError::Source)?;
    }
    Ok(new_jaxpr)
}

fn atom_identity_key(atom: &Atom) -> (bool, usize) {
    match atom {
        Atom::Var(var) => (false, var.allocation_id()),
        Atom::Literal(lit) => (true, Arc::as_ptr(&lit.val()) as *const () as usize),
    }
}

/// Source `dedup_jaxpr_outputs`: prune duplicated suffix outputs and return forwarding indices.
pub fn dedup_jaxpr_outputs(
    jaxpr: &Jaxpr,
    num_kept_prefix: usize,
    fwdable_prefix: Option<&[bool]>,
    runtime: &dyn PartialEvalRuntime,
) -> Result<(Jaxpr, Vec<Option<usize>>), JaxprError> {
    let outvars = jaxpr
        .outvars()
        .read()
        .expect("Jaxpr outvars lock poisoned")
        .clone();
    if num_kept_prefix > outvars.len() {
        return Err(JaxprError::Assertion {
            message: format!(
                "dedup_jaxpr_outputs num_kept_prefix {} exceeds outvars {}",
                num_kept_prefix,
                outvars.len()
            ),
        });
    }
    let parts = util::split_list(&outvars, &[num_kept_prefix]);
    let prefix_vars = &parts[0];
    let rest_vars = &parts[1];
    let fwdable: Vec<bool> = match fwdable_prefix {
        Some(mask) => {
            if mask.len() != num_kept_prefix {
                return Err(JaxprError::Assertion {
                    message: format!(
                        "dedup_jaxpr_outputs fwdable_prefix length {} does not match prefix {}",
                        mask.len(),
                        num_kept_prefix
                    ),
                });
            }
            mask.to_vec()
        }
        None => vec![true; num_kept_prefix],
    };

    let mut idx_map: HashMap<(bool, usize), usize> = HashMap::new();
    for (i, (atom, can_fwd)) in prefix_vars.iter().zip(fwdable).enumerate() {
        if can_fwd {
            idx_map.insert(atom_identity_key(atom), i);
        }
    }

    let mut num_kept = num_kept_prefix;
    let mut out_fwd: Vec<Option<usize>> = vec![None; num_kept_prefix];
    for atom in rest_vars {
        let key = atom_identity_key(atom);
        let fwd = idx_map.get(&key).copied();
        if fwd.is_none() {
            idx_map.insert(key, num_kept);
            num_kept += 1;
        }
        out_fwd.push(fwd);
    }
    let keep_mask: Vec<bool> = out_fwd.iter().map(Option::is_none).collect();
    let pruned = prune_jaxpr_outputs(jaxpr, &keep_mask, runtime)?;
    Ok((pruned, out_fwd))
}

/// Source `close_jaxpr`: return `jaxpr` as a closed `Jaxpr`.
pub fn close_jaxpr(jaxpr: &Jaxpr) -> Jaxpr {
    jaxpr.clone()
}

fn reorder_by_mask<T: Clone>(items: &[T], to_move: &[bool]) -> Vec<T> {
    let mut out = Vec::with_capacity(items.len());
    for (item, &move_front) in items.iter().zip(to_move) {
        if move_front {
            out.push(item.clone());
        }
    }
    for (item, &move_front) in items.iter().zip(to_move) {
        if !move_front {
            out.push(item.clone());
        }
    }
    out
}

/// Source `move_binders_to_front`: move selected `invars` (and matching `arg_names`) to the front.
pub fn move_binders_to_front(
    closed_jaxpr: &Jaxpr,
    to_move: &[bool],
    runtime: &dyn PartialEvalRuntime,
) -> Result<Jaxpr, JaxprError> {
    let old_invars = closed_jaxpr
        .invars()
        .read()
        .expect("Jaxpr invars lock poisoned")
        .clone();
    if old_invars.len() != to_move.len() {
        return Err(JaxprError::Assertion {
            message: format!(
                "move_binders_to_front expected mask length {}, got {}",
                old_invars.len(),
                to_move.len()
            ),
        });
    }
    let new_invars = reorder_by_mask(&old_invars, to_move);
    let old_dbg = closed_jaxpr.debug_info();
    let new_arg_names = old_dbg.arg_names().map(|names| {
        if names.len() == old_invars.len() {
            reorder_by_mask(names, to_move)
        } else {
            let lead = names.len().saturating_sub(old_invars.len());
            let mut reordered = names[..lead].to_vec();
            reordered.extend(reorder_by_mask(&names[lead..], to_move));
            reordered
        }
    });
    let dbg = old_dbg.replace(DebugInfoReplacement {
        arg_names: Some(new_arg_names),
        ..Default::default()
    });
    closed_jaxpr.replace(
        runtime,
        JaxprReplacement {
            invars: Some(Some(new_invars)),
            debug_info: Some(dbg),
            ..Default::default()
        },
    )
}

/// Source `move_binders_to_back`: move selected `invars` to the back while keeping relative order.
pub fn move_binders_to_back(
    closed_jaxpr: &Jaxpr,
    to_move: &[bool],
    runtime: &dyn PartialEvalRuntime,
) -> Result<Jaxpr, JaxprError> {
    let invar_len = closed_jaxpr
        .invars()
        .read()
        .expect("Jaxpr invars lock poisoned")
        .len();
    if to_move.len() > invar_len {
        return Err(JaxprError::Assertion {
            message: format!(
                "move_binders_to_back mask length {} exceeds invars {}",
                to_move.len(),
                invar_len
            ),
        });
    }
    let mut padded = Vec::with_capacity(invar_len);
    padded.extend(to_move.iter().copied());
    padded.resize(invar_len, false);
    let inverted: Vec<bool> = padded.into_iter().map(|flag| !flag).collect();
    move_binders_to_front(closed_jaxpr, &inverted, runtime)
}

fn core_ir_ptr_id(val: &CoreIrValue) -> usize {
    Arc::as_ptr(val) as *const () as usize
}

/// Source `_include_consts_in_fwds`: prepend closed constants into forwarded residual indices.
pub fn include_consts_in_fwds(
    consts: &[CoreIrValue],
    fwds: &[Option<usize>],
    residuals: &[CoreIrValue],
) -> Result<(Vec<Option<usize>>, Vec<CoreIrValue>), JaxprError> {
    let Some(max_f) = fwds.iter().copied().flatten().max() else {
        return Ok((fwds.to_vec(), residuals.to_vec()));
    };
    let dummys: Vec<CoreIrValue> = (0..=max_f).map(|_| Arc::new(()) as CoreIrValue).collect();
    let mut res_iter = residuals.iter().cloned();
    let mut combined = Vec::with_capacity(fwds.len());
    for fwd in fwds {
        match fwd {
            None => {
                let Some(next_res) = res_iter.next() else {
                    return Err(JaxprError::Assertion {
                        message: "include_consts_in_fwds ran out of residuals".to_owned(),
                    });
                };
                combined.push(next_res);
            }
            Some(idx) => combined.push(Arc::clone(&dummys[*idx])),
        }
    }
    if res_iter.next().is_some() {
        return Err(JaxprError::Assertion {
            message: "include_consts_in_fwds had trailing unconsumed residuals".to_owned(),
        });
    }

    let mut idxs: HashMap<usize, usize> = HashMap::new();
    for (i, item) in consts.iter().chain(dummys.iter()).enumerate() {
        idxs.insert(core_ir_ptr_id(item), i);
    }
    let new_fwds: Vec<Option<usize>> = combined
        .iter()
        .map(|item| idxs.get(&core_ir_ptr_id(item)).copied())
        .collect();
    let remaining_residuals: Vec<CoreIrValue> = combined
        .into_iter()
        .filter(|item| !idxs.contains_key(&core_ir_ptr_id(item)))
        .collect();
    Ok((new_fwds, remaining_residuals))
}

struct KnownTracerValueProvider<'a>(&'a dyn PartialEvalValueProvider);

impl PartialEvalValueProvider for KnownTracerValueProvider<'_> {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        if let Some(tracer) = val.downcast_ref::<DynamicJaxprTracer>() {
            Ok(tracer.aval())
        } else {
            self.0.typeof_val(val)
        }
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        val.downcast_ref::<DynamicJaxprTracer>().is_some() || self.0.valid_jaxtype(val)
    }

    fn is_literalable(&self, val: &CoreIrValue) -> bool {
        if val.downcast_ref::<DynamicJaxprTracer>().is_some() {
            false
        } else {
            self.0.is_literalable(val)
        }
    }

    fn full_lower_value(&self, val: CoreIrValue) -> CoreIrValue {
        if val.downcast_ref::<DynamicJaxprTracer>().is_some() {
            val
        } else {
            self.0.full_lower_value(val)
        }
    }

    fn get_referent_value(&self, val: CoreIrValue) -> CoreIrValue {
        if val.downcast_ref::<DynamicJaxprTracer>().is_some() {
            val
        } else {
            self.0.get_referent_value(val)
        }
    }
}

fn known_val_to_dynamic_tracer(
    known_trace: &TraceRef<DynamicJaxprTrace>,
    atom_or_val: Result<&Atom, ()>,
    val: CoreIrValue,
    src: SourceInfo,
    provider: &dyn PartialEvalValueProvider,
) -> Result<DynamicJaxprTracer, CoreIrError> {
    if let Ok(Atom::Literal(literal)) = atom_or_val {
        return Ok(dynamic_literal_to_tracer(known_trace, literal, src));
    }
    if let Some(tracer) = val.downcast_ref::<DynamicJaxprTracer>()
        && tracer.trace().same_identity(known_trace)
    {
        return Ok(tracer.clone());
    }
    dynamic_new_const(known_trace, val, src, None, provider)
}

fn subst_effects_from_dynamic_env(
    effects: &Effects,
    eqn_invars: &[Atom],
    mapped_tracers: &[DynamicJaxprTracer],
) -> Effects {
    if effects.is_empty() {
        return effects.clone();
    }
    let mut var_map: HashMap<usize, Var> = HashMap::new();
    for (atom, tracer) in eqn_invars.iter().zip(mapped_tracers) {
        if let (Atom::Var(orig_var), Atom::Var(new_var)) = (atom, tracer.val()) {
            var_map.insert(orig_var.allocation_id(), new_var);
        }
    }
    core::subst_input_effects(effects, &|var| var_map.get(&var.allocation_id()).cloned())
}

fn subst_effects_from_jaxpr_env(
    effects: &Effects,
    eqn_invars: &[Atom],
    mapped_tracers: &[JaxprTracer],
    t_to_placeholder: &HashMap<usize, Var>,
) -> Effects {
    if effects.is_empty() {
        return effects.clone();
    }
    let mut var_map: HashMap<usize, Var> = HashMap::new();
    for (atom, tracer) in eqn_invars.iter().zip(mapped_tracers) {
        if let Atom::Var(orig_var) = atom
            && let Some(new_var) = t_to_placeholder.get(&tracer.allocation_id())
        {
            var_map.insert(orig_var.allocation_id(), new_var.clone());
        }
    }
    core::subst_input_effects(effects, &|var| var_map.get(&var.allocation_id()).cloned())
}

/// Return tuple `(jaxpr_known, jaxpr_unknown, out_unknowns, res_avals, fwds)` for
/// [`partial_eval_jaxpr_nounits_fwd`].
pub type PartialEvalFwdOutput = (
    Jaxpr,
    Jaxpr,
    Vec<bool>,
    Vec<AbstractValueRef>,
    Vec<Option<usize>>,
);

/// Source `partial_eval_jaxpr_nounits_fwd`: unzip a closed jaxpr into known and unknown parts
/// while preserving residual forwarding information.
pub fn partial_eval_jaxpr_nounits_fwd(
    jaxpr: &Jaxpr,
    unknowns: &[bool],
    instantiate: Instantiate,
    fwd: BoolOrMask,
    provider: &dyn PartialEvalValueProvider,
    runtime: &dyn PartialEvalRuntime,
) -> Result<PartialEvalFwdOutput, JaxprError> {
    let orig_invars = jaxpr
        .invars()
        .read()
        .expect("Jaxpr invars lock poisoned")
        .clone();
    let orig_constvars = jaxpr
        .constvars()
        .read()
        .expect("Jaxpr constvars lock poisoned")
        .clone();
    let orig_consts = jaxpr
        .consts()
        .read()
        .expect("Jaxpr consts lock poisoned")
        .clone();
    if unknowns.len() != orig_invars.len() {
        return Err(JaxprError::Assertion {
            message: format!(
                "partial_eval_jaxpr_nounits expected {} unknowns, got {}",
                orig_invars.len(),
                unknowns.len()
            ),
        });
    }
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

    let known_trace = DynamicJaxprTrace::new(
        Some(jaxpr.debug_info().with_unknown_names()),
        None,
        false,
        false,
    );
    let root_src = runtime.current_source_info();
    let mut known_vals_in: Vec<CoreIrValue> = Vec::new();
    let mut in_pvals: Vec<PartialVal> = Vec::with_capacity(orig_invars.len());
    for (var, &is_unknown) in orig_invars.iter().zip(unknowns) {
        if is_unknown {
            in_pvals.push(PartialVal::unknown(var.aval()));
        } else {
            let known_tracer = dynamic_new_arg(&known_trace, var.aval(), root_src.clone());
            let known_val: CoreIrValue = Arc::new(known_tracer);
            known_vals_in.push(Arc::clone(&known_val));
            in_pvals.push(PartialVal::known(known_val));
        }
    }

    let known_provider = KnownTracerValueProvider(provider);
    let fwd_res = trace_to_subjaxpr_nounits_fwd(
        |unknown_trace, in_vals| {
            let mut env: HashMap<usize, JaxprValue> = HashMap::new();
            for (const_var, const_val) in orig_constvars.iter().zip(orig_consts.iter()) {
                env.insert(
                    const_var.allocation_id(),
                    JaxprValue::Known(Arc::clone(const_val)),
                );
            }
            for (in_var, in_val) in orig_invars.iter().zip(in_vals) {
                env.insert(in_var.allocation_id(), in_val);
            }

            for eqn in &orig_eqns {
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
                let mut in_vals_eqn = Vec::with_capacity(eqn_invars.len());
                for atom in &eqn_invars {
                    match atom {
                        Atom::Literal(lit) => in_vals_eqn.push(JaxprValue::Known(lit.val())),
                        Atom::Var(var) => {
                            let val = env.get(&var.allocation_id()).cloned().ok_or_else(|| {
                                JaxprError::Core(CoreIrError::KeyError { key: var.clone() })
                            })?;
                            in_vals_eqn.push(val);
                        }
                    }
                }

                let custom_rule = {
                    let guard = CUSTOM_PARTIAL_EVAL_RULES
                        .read()
                        .expect("CUSTOM_PARTIAL_EVAL_RULES lock poisoned");
                    guard.get(&eqn.primitive().allocation_id()).cloned()
                };
                let out_vals: Vec<JaxprValue> = if let Some(rule) = custom_rule {
                    rule(unknown_trace, eqn, in_vals_eqn, &known_provider, runtime)?
                } else if in_vals_eqn
                    .iter()
                    .all(|val| matches!(val, JaxprValue::Known(_)))
                {
                    let eqn_src = eqn
                        .source_info()
                        .downcast_ref::<SourceInfo>()
                        .cloned()
                        .unwrap_or_else(|| runtime.current_source_info());
                    let eqn_ctx = eqn.ctx().downcast_ref::<JaxprEqnContext>().cloned();
                    let mut known_in_tracers = Vec::with_capacity(in_vals_eqn.len());
                    for (atom, val) in eqn_invars.iter().zip(in_vals_eqn) {
                        let JaxprValue::Known(core_val) = val else {
                            unreachable!("checked all known");
                        };
                        let tracer = known_val_to_dynamic_tracer(
                            &known_trace,
                            Ok(atom),
                            core_val,
                            eqn_src.clone(),
                            &known_provider,
                        )
                        .map_err(JaxprError::Core)?;
                        known_in_tracers.push(tracer);
                    }
                    let out_avals: Vec<AbstractValueRef> =
                        eqn_outvars.iter().map(Var::aval).collect();
                    let mapped_effs = subst_effects_from_dynamic_env(
                        &eqn.effects(),
                        &eqn_invars,
                        &known_in_tracers,
                    );
                    let out_tracers = dynamic_emit_eqn(
                        &known_trace,
                        known_in_tracers,
                        out_avals,
                        eqn.primitive(),
                        eqn.params(),
                        mapped_effs,
                        Some(eqn_src),
                        eqn_ctx,
                        runtime,
                    )
                    .map_err(JaxprError::Source)?;
                    out_tracers
                        .into_iter()
                        .map(|tracer| JaxprValue::Known(Arc::new(tracer) as CoreIrValue))
                        .collect()
                } else {
                    let eqn_src = eqn
                        .source_info()
                        .downcast_ref::<SourceInfo>()
                        .cloned()
                        .unwrap_or_else(|| runtime.current_source_info());
                    let eqn_ctx = eqn.ctx().downcast_ref::<JaxprEqnContext>().cloned();
                    let mut unk_in_tracers = Vec::with_capacity(in_vals_eqn.len());
                    let mut placeholder_map: HashMap<usize, Var> = HashMap::new();
                    for (atom, val) in eqn_invars.iter().zip(in_vals_eqn) {
                        let tracer = match val {
                            JaxprValue::Tracer(tracer) => tracer,
                            JaxprValue::Known(const_val) => {
                                if let Atom::Literal(lit) = atom {
                                    new_instantiated_literal(
                                        unknown_trace,
                                        lit.val(),
                                        &known_provider,
                                    )
                                    .map_err(JaxprError::Core)?
                                } else {
                                    let const_tracer =
                                        new_const(unknown_trace, const_val, &known_provider)
                                            .map_err(JaxprError::Core)?;
                                    instantiate_const(unknown_trace, &const_tracer, &known_provider)
                                        .map_err(JaxprError::Core)?
                                }
                            }
                        };
                        if let Atom::Var(orig_var) = atom {
                            placeholder_map.insert(tracer.allocation_id(), orig_var.clone());
                        }
                        unk_in_tracers.push(tracer);
                    }
                    let mapped_effs = subst_effects_from_jaxpr_env(
                        &eqn.effects(),
                        &eqn_invars,
                        &unk_in_tracers,
                        &placeholder_map,
                    );
                    let unk_out_tracers: Vec<JaxprTracer> = eqn_outvars
                        .iter()
                        .map(|var| {
                            JaxprTracer::new_unknown(unknown_trace.clone(), var.aval(), None)
                        })
                        .collect();
                    let recipe = new_eqn_recipe(
                        unknown_trace,
                        unk_in_tracers.clone(),
                        &unk_out_tracers,
                        eqn.primitive(),
                        eqn.params(),
                        mapped_effs.clone(),
                        eqn_src,
                        eqn_ctx,
                        runtime,
                    )
                    .map_err(JaxprError::Source)?;
                    for tracer in &unk_out_tracers {
                        tracer.set_recipe(Some(JaxprTracerRecipe::JaxprEqnRecipe(Arc::clone(
                            &recipe,
                        ))));
                    }
                    if !effects::partial_eval_kept_effects
                        .filter_in(mapped_effs.iter().cloned())
                        .is_empty()
                    {
                        unknown_trace
                            .owner()
                            .push_effect_handle(EffectHandle::new(unk_in_tracers, recipe));
                    }
                    unk_out_tracers
                        .into_iter()
                        .map(JaxprValue::Tracer)
                        .collect()
                };

                for (out_var, out_val) in eqn_outvars.iter().zip(out_vals) {
                    env.insert(out_var.allocation_id(), out_val);
                }
            }

            let mut out_vals = Vec::with_capacity(orig_outvars.len());
            for atom in &orig_outvars {
                match atom {
                    Atom::Literal(lit) => out_vals.push(JaxprValue::Known(lit.val())),
                    Atom::Var(var) => {
                        let val = env.get(&var.allocation_id()).cloned().ok_or_else(|| {
                            JaxprError::Core(CoreIrError::KeyError { key: var.clone() })
                        })?;
                        out_vals.push(val);
                    }
                }
            }
            Ok(out_vals)
        },
        TraceTag::new(),
        (*jaxpr.debug_info()).clone(),
        instantiate,
        &in_pvals,
        &known_provider,
        runtime,
    )?;

    let jaxpr_unknown = convert_constvars_jaxpr(&fwd_res.jaxpr)?;
    let out_unknowns: Vec<bool> = fwd_res
        .out_pvals
        .iter()
        .map(|pval| !pval.is_known())
        .collect();
    let (out_fwds, residuals) = match fwd {
        BoolOrMask::All(false) => {
            let mut res_iter = fwd_res.pruned_consts.into_iter();
            let mut expanded = Vec::with_capacity(fwd_res.fwds.len());
            for f in &fwd_res.fwds {
                match f {
                    None => {
                        expanded.push(res_iter.next().expect("residual count matches None fwds"))
                    }
                    Some(idx) => expanded.push(Arc::clone(&known_vals_in[*idx])),
                }
            }
            if res_iter.next().is_some() {
                return Err(JaxprError::Assertion {
                    message: "partial_eval_jaxpr_nounits unexpected extra residual".to_owned(),
                });
            }
            (vec![None; fwd_res.fwds.len()], expanded)
        }
        BoolOrMask::All(true) => {
            include_consts_in_fwds(&orig_consts, &fwd_res.fwds, &fwd_res.pruned_consts)?
        }
        BoolOrMask::Mask(mask) => {
            if mask.len() != unknowns.len() {
                return Err(JaxprError::Assertion {
                    message: format!(
                        "partial_eval_jaxpr_nounits_fwd mask length {} does not match invars {}",
                        mask.len(),
                        unknowns.len()
                    ),
                });
            }
            let fwd_known: Vec<bool> = mask
                .iter()
                .zip(unknowns.iter().copied())
                .filter_map(|(&f, uk)| (!uk).then_some(f))
                .collect();
            let mut res_iter = fwd_res.pruned_consts.into_iter();
            let mut kept_residuals = Vec::new();
            let mut filtered_fwds = Vec::with_capacity(fwd_res.fwds.len());
            for f in &fwd_res.fwds {
                match f {
                    None => {
                        kept_residuals.push(res_iter.next().expect("residual matches None fwd"));
                        filtered_fwds.push(None);
                    }
                    Some(idx) if !fwd_known[*idx] => {
                        kept_residuals.push(Arc::clone(&known_vals_in[*idx]));
                        filtered_fwds.push(None);
                    }
                    Some(idx) => filtered_fwds.push(Some(*idx)),
                }
            }
            if res_iter.next().is_some() {
                return Err(JaxprError::Assertion {
                    message: "partial_eval_jaxpr_nounits_fwd unexpected extra residual".to_owned(),
                });
            }
            include_consts_in_fwds(&orig_consts, &filtered_fwds, &kept_residuals)?
        }
    };

    let res_avals: Vec<AbstractValueRef> = residuals
        .iter()
        .map(|val| known_provider.typeof_val(val))
        .collect::<Result<_, _>>()
        .map_err(JaxprError::Core)?;

    let mut known_out_vals: Vec<CoreIrValue> = fwd_res
        .out_pvals
        .iter()
        .filter_map(|pval| pval.get_known())
        .collect();
    known_out_vals.extend(residuals);

    let mut known_out_tracers = Vec::with_capacity(known_out_vals.len());
    for val in known_out_vals {
        let tracer = known_val_to_dynamic_tracer(
            &known_trace,
            Err(()),
            val,
            root_src.clone(),
            &known_provider,
        )
        .map_err(JaxprError::Core)?;
        known_out_tracers.push(tracer);
    }

    let (known_raw, known_consts) = known_trace.owner().to_jaxpr(
        &known_out_tracers,
        jaxpr.debug_info().with_unknown_names(),
        runtime,
    )?;
    let closed_jaxpr_known = known_raw.with_consts(known_consts)?;
    if runtime.enable_checks() {
        runtime
            .check_jaxpr(&closed_jaxpr_known)
            .map_err(JaxprError::Source)?;
        runtime
            .check_jaxpr(&jaxpr_unknown)
            .map_err(JaxprError::Source)?;
    }

    Ok((
        closed_jaxpr_known,
        jaxpr_unknown,
        out_unknowns,
        res_avals,
        out_fwds,
    ))
}

/// Source `partial_eval_jaxpr_nounits`: unzip a closed jaxpr into `(known, unknown, out_unknowns, res_avals)`.
pub fn partial_eval_jaxpr_nounits(
    jaxpr: &Jaxpr,
    unknowns: &[bool],
    instantiate: Instantiate,
    provider: &dyn PartialEvalValueProvider,
    runtime: &dyn PartialEvalRuntime,
) -> Result<(Jaxpr, Jaxpr, Vec<bool>, Vec<AbstractValueRef>), JaxprError> {
    let (known, unknown, out_unknowns, res_avals, _fwds) = partial_eval_jaxpr_nounits_fwd(
        jaxpr,
        unknowns,
        instantiate,
        BoolOrMask::All(false),
        provider,
        runtime,
    )?;
    Ok((known, unknown, out_unknowns, res_avals))
}

/// Source `TracerAsName`: hash/compare tracers by their underlying referent allocation identity.
#[derive(Clone, Debug)]
pub struct TracerAsName {
    referent: CoreIrValue,
}

impl TracerAsName {
    pub fn from_val(val: CoreIrValue, provider: &dyn PartialEvalValueProvider) -> Self {
        Self {
            referent: provider.get_referent_value(val),
        }
    }

    pub fn new(referent: CoreIrValue) -> Self {
        Self { referent }
    }

    pub fn referent(&self) -> &CoreIrValue {
        &self.referent
    }
}

impl PartialEq for TracerAsName {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.referent, &other.referent)
    }
}

impl Eq for TracerAsName {}

impl Hash for TracerAsName {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (Arc::as_ptr(&self.referent) as *const () as usize).hash(state);
    }
}

fn dynamic_literal_to_tracer(
    trace: &TraceRef<DynamicJaxprTrace>,
    literal: &Literal,
    source_info: SourceInfo,
) -> DynamicJaxprTracer {
    let debug_info = trace.owner().debug_info();
    DynamicJaxprTracer {
        inner: Arc::new(DynamicJaxprTracerInner {
            trace: trace.clone(),
            aval: literal.aval(),
            val: Atom::Literal(literal.clone()),
            line_info: Some(source_info),
            debug_info,
            parent: None,
            const_var: None,
        }),
    }
}

/// Source `inline_jaxpr_into_trace`: inline `jaxpr` equations into an active [`DynamicJaxprTrace`].
pub fn inline_jaxpr_into_trace(
    trace: &TraceRef<DynamicJaxprTrace>,
    src: &SourceInfo,
    jaxpr: &Jaxpr,
    consts: &[CoreIrValue],
    arg_tracers: &[DynamicJaxprTracer],
    provider: &dyn PartialEvalValueProvider,
    runtime: &dyn PartialEvalRuntime,
) -> Result<Vec<DynamicJaxprTracer>, JaxprError> {
    let all_invars = jaxpr
        .all_invars()
        .read()
        .expect("Jaxpr all_invars lock poisoned")
        .clone();
    let constvar_len = jaxpr
        .constvars()
        .read()
        .expect("Jaxpr constvars lock poisoned")
        .len();
    if consts.len() != constvar_len {
        return Err(JaxprError::Assertion {
            message: format!(
                "inline_jaxpr_into_trace expected {} consts, got {}",
                constvar_len,
                consts.len()
            ),
        });
    }
    let expected_args = all_invars.len() - constvar_len;
    if arg_tracers.len() != expected_args {
        return Err(JaxprError::Assertion {
            message: format!(
                "inline_jaxpr_into_trace expected {} args, got {}",
                expected_args,
                arg_tracers.len()
            ),
        });
    }

    let mut env: HashMap<usize, DynamicJaxprTracer> = HashMap::new();
    let mut const_tracers = Vec::with_capacity(consts.len());
    for c in consts {
        const_tracers.push(
            dynamic_new_const(trace, Arc::clone(c), src.clone(), None, provider)
                .map_err(JaxprError::Core)?,
        );
    }
    for (var, tracer) in all_invars
        .iter()
        .zip(const_tracers.into_iter().chain(arg_tracers.iter().cloned()))
    {
        env.insert(var.allocation_id(), tracer);
    }

    let eqns = jaxpr
        .eqns()
        .read()
        .expect("Jaxpr eqns lock poisoned")
        .clone();
    for eqn in eqns {
        let eqn_src = eqn.source_info().downcast_ref::<SourceInfo>().cloned();
        let src_ = match eqn_src {
            Some(ref es) if !es.name_stack().is_empty() => {
                src.replace(None, Some(src.name_stack().add(es.name_stack())))
            }
            _ => src.clone(),
        };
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
        let mut in_tracers = Vec::with_capacity(eqn_invars.len());
        for atom in &eqn_invars {
            in_tracers.push(inline_atom_from_env(trace, &env, atom, &src_)?);
        }
        let out_avals: Vec<AbstractValueRef> = eqn_outvars.iter().map(Var::aval).collect();

        let out_tracers = if let Some(folded_consts) =
            try_constant_folding(&eqn.primitive(), &in_tracers, &eqn.params(), &out_avals)?
        {
            if folded_consts.len() != out_avals.len() {
                return Err(JaxprError::Assertion {
                    message: format!(
                        "try_constant_folding returned {} values for {} outvars",
                        folded_consts.len(),
                        out_avals.len()
                    ),
                });
            }
            let mut folded_tracers = Vec::with_capacity(folded_consts.len());
            for (c, aval) in folded_consts.into_iter().zip(out_avals) {
                folded_tracers.push(
                    dynamic_new_const(trace, c, src_.clone(), Some(aval), provider)
                        .map_err(JaxprError::Core)?,
                );
            }
            folded_tracers
        } else {
            let eqn_ctx = eqn.ctx().downcast_ref::<JaxprEqnContext>().cloned();
            let effs = subst_effects_from_dynamic_env(&eqn.effects(), &eqn_invars, &in_tracers);
            dynamic_emit_eqn(
                trace,
                in_tracers,
                out_avals,
                eqn.primitive(),
                eqn.params(),
                effs,
                Some(src_),
                eqn_ctx,
                runtime,
            )
            .map_err(JaxprError::Source)?
        };
        for (out_var, out_tracer) in eqn_outvars.into_iter().zip(out_tracers) {
            env.entry(out_var.allocation_id()).or_insert(out_tracer);
        }
    }

    let outvars = jaxpr
        .outvars()
        .read()
        .expect("Jaxpr outvars lock poisoned")
        .clone();
    outvars
        .iter()
        .map(|atom| inline_atom_from_env(trace, &env, atom, src))
        .collect()
}

fn inline_atom_from_env(
    trace: &TraceRef<DynamicJaxprTrace>,
    env: &HashMap<usize, DynamicJaxprTracer>,
    atom: &Atom,
    atom_src: &SourceInfo,
) -> Result<DynamicJaxprTracer, JaxprError> {
    match atom {
        Atom::Literal(literal) => Ok(dynamic_literal_to_tracer(trace, literal, atom_src.clone())),
        Atom::Var(var) => env
            .get(&var.allocation_id())
            .cloned()
            .ok_or_else(|| JaxprError::Core(CoreIrError::KeyError { key: var.clone() })),
    }
}

fn unpack_dynamic_outputs(ans: CoreIrValue) -> Vec<CoreIrValue> {
    if let Some(tuple) = ans.downcast_ref::<JaxprTuple>() {
        tuple.items().to_vec()
    } else if let Some(items) = ans.downcast_ref::<Vec<CoreIrValue>>() {
        items.clone()
    } else {
        vec![ans]
    }
}

fn check_returned_jaxtypes(
    dbg: &DebugInfo,
    outputs: &[CoreIrValue],
    provider: &dyn PartialEvalValueProvider,
) -> Result<(), JaxprError> {
    let resolved_paths = dbg.resolve_result_paths().ok();
    for (i, val) in outputs.iter().enumerate() {
        if !provider.valid_jaxtype(val) {
            let extra = match &resolved_paths {
                Some(resolved) => match resolved.result_paths() {
                    ResultPaths::Known(paths) if i < paths.len() => {
                        let suffix = paths[i].strip_prefix("result").unwrap_or(&paths[i]);
                        if suffix.is_empty() {
                            String::new()
                        } else {
                            format!(" at output component {suffix}")
                        }
                    }
                    _ => String::new(),
                },
                None => String::new(),
            };
            return Err(JaxprError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                format!(
                    "function {} traced for {} returned an invalid JAX value{extra}",
                    dbg.func_src_info(),
                    dbg.traced_for(),
                ),
            )));
        }
    }
    Ok(())
}

/// Source `trace_to_jaxpr_dynamic`: trace `fun` into a `(Jaxpr, out_avals, consts)` triple
/// using [`DynamicJaxprTrace`].
pub fn trace_to_jaxpr_dynamic(
    fun: &WrappedFun,
    in_avals: &[AbstractValueRef],
    keep_inputs: Option<&[bool]>,
    lower: bool,
    auto_dce: bool,
    provider: &dyn PartialEvalValueProvider,
    runtime: &dyn PartialEvalRuntime,
) -> Result<(Jaxpr, Vec<AbstractValueRef>, Vec<CoreIrValue>), JaxprError> {
    let dbg = fun.debug_info().clone();
    if runtime.enable_checks() {
        dbg.try_assert_arg_names(in_avals.len())
            .map_err(JaxprError::Source)?;
    }
    let keep_mask = match keep_inputs {
        Some(mask) => {
            if mask.len() != in_avals.len() {
                return Err(JaxprError::Assertion {
                    message: format!(
                        "trace_to_jaxpr_dynamic keep_inputs length {} does not match in_avals {}",
                        mask.len(),
                        in_avals.len()
                    ),
                });
            }
            mask.to_vec()
        }
        None => vec![true; in_avals.len()],
    };

    let trace = DynamicJaxprTrace::new(Some(dbg.clone()), None, lower, auto_dce);
    let source_info = runtime.current_source_info();
    let in_args: Vec<CoreIrValue> = in_avals
        .iter()
        .map(|aval| dynamic_new_arg(&trace, aval.clone(), source_info.clone()))
        .zip(keep_mask)
        .filter_map(|(tracer, keep)| keep.then(|| Arc::new(tracer) as CoreIrValue))
        .collect();

    let raw_ans = fun
        .call_wrapped(&in_args, &IndexMap::new())
        .map_err(JaxprError::Source)?;
    let outs = unpack_dynamic_outputs(raw_ans);
    let known_provider = KnownTracerValueProvider(provider);
    check_returned_jaxtypes(&dbg, &outs, &known_provider)?;

    let mut out_tracers = Vec::with_capacity(outs.len());
    for val in outs {
        let dyn_val = match val.downcast_ref::<DynamicJaxprTracer>() {
            Some(tracer) => DynamicJaxprValue::Tracer(tracer.clone()),
            None => DynamicJaxprValue::Known(val),
        };
        out_tracers.push(
            dynamic_to_jaxpr_tracer(&trace, dyn_val, source_info.clone(), &known_provider)
                .map_err(JaxprError::Core)?,
        );
    }

    let (jaxpr, consts) = trace.owner().to_jaxpr(&out_tracers, dbg, runtime)?;
    if runtime.enable_checks() {
        runtime.check_jaxpr(&jaxpr).map_err(JaxprError::Source)?;
    }
    let out_avals = jaxpr.out_avals();
    Ok((jaxpr, out_avals, consts))
}
