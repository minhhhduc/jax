//! Forward- and reverse-mode automatic differentiation from `jax._src.interpreters.ad`.

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt;
use std::sync::{Arc, LazyLock, Mutex, Once, RwLock};

use indexmap::IndexMap;

use super::super::ad_util::{self, AdUtilProvider, SymbolicZero, Zero};
use super::super::core::{
    self, AbstractValueRef, Atom, CoreIrError, CoreIrValue, EvalOutput, Jaxpr, JaxprEqn,
    JaxprError, JaxprEvalProvider, JaxprParams, JaxprReplacement, JaxprTuple, Primitive,
    PrimitiveCallback, PrimitiveRef, SourceError, SourceErrorClass, TraceBase, TraceOwner,
    TraceRef, TraceTag,
};
use super::super::linear_util::{DebugInfo, DebugInfoReplacement, ResultPaths};
use super::super::source_info_util::{NameStack, SourceInfo};
use super::super::tree_util::{self, RustTreeAuxValue};
use super::super::util;
use super::partial_eval::{
    self, BoolOrMask, DceProvider, DynamicJaxprTrace, DynamicJaxprValue,
    DynamicPrimitiveEvalOutput, JaxprTrace, JaxprValue, PartialEvalRuntime,
    PartialEvalValueProvider, PartialVal, PrimitiveEvalOutput,
};

static REGISTER_BUILTINS_ONCE: Once = Once::new();
static REGISTER_UNDEFINED_PRIMAL_ONCE: Once = Once::new();

/// Ensure AD built-in primitive rules (`add_jaxvals_p`, `custom_lin_p`) are registered.
pub fn ensure_ad_builtin_rules() {
    REGISTER_BUILTINS_ONCE.call_once(|| {
        deflinear2(
            ad_util::add_jaxvals_p(),
            Arc::new(|t, _primals, _params, _provider| Ok(vec![Some(Arc::clone(&t)), Some(t)])),
        );
        register_fancy_transpose(custom_lin_p(), Arc::new(custom_lin_transpose_fancy));
    });
}

fn core_err_to_source(e: CoreIrError) -> SourceError {
    let class = e.source_class().unwrap_or(SourceErrorClass::RuntimeError);
    SourceError::new(class, e.to_string())
}

fn source_err_to_jaxpr(e: SourceError) -> JaxprError {
    JaxprError::Source(e)
}

pub fn is_zero(val: &CoreIrValue) -> bool {
    (&**val as &dyn Any).downcast_ref::<Zero>().is_some()
}

pub fn is_symbolic_zero(val: &CoreIrValue) -> bool {
    (&**val as &dyn Any)
        .downcast_ref::<SymbolicZero>()
        .is_some()
}

pub fn unpack_multi_values(val: &CoreIrValue) -> Result<Vec<CoreIrValue>, CoreIrError> {
    if let Some(tuple) = (&**val as &dyn Any).downcast_ref::<JaxprTuple>() {
        return Ok(tuple.items().to_vec());
    }
    Err(CoreIrError::Source(SourceError::new(
        SourceErrorClass::TypeError,
        "expected JaxprTuple for multiple_results primitive output",
    )))
}

fn pack_multi_values(multiple_results: bool, mut vals: Vec<CoreIrValue>) -> CoreIrValue {
    if multiple_results {
        Arc::new(JaxprTuple::new(vals))
    } else {
        vals.pop()
            .expect("single-result primitive must return 1 value")
    }
}

/// Placeholder representing a primal input whose value is not needed during a
/// linear transpose pass.
#[derive(Clone, Debug)]
pub struct UndefinedPrimal {
    pub aval: AbstractValueRef,
}

impl UndefinedPrimal {
    pub fn new(aval: AbstractValueRef) -> Self {
        register_undefined_primal_rusttree();
        Self { aval }
    }

    pub fn try_repr(&self) -> Result<String, SourceError> {
        Ok(format!(
            "UndefinedPrimal({})",
            self.aval.str_short(false, false)?
        ))
    }
}

pub fn is_undefined_primal(x: &CoreIrValue) -> bool {
    (&**x as &dyn Any)
        .downcast_ref::<UndefinedPrimal>()
        .is_some()
}

#[derive(Clone)]
struct UndefinedPrimalAuxKey(AbstractValueRef);

impl PartialEq for UndefinedPrimalAuxKey {
    fn eq(&self, other: &Self) -> bool {
        self.0.ptr_eq(&other.0)
    }
}

impl Eq for UndefinedPrimalAuxKey {}

impl std::hash::Hash for UndefinedPrimalAuxKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.allocation_id().hash(state);
    }
}

impl fmt::Debug for UndefinedPrimalAuxKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("UndefinedPrimal")
    }
}

fn register_undefined_primal_rusttree() {
    REGISTER_UNDEFINED_PRIMAL_ONCE.call_once(|| {
        tree_util::register_rusttree_node(
            std::any::TypeId::of::<UndefinedPrimal>(),
            "UndefinedPrimal",
            Arc::new(|val| {
                let up = (&**val as &dyn Any)
                    .downcast_ref::<UndefinedPrimal>()
                    .ok_or_else(|| {
                        SourceError::new(SourceErrorClass::TypeError, "expected UndefinedPrimal")
                    })?;
                Ok((
                    Vec::new(),
                    RustTreeAuxValue::new(UndefinedPrimalAuxKey(up.aval.clone())),
                ))
            }),
            Arc::new(|aux, children| {
                if !children.is_empty() {
                    return Err(SourceError::new(
                        SourceErrorClass::ValueError,
                        "UndefinedPrimal RustTree node expects zero children",
                    ));
                }
                let key = aux.downcast_ref::<UndefinedPrimalAuxKey>().ok_or_else(|| {
                    SourceError::new(SourceErrorClass::TypeError, "missing UndefinedPrimalAuxKey")
                })?;
                Ok(Arc::new(UndefinedPrimal {
                    aval: key.0.clone(),
                }))
            }),
            None,
        )
        .expect("rusttree registration must be unique");
    });
}

/// Error raised when `custom_vjp` closes over a tracer being differentiated.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CustomVJPException;

impl CustomVJPException {
    pub fn new() -> Self {
        Self
    }
}

impl fmt::Display for CustomVJPException {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(
            "Detected differentiation of a custom_vjp function with respect to \
             a closed-over value. That isn't supported because the custom VJP \
             rule only specifies how to differentiate the custom_vjp function \
             with respect to explicit input parameters. Try passing the \
             closed-over value into the custom_vjp function as an argument, and \
             adapting the custom_vjp fwd and bwd rules.",
        )
    }
}

impl Error for CustomVJPException {}

/// Host provider seam required by forward/reverse autodiff traces and passes.
///
/// Convention for `multiple_results` primitives:
/// - Single-result primitives accept/return a single `CoreIrValue`.
/// - Multiple-result primitives return an `Arc<JaxprTuple>` of outputs.
pub trait AdProvider: AdUtilProvider + PartialEvalValueProvider + PartialEvalRuntime {
    fn eval_primitive(
        &self,
        primitive: &PrimitiveRef,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, CoreIrError>;

    fn custom_bind_with_parent(
        &self,
        _parent_trace: &CoreIrValue,
        _primitive: &PrimitiveRef,
        _args: &[CoreIrValue],
        _params: &JaxprParams,
    ) -> Option<Result<CoreIrValue, CoreIrError>> {
        None
    }

    fn is_float0(&self, _aval: &AbstractValueRef) -> bool {
        false
    }

    fn is_abstract_ref(&self, _aval: &AbstractValueRef) -> bool {
        false
    }

    fn disable_bwd_checks(&self) -> bool {
        false
    }

    fn typematch_no_dtype_check(&self, a: &AbstractValueRef, b: &AbstractValueRef) -> bool {
        a.ptr_eq(b) || a.str_short(false, false).ok() == b.str_short(false, false).ok()
    }

    fn new_ref(&self, _val: CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        Err(CoreIrError::NotImplemented { method: "new_ref" })
    }

    fn ref_addupdate(
        &self,
        _ref_val: &CoreIrValue,
        _delta: CoreIrValue,
    ) -> Result<(), CoreIrError> {
        Err(CoreIrError::NotImplemented {
            method: "ref_addupdate",
        })
    }

    fn freeze_ref(&self, _ref_val: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        Err(CoreIrError::NotImplemented {
            method: "freeze_ref",
        })
    }
}

fn jaxpr_value_to_core(v: JaxprValue) -> CoreIrValue {
    match v {
        JaxprValue::Tracer(t) => Arc::new(t),
        JaxprValue::Known(k) => k,
    }
}

/// Parent-trace dispatcher routing primitive binding across `JVPTrace`,
/// `LinearizeTrace`, `DynamicJaxprTrace`, `JaxprTrace`, custom traces, or eager `eval_primitive`.
pub fn bind_primitive_with_parent(
    parent_trace: Option<&CoreIrValue>,
    primitive: &PrimitiveRef,
    args: &[CoreIrValue],
    params: &JaxprParams,
    provider: &dyn AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let Some(parent) = parent_trace else {
        return provider.eval_primitive(primitive, args, params);
    };
    if let Some(jvp_trace) = (&**parent as &dyn Any).downcast_ref::<TraceRef<JVPTrace>>() {
        let outs = jvp_process_primitive(jvp_trace, primitive, args, params, provider)?;
        return Ok(pack_multi_values(primitive.multiple_results(), outs));
    }
    if let Some(lin_trace) = (&**parent as &dyn Any).downcast_ref::<TraceRef<LinearizeTrace>>() {
        let outs = linearize_process_primitive(lin_trace, primitive, args, params, provider)?;
        return Ok(pack_multi_values(primitive.multiple_results(), outs));
    }
    if let Some(dyn_trace) = (&**parent as &dyn Any).downcast_ref::<TraceRef<DynamicJaxprTrace>>() {
        let prim = primitive.as_primitive().ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "DynamicJaxprTrace requires concrete Primitive",
            ))
        })?;
        let inputs: Vec<DynamicJaxprValue> = args
            .iter()
            .cloned()
            .map(|x| {
                if let Some(t) =
                    (&*x as &dyn Any).downcast_ref::<partial_eval::DynamicJaxprTracer>()
                {
                    DynamicJaxprValue::Tracer(t.clone())
                } else {
                    DynamicJaxprValue::Known(x)
                }
            })
            .collect();
        let out = partial_eval::dynamic_default_process_primitive(
            dyn_trace,
            &prim,
            inputs,
            Arc::clone(params),
            None,
            provider,
            provider,
        )?;
        return match out {
            DynamicPrimitiveEvalOutput::Single(t) => Ok(Arc::new(t)),
            DynamicPrimitiveEvalOutput::Multiple(ts) => Ok(Arc::new(JaxprTuple::new(
                ts.into_iter().map(|t| Arc::new(t) as CoreIrValue).collect(),
            ))),
        };
    }
    if let Some(jaxpr_trace) = (&**parent as &dyn Any).downcast_ref::<TraceRef<JaxprTrace>>() {
        let prim = primitive.as_primitive().ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "JaxprTrace requires concrete Primitive",
            ))
        })?;
        let inputs: Vec<JaxprValue> = args
            .iter()
            .cloned()
            .map(|x| {
                if let Some(t) = (&*x as &dyn Any).downcast_ref::<partial_eval::JaxprTracer>() {
                    JaxprValue::Tracer(t.clone())
                } else {
                    JaxprValue::Known(x)
                }
            })
            .collect();
        let outer_parent = jaxpr_trace.owner().parent_trace().cloned();
        let out = partial_eval::default_process_primitive(
            jaxpr_trace,
            &prim,
            inputs,
            Arc::clone(params),
            provider,
            provider,
            |p, known_consts, _avals, known_params| {
                let res = bind_primitive_with_parent(
                    outer_parent.as_ref(),
                    &PrimitiveRef::from(p),
                    &known_consts,
                    &known_params,
                    provider,
                )?;
                if p.multiple_results() {
                    let items = unpack_multi_values(&res)?;
                    Ok(PrimitiveEvalOutput::Multiple(
                        items.into_iter().map(JaxprValue::Known).collect(),
                    ))
                } else {
                    Ok(PrimitiveEvalOutput::Single(JaxprValue::Known(res)))
                }
            },
        )?;
        return match out {
            PrimitiveEvalOutput::Single(v) => Ok(jaxpr_value_to_core(v)),
            PrimitiveEvalOutput::Multiple(vs) => Ok(Arc::new(JaxprTuple::new(
                vs.into_iter().map(jaxpr_value_to_core).collect(),
            ))),
        };
    }
    if let Some(custom_res) = provider.custom_bind_with_parent(parent, primitive, args, params) {
        return custom_res;
    }
    provider.eval_primitive(primitive, args, params)
}

pub fn typeof_core(
    provider: &dyn AdProvider,
    val: &CoreIrValue,
) -> Result<AbstractValueRef, CoreIrError> {
    let any_ref: &dyn Any = &**val;
    if let Some(t) = any_ref.downcast_ref::<JVPTracer>() {
        return Ok(t.aval.clone());
    }
    if let Some(t) = any_ref.downcast_ref::<LinearizeTracer>() {
        return Ok(t.aval.clone());
    }
    if let Some(t) = any_ref.downcast_ref::<partial_eval::JaxprTracer>() {
        return Ok(t.aval());
    }
    if let Some(t) = any_ref.downcast_ref::<partial_eval::DynamicJaxprTracer>() {
        return Ok(t.aval());
    }
    if let Some(z) = any_ref.downcast_ref::<Zero>() {
        return Ok(z.aval.clone());
    }
    if let Some(sz) = any_ref.downcast_ref::<SymbolicZero>() {
        return Ok(sz.aval.clone());
    }
    PartialEvalValueProvider::typeof_val(provider, val)
}

pub fn bind_add_jaxvals(
    parent_trace: Option<&CoreIrValue>,
    x: CoreIrValue,
    y: CoreIrValue,
    provider: &dyn AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    ensure_ad_builtin_rules();
    let ty = typeof_core(provider, &x)?;
    if ty.is_high() {
        return ty.vspace_add(x, y);
    }
    let prim_ref = PrimitiveRef::from(ad_util::add_jaxvals_p());
    bind_primitive_with_parent(
        parent_trace,
        &prim_ref,
        &[x, y],
        &JaxprParams::default(),
        provider,
    )
}

pub fn add_tangents(
    parent_trace: Option<&CoreIrValue>,
    x: CoreIrValue,
    y: CoreIrValue,
    provider: &dyn AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    if is_zero(&x) {
        return Ok(y);
    }
    if is_zero(&y) {
        return Ok(x);
    }
    bind_add_jaxvals(parent_trace, x, y, provider)
}

pub fn instantiate_zeros(
    tangent: CoreIrValue,
    provider: &dyn AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    if let Some(zero) = (&*tangent as &dyn Any).downcast_ref::<Zero>() {
        ad_util::zeros_like_aval(&zero.aval, provider)
    } else {
        Ok(tangent)
    }
}

pub fn p2tz_core(
    primal: &CoreIrValue,
    provider: &dyn AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let aval = typeof_core(provider, primal)?.to_tangent_aval()?;
    Ok(Arc::new(Zero::new(aval)))
}

pub fn p2cz_core(
    primal: &CoreIrValue,
    provider: &dyn AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let aval = typeof_core(provider, primal)?.to_ct_aval()?;
    Ok(Arc::new(Zero::new(aval)))
}

// ---------------------------------------------------------------------------
// Primitive AD Rule Registries (keyed by primitive allocation_id)
// ---------------------------------------------------------------------------

pub type JvpRule = Arc<
    dyn Fn(
            Option<&CoreIrValue>,
            &[CoreIrValue],
            &[CoreIrValue],
            &JaxprParams,
            &dyn AdProvider,
        ) -> Result<(CoreIrValue, CoreIrValue), CoreIrError>
        + Send
        + Sync,
>;

pub type TransposeRule = Arc<
    dyn Fn(
            CoreIrValue,
            &[CoreIrValue],
            &JaxprParams,
            &dyn AdProvider,
        ) -> Result<Vec<Option<CoreIrValue>>, CoreIrError>
        + Send
        + Sync,
>;

pub type FancyTransposeRule = Arc<
    dyn Fn(
            CoreIrValue,
            &[CoreIrValue],
            &JaxprParams,
            &dyn AdProvider,
        ) -> Result<Option<IndexMap<String, CoreIrValue>>, CoreIrError>
        + Send
        + Sync,
>;

pub type LinearizedFn = Box<
    dyn FnMut(
        Option<&CoreIrValue>,
        &[CoreIrValue],
        Option<CoreIrValue>,
        &[CoreIrValue],
        &dyn AdProvider,
    ) -> Result<CoreIrValue, CoreIrError>,
>;

pub struct LinearizeRuleOutput {
    pub primal_out: CoreIrValue,
    pub tangent_nzs_out: Vec<bool>,
    pub residuals: Vec<CoreIrValue>,
    pub structured_res: Option<CoreIrValue>,
    pub linearized: LinearizedFn,
}

pub type LinearizeRule = Arc<
    dyn Fn(
            Option<&CoreIrValue>,
            bool,
            &[bool],
            &[CoreIrValue],
            &JaxprParams,
            &dyn AdProvider,
        ) -> Result<LinearizeRuleOutput, CoreIrError>
        + Send
        + Sync,
>;

pub type SingleArgJvpRule = Arc<
    dyn Fn(
            Option<&CoreIrValue>,
            CoreIrValue,
            &[CoreIrValue],
            &JaxprParams,
            &dyn AdProvider,
        ) -> Result<CoreIrValue, CoreIrError>
        + Send
        + Sync,
>;

pub type SingleArgJvp2Rule = Arc<
    dyn Fn(
            Option<&CoreIrValue>,
            CoreIrValue,
            &CoreIrValue,
            &[CoreIrValue],
            &JaxprParams,
            &dyn AdProvider,
        ) -> Result<CoreIrValue, CoreIrError>
        + Send
        + Sync,
>;

pub type BilinearTransposeSideRule = Arc<
    dyn Fn(
            CoreIrValue,
            &CoreIrValue,
            &CoreIrValue,
            &JaxprParams,
            &dyn AdProvider,
        ) -> Result<CoreIrValue, CoreIrError>
        + Send
        + Sync,
>;

static PRIMITIVE_JVPS: LazyLock<RwLock<HashMap<usize, JvpRule>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static PRIMITIVE_TRANSPOSES: LazyLock<RwLock<HashMap<usize, TransposeRule>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static FANCY_TRANSPOSES: LazyLock<RwLock<HashMap<usize, FancyTransposeRule>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static PRIMITIVE_LINEARIZATIONS: LazyLock<RwLock<HashMap<usize, LinearizeRule>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static LINEARIZE_ON_ZERO_TANGENTS: LazyLock<RwLock<HashSet<usize>>> =
    LazyLock::new(|| RwLock::new(HashSet::new()));

pub fn register_jvp(prim: &Primitive, rule: JvpRule) {
    let old = {
        let mut map = PRIMITIVE_JVPS
            .write()
            .expect("primitive_jvps lock poisoned");
        map.insert(prim.allocation_id(), rule)
    };
    drop(old);
}

pub fn get_jvp(prim: &PrimitiveRef) -> Option<JvpRule> {
    PRIMITIVE_JVPS
        .read()
        .expect("primitive_jvps lock poisoned")
        .get(&prim.allocation_id())
        .cloned()
}

pub fn register_transpose(prim: &Primitive, rule: TransposeRule) {
    let old = {
        let mut map = PRIMITIVE_TRANSPOSES
            .write()
            .expect("primitive_transposes lock poisoned");
        map.insert(prim.allocation_id(), rule)
    };
    drop(old);
}

pub fn get_primitive_transpose(prim: &PrimitiveRef) -> Result<TransposeRule, CoreIrError> {
    if let Some(rule) = PRIMITIVE_TRANSPOSES
        .read()
        .expect("primitive_transposes lock poisoned")
        .get(&prim.allocation_id())
        .cloned()
    {
        return Ok(rule);
    }
    let name = prim.name().unwrap_or_else(|_| "<primitive>".to_owned());
    Err(CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        format!("Transpose rule (for reverse-mode differentiation) for '{name}' not implemented"),
    )))
}

pub fn register_fancy_transpose(prim: &Primitive, rule: FancyTransposeRule) {
    let old = {
        let mut map = FANCY_TRANSPOSES
            .write()
            .expect("fancy_transposes lock poisoned");
        map.insert(prim.allocation_id(), rule)
    };
    drop(old);
}

pub fn get_fancy_transpose(prim: &PrimitiveRef) -> Option<FancyTransposeRule> {
    FANCY_TRANSPOSES
        .read()
        .expect("fancy_transposes lock poisoned")
        .get(&prim.allocation_id())
        .cloned()
}

pub fn register_linearize(prim: &Primitive, rule: LinearizeRule) {
    let old = {
        let mut map = PRIMITIVE_LINEARIZATIONS
            .write()
            .expect("primitive_linearizations lock poisoned");
        map.insert(prim.allocation_id(), rule)
    };
    drop(old);
}

pub fn get_linearize(prim: &PrimitiveRef) -> Option<LinearizeRule> {
    PRIMITIVE_LINEARIZATIONS
        .read()
        .expect("primitive_linearizations lock poisoned")
        .get(&prim.allocation_id())
        .cloned()
}

pub fn mark_linearize_on_zero_tangents(prim: &Primitive) {
    let mut set = LINEARIZE_ON_ZERO_TANGENTS
        .write()
        .expect("linearize_on_zero_tangents lock poisoned");
    set.insert(prim.allocation_id());
}

pub fn is_linearize_on_zero_tangents(prim: &PrimitiveRef) -> bool {
    LINEARIZE_ON_ZERO_TANGENTS
        .read()
        .expect("linearize_on_zero_tangents lock poisoned")
        .contains(&prim.allocation_id())
}

/// Register linear JVP rule and `linear_transpose` (zero cotangent maps to
/// `Zero(x.aval.to_tangent_aval())` for undefined primals).
pub fn deflinear(primitive: &Primitive, transpose_rule: TransposeRule) {
    let prim_clone = primitive.clone();
    register_jvp(
        primitive,
        Arc::new(move |parent, primals, tangents, params, provider| {
            linear_jvp(&prim_clone, parent, primals, tangents, params, provider)
        }),
    );
    register_transpose(
        primitive,
        Arc::new(move |cotangent, args, params, provider| {
            linear_transpose(&transpose_rule, cotangent, args, params, provider)
        }),
    );
}

/// Register linear JVP rule and `linear_transpose2` (passes primals + cotangent
/// and uses `x.aval.to_ct_aval()` on zero cotangent).
pub fn deflinear2(primitive: &Primitive, transpose_rule: TransposeRule) {
    let prim_clone = primitive.clone();
    register_jvp(
        primitive,
        Arc::new(move |parent, primals, tangents, params, provider| {
            linear_jvp(&prim_clone, parent, primals, tangents, params, provider)
        }),
    );
    register_transpose(
        primitive,
        Arc::new(move |cotangent, args, params, provider| {
            linear_transpose2(&transpose_rule, cotangent, args, params, provider)
        }),
    );
}

pub fn linear_jvp(
    primitive: &Primitive,
    parent: Option<&CoreIrValue>,
    primals: &[CoreIrValue],
    tangents: &[CoreIrValue],
    params: &JaxprParams,
    provider: &dyn AdProvider,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let prim_ref = PrimitiveRef::from(primitive);
    let val_out = bind_primitive_with_parent(parent, &prim_ref, primals, params, provider)?;
    if tangents.iter().all(is_zero) {
        if primitive.multiple_results() {
            let items = unpack_multi_values(&val_out)?;
            let mut zeros = Vec::with_capacity(items.len());
            for item in &items {
                zeros.push(p2tz_core(item, provider)?);
            }
            return Ok((val_out, Arc::new(JaxprTuple::new(zeros))));
        }
        let z = p2tz_core(&val_out, provider)?;
        return Ok((val_out, z));
    }
    let inst_tangents: Vec<CoreIrValue> = tangents
        .iter()
        .cloned()
        .map(|t| instantiate_zeros(t, provider))
        .collect::<Result<_, _>>()?;
    let t_out = bind_primitive_with_parent(parent, &prim_ref, &inst_tangents, params, provider)?;
    Ok((val_out, t_out))
}

pub fn linear_transpose(
    transpose_rule: &TransposeRule,
    cotangent: CoreIrValue,
    args: &[CoreIrValue],
    params: &JaxprParams,
    provider: &dyn AdProvider,
) -> Result<Vec<Option<CoreIrValue>>, CoreIrError> {
    if is_zero(&cotangent) {
        args.iter()
            .map(|x| {
                if let Some(up) = (&**x as &dyn Any).downcast_ref::<UndefinedPrimal>() {
                    Ok(Some(
                        Arc::new(Zero::new(up.aval.to_tangent_aval()?)) as CoreIrValue
                    ))
                } else {
                    Ok(None)
                }
            })
            .collect()
    } else {
        transpose_rule(cotangent, args, params, provider)
    }
}

pub fn linear_transpose2(
    transpose_rule: &TransposeRule,
    cotangent: CoreIrValue,
    args: &[CoreIrValue],
    params: &JaxprParams,
    provider: &dyn AdProvider,
) -> Result<Vec<Option<CoreIrValue>>, CoreIrError> {
    if is_zero(&cotangent) {
        args.iter()
            .map(|x| {
                if let Some(up) = (&**x as &dyn Any).downcast_ref::<UndefinedPrimal>() {
                    Ok(Some(
                        Arc::new(Zero::new(up.aval.to_ct_aval()?)) as CoreIrValue
                    ))
                } else {
                    Ok(None)
                }
            })
            .collect()
    } else {
        transpose_rule(cotangent, args, params, provider)
    }
}

/// Register per-argument JVP rules for a single-result primitive.
pub fn defjvp(primitive: &Primitive, jvprules: Vec<Option<SingleArgJvpRule>>) {
    assert!(!primitive.multiple_results());
    let prim_clone = primitive.clone();
    register_jvp(
        primitive,
        Arc::new(move |parent, primals, tangents, params, provider| {
            standard_jvp(
                &jvprules,
                &prim_clone,
                parent,
                primals,
                tangents,
                params,
                provider,
            )
        }),
    );
}

pub fn standard_jvp(
    jvprules: &[Option<SingleArgJvpRule>],
    primitive: &Primitive,
    parent: Option<&CoreIrValue>,
    primals: &[CoreIrValue],
    tangents: &[CoreIrValue],
    params: &JaxprParams,
    provider: &dyn AdProvider,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let prim_ref = PrimitiveRef::from(primitive);
    let val_out = bind_primitive_with_parent(parent, &prim_ref, primals, params, provider)?;
    let mut acc = p2tz_core(&val_out, provider)?;
    for (rule_opt, t) in jvprules.iter().zip(tangents.iter()) {
        if let Some(rule) = rule_opt
            && !is_zero(t)
        {
            let term = rule(parent, Arc::clone(t), primals, params, provider)?;
            acc = add_tangents(parent, acc, term, provider)?;
        }
    }
    Ok((val_out, acc))
}

/// Register per-argument JVP2 rules (receiving `val_out`) for a single-result primitive.
pub fn defjvp2(primitive: &Primitive, jvprules: Vec<Option<SingleArgJvp2Rule>>) {
    assert!(!primitive.multiple_results());
    let prim_clone = primitive.clone();
    register_jvp(
        primitive,
        Arc::new(move |parent, primals, tangents, params, provider| {
            standard_jvp2(
                &jvprules,
                &prim_clone,
                parent,
                primals,
                tangents,
                params,
                provider,
            )
        }),
    );
}

pub fn standard_jvp2(
    jvprules: &[Option<SingleArgJvp2Rule>],
    primitive: &Primitive,
    parent: Option<&CoreIrValue>,
    primals: &[CoreIrValue],
    tangents: &[CoreIrValue],
    params: &JaxprParams,
    provider: &dyn AdProvider,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let prim_ref = PrimitiveRef::from(primitive);
    let val_out = bind_primitive_with_parent(parent, &prim_ref, primals, params, provider)?;
    let mut acc = p2tz_core(&val_out, provider)?;
    for (rule_opt, t) in jvprules.iter().zip(tangents.iter()) {
        if let Some(rule) = rule_opt
            && !is_zero(t)
        {
            let term = rule(parent, Arc::clone(t), &val_out, primals, params, provider)?;
            acc = add_tangents(parent, acc, term, provider)?;
        }
    }
    Ok((val_out, acc))
}

/// Register bilinear JVP + fancy transpose + legacy transpose rules.
pub fn defbilinear(
    prim: &Primitive,
    lhs_rule: BilinearTransposeSideRule,
    rhs_rule: BilinearTransposeSideRule,
) {
    let prim_l = prim.clone();
    let lhs_jvp: SingleArgJvpRule = Arc::new(move |parent, g, primals, params, provider| {
        bind_primitive_with_parent(
            parent,
            &PrimitiveRef::from(&prim_l),
            &[g, Arc::clone(&primals[1])],
            params,
            provider,
        )
    });
    let prim_r = prim.clone();
    let rhs_jvp: SingleArgJvpRule = Arc::new(move |parent, g, primals, params, provider| {
        bind_primitive_with_parent(
            parent,
            &PrimitiveRef::from(&prim_r),
            &[Arc::clone(&primals[0]), g],
            params,
            provider,
        )
    });
    defjvp(prim, vec![Some(lhs_jvp), Some(rhs_jvp)]);

    let l_fancy = Arc::clone(&lhs_rule);
    let r_fancy = Arc::clone(&rhs_rule);
    register_fancy_transpose(
        prim,
        Arc::new(move |cotangent, args, params, provider| {
            if args.len() != 2 {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::TypeError,
                    "bilinear transpose expects 2 inputs",
                )));
            }
            fancy_bilinear_transpose(
                &l_fancy, &r_fancy, cotangent, &args[0], &args[1], params, provider,
            )?;
            Ok(None)
        }),
    );

    register_transpose(
        prim,
        Arc::new(move |cotangent, args, params, provider| {
            if args.len() != 2 {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::TypeError,
                    "bilinear transpose expects 2 inputs",
                )));
            }
            bilinear_transpose(
                &lhs_rule, &rhs_rule, cotangent, &args[0], &args[1], params, provider,
            )
        }),
    );
}

/// Standard fancy bilinear transpose (`ad.fancy_bilinear_transpose`): accumulates
/// the picked-side cotangent into the live `GradAccum`.
pub fn fancy_bilinear_transpose(
    lhs_rule: &BilinearTransposeSideRule,
    rhs_rule: &BilinearTransposeSideRule,
    cotangent: CoreIrValue,
    x: &CoreIrValue,
    y: &CoreIrValue,
    params: &JaxprParams,
    provider: &dyn AdProvider,
) -> Result<(), CoreIrError> {
    let x_acc = (&**x as &dyn Any).downcast_ref::<GradAccum>();
    let y_acc = (&**y as &dyn Any).downcast_ref::<GradAccum>();
    if x_acc.is_some() == y_acc.is_some() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "bilinear transpose requires exactly one active GradAccum",
        )));
    }
    if let Some(acc) = x_acc {
        if !is_zero(&cotangent) && !acc.is_null() {
            let ct = lhs_rule(cotangent, x, y, params, provider)?;
            acc.accum(Some(ct), provider)?;
        }
    } else if let Some(acc) = y_acc
        && !is_zero(&cotangent)
        && !acc.is_null()
    {
        let ct = rhs_rule(cotangent, x, y, params, provider)?;
        acc.accum(Some(ct), provider)?;
    }
    Ok(())
}

/// Standard bilinear transpose (`ad.bilinear_transpose`) returning per-argument
/// cotangents with `None` on the defined primal side.
pub fn bilinear_transpose(
    lhs_rule: &BilinearTransposeSideRule,
    rhs_rule: &BilinearTransposeSideRule,
    cotangent: CoreIrValue,
    x: &CoreIrValue,
    y: &CoreIrValue,
    params: &JaxprParams,
    provider: &dyn AdProvider,
) -> Result<Vec<Option<CoreIrValue>>, CoreIrError> {
    let x_up = (&**x as &dyn Any).downcast_ref::<UndefinedPrimal>();
    let y_up = (&**y as &dyn Any).downcast_ref::<UndefinedPrimal>();
    if x_up.is_some() == y_up.is_some() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "bilinear transpose requires exactly one UndefinedPrimal",
        )));
    }
    if let Some(up) = x_up {
        if is_zero(&cotangent) {
            return Ok(vec![Some(Arc::new(Zero::new(up.aval.to_ct_aval()?))), None]);
        }
        let out = lhs_rule(cotangent, x, y, params, provider)?;
        Ok(vec![Some(out), None])
    } else if let Some(up) = y_up {
        if is_zero(&cotangent) {
            return Ok(vec![None, Some(Arc::new(Zero::new(up.aval.to_ct_aval()?)))]);
        }
        let out = rhs_rule(cotangent, x, y, params, provider)?;
        Ok(vec![None, Some(out)])
    } else {
        unreachable!()
    }
}

/// Register a zero-tangent JVP rule (`defjvp_zero`).
pub fn defjvp_zero(primitive: &Primitive) {
    let prim_clone = primitive.clone();
    register_jvp(
        primitive,
        Arc::new(move |parent, primals, _tangents, params, provider| {
            zero_jvp(&prim_clone, parent, primals, params, provider)
        }),
    );
}

pub fn zero_jvp(
    primitive: &Primitive,
    parent: Option<&CoreIrValue>,
    primals: &[CoreIrValue],
    params: &JaxprParams,
    provider: &dyn AdProvider,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let r = bind_primitive_with_parent(
        parent,
        &PrimitiveRef::from(primitive),
        primals,
        params,
        provider,
    )?;
    if primitive.multiple_results() {
        let items = unpack_multi_values(&r)?;
        let mut zeros = Vec::with_capacity(items.len());
        for item in &items {
            zeros.push(p2tz_core(item, provider)?);
        }
        return Ok((r, Arc::new(JaxprTuple::new(zeros))));
    }
    let z = p2tz_core(&r, provider)?;
    Ok((r, z))
}

// ---------------------------------------------------------------------------
// JVPTrace & JVPTracer
// ---------------------------------------------------------------------------

/// Forward-mode AD tracer carrying paired `(primal, tangent)` values.
#[derive(Clone)]
pub struct JVPTracer {
    trace: TraceRef<JVPTrace>,
    primal: CoreIrValue,
    tangent: CoreIrValue,
    aval: AbstractValueRef,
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
    trace: TraceRef<LinearizeTrace>,
    primal: CoreIrValue,
    tangent: CoreIrValue,
    aval: AbstractValueRef,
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

fn merge_rule_logs(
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

struct ParentDispatchEvalProvider<'a> {
    ad_provider: &'a dyn AdProvider,
    parent_trace: Option<&'a CoreIrValue>,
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

fn custom_lin_transpose_fancy(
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
