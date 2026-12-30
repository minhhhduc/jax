//! Forward- and reverse-mode automatic differentiation from `jax._src.interpreters.ad`.

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt;
use std::sync::{Arc, LazyLock, Mutex, Once, RwLock};

use indexmap::IndexMap;

use crate::_src::ad_util::{self, AdUtilProvider, SymbolicZero, Zero};
use crate::_src::core::{
    self, AbstractValueRef, Atom, CoreIrError, CoreIrValue, EvalOutput, Jaxpr, JaxprEqn,
    JaxprError, JaxprEvalProvider, JaxprParams, JaxprReplacement, JaxprTuple, Primitive,
    PrimitiveCallback, PrimitiveRef, SourceError, SourceErrorClass, TraceBase, TraceOwner,
    TraceRef, TraceTag,
};
use crate::_src::linear_util::{DebugInfo, DebugInfoReplacement, ResultPaths};
use crate::_src::source_info_util::{NameStack, SourceInfo};
use crate::_src::tree_util::{self, RustTreeAuxValue};
use crate::_src::util;
use crate::_src::interpreters::partial_eval::{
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


mod backward;
mod traces;

use self::backward::{custom_lin_transpose_fancy, ParentDispatchEvalProvider};
use self::traces::merge_rule_logs;
pub use self::backward::*;
pub use self::traces::*;
