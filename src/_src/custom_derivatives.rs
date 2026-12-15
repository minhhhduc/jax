//! Custom differentiation rules (`CustomJvp`, `CustomVjp`, `custom_gradient`,
//! and `closure_convert`) from `jax._src.custom_derivatives`.

use std::sync::{Arc, LazyLock, RwLock};

use super::core::{
    AbstractValueRef, CoreIrValue, Jaxpr, JaxprError, Primitive, PrimitiveRef, SourceError,
    SourceErrorClass, primitive_ref,
};
use super::interpreters::partial_eval::{
    PartialEvalRuntime, PartialEvalValueProvider, trace_to_jaxpr_dynamic,
};
use super::linear_util::WrappedFun;

/// Callable signature for a function wrapped by [`CustomJvp`] or [`CustomVjp`].
pub type CustomPrimalFn =
    Arc<dyn Fn(&[CoreIrValue]) -> Result<CoreIrValue, SourceError> + Send + Sync>;

/// Rule signature for [`CustomJvp::defjvp`]: `(nondiff_args, primals, tangents) -> (primal_out, tangent_out)`.
pub type CustomJvpRule = Arc<
    dyn Fn(
            &[CoreIrValue],
            &[CoreIrValue],
            &[CoreIrValue],
        ) -> Result<(CoreIrValue, CoreIrValue), SourceError>
        + Send
        + Sync,
>;

/// Per-argument rule for [`CustomJvp::defjvps`]: `(arg_tangent, primals, nondiff_args) -> tangent_out`.
pub type CustomSingleJvpRule = Arc<
    dyn Fn(CoreIrValue, &[CoreIrValue], &[CoreIrValue]) -> Result<CoreIrValue, SourceError>
        + Send
        + Sync,
>;

/// Binary tangent combination callback for [`CustomJvp::defjvps`].
pub type TangentAdder =
    Arc<dyn Fn(CoreIrValue, CoreIrValue) -> Result<CoreIrValue, SourceError> + Send + Sync>;

/// Zero-tangent constructor for [`CustomJvp::defjvps`].
pub type ZeroTangentFn =
    Arc<dyn Fn(&CoreIrValue) -> Result<CoreIrValue, SourceError> + Send + Sync>;

/// Forward rule for [`CustomVjp::defvjp`]: `(nondiff_args, diff_args) -> (primal_out, residuals)`.
pub type CustomVjpFwdRule = Arc<
    dyn Fn(&[CoreIrValue], &[CoreIrValue]) -> Result<(CoreIrValue, CoreIrValue), SourceError>
        + Send
        + Sync,
>;

/// Backward pullback rule for [`CustomVjp::defvjp`]: `(nondiff_args, residuals, cotangent_out) -> diff_cotangents`.
pub type CustomVjpBwdRule = Arc<
    dyn Fn(&[CoreIrValue], CoreIrValue, CoreIrValue) -> Result<Vec<CoreIrValue>, SourceError>
        + Send
        + Sync,
>;

/// Pullback closure returned by [`CustomVjp::call_vjp`].
pub type CustomVjpPullback =
    Box<dyn FnOnce(CoreIrValue) -> Result<Vec<CoreIrValue>, SourceError> + Send + Sync>;

/// Combined value+gradient function for [`custom_gradient`].
pub type CustomGradientFn = Arc<
    dyn Fn(&[CoreIrValue]) -> Result<(CoreIrValue, CustomVjpBwdRule), SourceError> + Send + Sync,
>;

static CUSTOM_JVP_CALL_P: LazyLock<PrimitiveRef> =
    LazyLock::new(|| primitive_ref(&Primitive::new("custom_jvp_call")));
static CUSTOM_VJP_CALL_P: LazyLock<PrimitiveRef> =
    LazyLock::new(|| primitive_ref(&Primitive::new("custom_vjp_call")));

/// Shared primitive identity for staged `custom_jvp` calls.
pub fn custom_jvp_call_p() -> PrimitiveRef {
    CUSTOM_JVP_CALL_P.clone()
}

/// Shared primitive identity for staged `custom_vjp` calls.
pub fn custom_vjp_call_p() -> PrimitiveRef {
    CUSTOM_VJP_CALL_P.clone()
}

fn split_nondiff<T: Clone>(
    items: &[T],
    nondiff_argnums: &[usize],
) -> Result<(Vec<T>, Vec<T>), SourceError> {
    for &idx in nondiff_argnums {
        if idx >= items.len() {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "nondiff_argnums index {idx} out of bounds for {} arguments",
                    items.len()
                ),
            ));
        }
    }
    let mut nondiff = Vec::new();
    let mut diff = Vec::new();
    for (i, item) in items.iter().enumerate() {
        if nondiff_argnums.contains(&i) {
            nondiff.push(item.clone());
        } else {
            diff.push(item.clone());
        }
    }
    Ok((nondiff, diff))
}

/// Source `custom_jvp`: binds a primal callable with an optional custom JVP rule.
#[derive(Clone)]
pub struct CustomJvp {
    name: String,
    fun: CustomPrimalFn,
    nondiff_argnums: Vec<usize>,
    symbolic_zeros: bool,
    jvp_rule: Arc<RwLock<Option<CustomJvpRule>>>,
}

impl CustomJvp {
    pub fn new(name: impl Into<String>, fun: CustomPrimalFn, nondiff_argnums: Vec<usize>) -> Self {
        Self {
            name: name.into(),
            fun,
            nondiff_argnums,
            symbolic_zeros: false,
            jvp_rule: Arc::new(RwLock::new(None)),
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn nondiff_argnums(&self) -> &[usize] {
        &self.nondiff_argnums
    }

    pub fn symbolic_zeros(&self) -> bool {
        self.symbolic_zeros
    }

    pub fn with_symbolic_zeros(mut self, symbolic_zeros: bool) -> Self {
        self.symbolic_zeros = symbolic_zeros;
        self
    }

    pub fn defjvp(&self, rule: CustomJvpRule) {
        let previous = {
            let mut guard = self.jvp_rule.write().expect("CustomJvp rule lock poisoned");
            guard.replace(rule)
        };
        drop(previous);
    }

    pub fn defjvps(
        &self,
        per_arg_rules: Vec<Option<CustomSingleJvpRule>>,
        add_tangents: TangentAdder,
        zero_like: ZeroTangentFn,
    ) {
        let primal_fn = Arc::clone(&self.fun);
        let nondiff_argnums = self.nondiff_argnums.clone();
        self.defjvp(Arc::new(move |nondiff_args, primals, tangents| {
            let mut full_args = Vec::with_capacity(nondiff_args.len() + primals.len());
            let mut nd_iter = nondiff_args.iter().cloned();
            let mut diff_iter = primals.iter().cloned();
            let total = nondiff_args.len() + primals.len();
            for i in 0..total {
                if nondiff_argnums.contains(&i) {
                    full_args.push(nd_iter.next().expect("nondiff arg"));
                } else {
                    full_args.push(diff_iter.next().expect("diff primal"));
                }
            }
            let primal_out = primal_fn(&full_args)?;
            let mut acc: Option<CoreIrValue> = None;
            for (rule_opt, tangent) in per_arg_rules.iter().zip(tangents.iter()) {
                let Some(rule) = rule_opt else {
                    continue;
                };
                let term = rule(Arc::clone(tangent), primals, nondiff_args)?;
                acc = Some(match acc {
                    None => term,
                    Some(prev) => add_tangents(prev, term)?,
                });
            }
            let tangent_out = match acc {
                Some(sum) => sum,
                None => zero_like(&primal_out)?,
            };
            Ok((primal_out, tangent_out))
        }));
    }

    pub fn call_primal(&self, args: &[CoreIrValue]) -> Result<CoreIrValue, SourceError> {
        (self.fun)(args)
    }

    pub fn call_jvp(
        &self,
        args: &[CoreIrValue],
        tangents: &[CoreIrValue],
    ) -> Result<(CoreIrValue, CoreIrValue), SourceError> {
        let rule = {
            let guard = self.jvp_rule.read().expect("CustomJvp rule lock poisoned");
            guard.clone()
        };
        let Some(rule) = rule else {
            return Err(SourceError::new(
                SourceErrorClass::AttributeError,
                format!(
                    "can't apply forward-mode autodiff (jvp) to a custom_jvp function {}, unless custom_jvp.defjvp is called",
                    self.name
                ),
            ));
        };
        let (nondiff_args, diff_primals) = split_nondiff(args, &self.nondiff_argnums)?;
        let diff_tangents = if tangents.len() == args.len() {
            split_nondiff(tangents, &self.nondiff_argnums)?.1
        } else if tangents.len() == diff_primals.len() {
            tangents.to_vec()
        } else {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "CustomJvp {} tangent arity {} does not match primals ({}/{})",
                    self.name,
                    tangents.len(),
                    diff_primals.len(),
                    args.len()
                ),
            ));
        };
        rule(&nondiff_args, &diff_primals, &diff_tangents)
    }
}

/// Source `custom_vjp`: binds a primal callable with explicit forward/backward rules.
#[derive(Clone)]
pub struct CustomVjp {
    name: String,
    fun: CustomPrimalFn,
    nondiff_argnums: Vec<usize>,
    rules: Arc<RwLock<Option<(CustomVjpFwdRule, CustomVjpBwdRule, bool)>>>,
}

impl CustomVjp {
    pub fn new(name: impl Into<String>, fun: CustomPrimalFn, nondiff_argnums: Vec<usize>) -> Self {
        Self {
            name: name.into(),
            fun,
            nondiff_argnums,
            rules: Arc::new(RwLock::new(None)),
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn nondiff_argnums(&self) -> &[usize] {
        &self.nondiff_argnums
    }

    pub fn defvjp(&self, fwd: CustomVjpFwdRule, bwd: CustomVjpBwdRule, symbolic_zeros: bool) {
        let previous = {
            let mut guard = self.rules.write().expect("CustomVjp rules lock poisoned");
            guard.replace((fwd, bwd, symbolic_zeros))
        };
        drop(previous);
    }

    pub fn has_symbolic_zeros(&self) -> bool {
        self.rules
            .read()
            .expect("CustomVjp rules lock poisoned")
            .as_ref()
            .is_some_and(|(_, _, sym)| *sym)
    }

    pub fn call_primal(&self, args: &[CoreIrValue]) -> Result<CoreIrValue, SourceError> {
        (self.fun)(args)
    }

    pub fn call_vjp(
        &self,
        args: &[CoreIrValue],
    ) -> Result<(CoreIrValue, CustomVjpPullback), SourceError> {
        let rules = {
            let guard = self.rules.read().expect("CustomVjp rules lock poisoned");
            guard.clone()
        };
        let Some((fwd, bwd, _)) = rules else {
            return Err(SourceError::new(
                SourceErrorClass::AttributeError,
                format!(
                    "can't apply reverse-mode autodiff (vjp) to a custom_vjp function {}, unless custom_vjp.defvjp is called",
                    self.name
                ),
            ));
        };
        let (nondiff_args, diff_args) = split_nondiff(args, &self.nondiff_argnums)?;
        let (primal_out, residuals) = fwd(&nondiff_args, &diff_args)?;
        let pullback: CustomVjpPullback =
            Box::new(move |cotangent_out| bwd(&nondiff_args, residuals, cotangent_out));
        Ok((primal_out, pullback))
    }
}

/// Source `CustomVJPPrimal`: tracks whether an input/primal value was perturbed by tangents.
#[derive(Clone, Debug)]
pub struct CustomVJPPrimal {
    pub value: CoreIrValue,
    pub perturbed: bool,
}

impl CustomVJPPrimal {
    pub fn new(value: CoreIrValue, perturbed: bool) -> Self {
        Self { value, perturbed }
    }
}

/// Source `custom_vjp_primal_tree_values`: extract inner primal values from [`CustomVJPPrimal`] slice.
pub fn custom_vjp_primal_tree_values(items: &[CustomVJPPrimal]) -> Vec<CoreIrValue> {
    items.iter().map(|item| Arc::clone(&item.value)).collect()
}

/// Source `Residuals`: explicit residual carrier for `optimize_remat_of_custom_vjp_fwd`.
#[derive(Clone, Debug)]
pub struct Residuals(pub Vec<CoreIrValue>);

/// Source `custom_gradient`: construct a [`CustomVjp`] from a function returning `(val, vjp_fn)`.
pub fn custom_gradient(name: impl Into<String>, fun: CustomGradientFn) -> CustomVjp {
    let primal_fn_src = Arc::clone(&fun);
    let primal_fn: CustomPrimalFn = Arc::new(move |args| Ok(primal_fn_src(args)?.0));
    let cvjp = CustomVjp::new(name, primal_fn, Vec::new());

    let fwd_src = fun;
    let fwd: CustomVjpFwdRule = Arc::new(move |_nondiff, args| {
        let (val, vjp_cb) = fwd_src(args)?;
        Ok((val, Arc::new(vjp_cb) as CoreIrValue))
    });
    let bwd: CustomVjpBwdRule = Arc::new(|nondiff, residuals, ct_out| {
        let vjp_cb = residuals
            .downcast_ref::<CustomVjpBwdRule>()
            .ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::TypeError,
                    "custom_gradient residuals did not contain pullback rule",
                )
            })?;
        vjp_cb(nondiff, Arc::new(()), ct_out)
    });
    cvjp.defvjp(fwd, bwd, false);
    cvjp
}

/// Source `closure_convert`: trace `fun` into a standalone `(Jaxpr, hoisted_consts)` pair.
pub fn closure_convert(
    fun: &WrappedFun,
    example_avals: &[AbstractValueRef],
    provider: &dyn PartialEvalValueProvider,
    runtime: &dyn PartialEvalRuntime,
) -> Result<(Jaxpr, Vec<CoreIrValue>), JaxprError> {
    let (jaxpr, _out_avals, consts) =
        trace_to_jaxpr_dynamic(fun, example_avals, None, false, false, provider, runtime)?;
    Ok((jaxpr, consts))
}

/// Source `unreachable`: construct an unreachable-rule error with the requested error class.
pub fn unreachable_error(exc_class: SourceErrorClass, message: impl Into<String>) -> SourceError {
    SourceError::new(exc_class, message)
}
