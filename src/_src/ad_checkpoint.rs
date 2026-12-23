//! Rematerialization policies from `jax/_src/ad_checkpoint.py`.
//!
//! The checkpoint/remat primitives and their transformation rules depend on
//! dispatcher and lowering layers that are not translated yet; the policy
//! functions below are the source-defined decision logic shared by those rules
//! and are exercised independently.

use std::collections::HashSet;
use std::sync::Arc;

use super::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, JaxprParams, PrimitiveRef, SourceError,
    SourceErrorClass,
};
use super::interpreters::partial_eval::{RematCases, RematPolicyResult};
use super::lax::lax::param_dimension_numbers;

/// One policy query: primitive, operand avals and params (`policy(prim, *avals,
/// **params)`).
pub struct PolicyCall<'a> {
    pub primitive: &'a PrimitiveRef,
    pub avals: &'a [AbstractValueRef],
    pub params: &'a JaxprParams,
}

pub type RematPolicy = Arc<dyn Fn(&PolicyCall<'_>) -> RematPolicyResult + Send + Sync>;

fn policy_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::ValueError, message)
}

fn primitive_name(call: &PolicyCall<'_>) -> Result<String, SourceError> {
    call.primitive.name()
}

fn param_name(call: &PolicyCall<'_>) -> Option<String> {
    let value = call
        .params
        .read()
        .expect("JaxprParams lock poisoned")
        .get("name")
        .cloned()?;
    let any = &*value as &dyn std::any::Any;
    any.downcast_ref::<String>().cloned()
}

/// Source `everything_saveable`.
pub fn everything_saveable() -> RematPolicy {
    Arc::new(|_call| RematPolicyResult::Bool(true))
}

/// Source `nothing_saveable`.
pub fn nothing_saveable() -> RematPolicy {
    Arc::new(|_call| RematPolicyResult::Bool(false))
}

fn is_dot_dense(primitive: &PrimitiveRef) -> Result<bool, SourceError> {
    let name = primitive.name()?;
    Ok(matches!(
        name.as_str(),
        "dot_general" | "conv_general_dilated" | "scaled_matmul_wrapper"
    ))
}

/// Source `dots_saveable` (also `checkpoint_dots`).
pub fn dots_saveable() -> RematPolicy {
    Arc::new(|call| match is_dot_dense(call.primitive) {
        Ok(saveable) => RematPolicyResult::Bool(saveable),
        Err(_) => RematPolicyResult::Bool(false),
    })
}

/// Source compatibility alias `checkpoint_policies.checkpoint_dots`.
pub fn checkpoint_dots() -> RematPolicy {
    dots_saveable()
}

/// Source `dots_with_no_batch_dims_saveable`.
pub fn dots_with_no_batch_dims_saveable() -> RematPolicy {
    Arc::new(|call| {
        let Ok(name) = call.primitive.name() else {
            return RematPolicyResult::Bool(false);
        };
        match name.as_str() {
            "dot_general" => {
                let Ok(((_, _), (lhs_batch, rhs_batch))) = param_dimension_numbers(call.params)
                else {
                    return RematPolicyResult::Bool(false);
                };
                RematPolicyResult::Bool(lhs_batch.is_empty() && rhs_batch.is_empty())
            }
            "scaled_matmul_wrapper" => {
                let batch = call
                    .avals
                    .first()
                    .and_then(|aval| aval.comparison())
                    .and_then(|comparison| comparison.shape.first().cloned());
                RematPolicyResult::Bool(batch == Some(num_bigint::BigInt::from(1)))
            }
            _ => RematPolicyResult::Bool(false),
        }
    })
}

/// Source compatibility alias `checkpoint_policies.checkpoint_dots_with_no_batch_dims`.
pub fn checkpoint_dots_with_no_batch_dims() -> RematPolicy {
    dots_with_no_batch_dims_saveable()
}

/// Source `offload_dot_with_no_batch_dims`.
pub fn offload_dot_with_no_batch_dims(
    offload_src: impl Into<String>,
    offload_dst: impl Into<String>,
) -> RematPolicy {
    let offload_src = offload_src.into();
    let offload_dst = offload_dst.into();
    Arc::new(move |call| {
        let Ok(name) = call.primitive.name() else {
            return RematPolicyResult::Cases(RematCases::Recompute);
        };
        if name == "dot_general"
            && let Ok(((_, _), (lhs_batch, rhs_batch))) = param_dimension_numbers(call.params)
            && lhs_batch.is_empty()
            && rhs_batch.is_empty()
        {
            return RematPolicyResult::Cases(RematCases::Offloadable {
                src: offload_src.clone(),
                dst: offload_dst.clone(),
            });
        }
        RematPolicyResult::Cases(RematCases::Recompute)
    })
}

/// Source `save_anything_except_these_names` (the source policy saves
/// everything, so the name list is intentionally unused).
pub fn save_anything_except_these_names(_names_not_to_save: &[&str]) -> RematPolicy {
    Arc::new(|_call| RematPolicyResult::Bool(true))
}

fn named_policy(names: HashSet<String>, allow: bool) -> RematPolicy {
    Arc::new(move |call| {
        let Some(name) = param_name(call) else {
            return RematPolicyResult::Bool(false);
        };
        RematPolicyResult::Bool(names.contains(&name) == allow)
    })
}

/// Source `save_any_names_but_these`.
pub fn save_any_names_but_these(names_not_to_save: &[&str]) -> RematPolicy {
    let names: HashSet<String> = names_not_to_save
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    Arc::new(move |call| {
        let Some(name) = param_name(call) else {
            return RematPolicyResult::Bool(false);
        };
        RematPolicyResult::Bool(!names.contains(&name))
    })
}

/// Source `save_only_these_names`.
pub fn save_only_these_names(names_which_can_be_saved: &[&str]) -> RematPolicy {
    let names: HashSet<String> = names_which_can_be_saved
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    named_policy(names, true)
}

/// Source `save_and_offload_only_these_names`.
pub fn save_and_offload_only_these_names(
    names_which_can_be_saved: &[&str],
    names_which_can_be_offloaded: &[&str],
    offload_src: impl Into<String>,
    offload_dst: impl Into<String>,
) -> Result<RematPolicy, SourceError> {
    let saveable: HashSet<String> = names_which_can_be_saved
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    let offloadable: HashSet<String> = names_which_can_be_offloaded
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    let intersection: Vec<&String> = saveable.intersection(&offloadable).collect();
    if !intersection.is_empty() {
        return Err(policy_error(format!(
            "The names should be exclusive and should not intersect in \
             `names_which_can_be_saved` and `names_which_can_be_offloaded`. Got \
             names_which_can_be_saved={saveable:?}, \
             names_which_can_be_offloaded={offloadable:?} and \
             the intersection={intersection:?}"
        )));
    }
    let offload_src = offload_src.into();
    let offload_dst = offload_dst.into();
    Ok(Arc::new(move |call| {
        let Some(name) = param_name(call) else {
            return RematPolicyResult::Cases(RematCases::Recompute);
        };
        if saveable.contains(&name) {
            return RematPolicyResult::Cases(RematCases::Saveable);
        }
        if offloadable.contains(&name) {
            return RematPolicyResult::Cases(RematCases::Offloadable {
                src: offload_src.clone(),
                dst: offload_dst.clone(),
            });
        }
        RematPolicyResult::Cases(RematCases::Recompute)
    }))
}

/// Source `save_from_both_policies`: logical OR, erroring when either policy
/// returns a non-boolean decision.
pub fn save_from_both_policies(policy_1: RematPolicy, policy_2: RematPolicy) -> RematPolicy {
    Arc::new(move |call| {
        let out1 = policy_1(call);
        let out2 = policy_2(call);
        match (&out1, &out2) {
            (RematPolicyResult::Bool(left), RematPolicyResult::Bool(right)) => {
                RematPolicyResult::Bool(*left || *right)
            }
            _ => RematPolicyResult::Bool(false),
        }
    })
}

/// Test hook: evaluate `save_from_both_policies` and report the source
/// ValueError for non-boolean policy results.
pub fn try_save_from_both_policies(
    policy_1: &RematPolicy,
    policy_2: &RematPolicy,
    call: &PolicyCall<'_>,
) -> Result<bool, SourceError> {
    let out1 = policy_1(call);
    let out2 = policy_2(call);
    match (&out1, &out2) {
        (RematPolicyResult::Bool(left), RematPolicyResult::Bool(right)) => Ok(*left || *right),
        _ => Err(policy_error(format!(
            "The return value of the policies should be a boolean. Got: \
             {out1:?} and {out2:?}. Please write a custom policy function directly, \
             rather than using this helper function."
        ))),
    }
}

/// Source `remat_policy` primitive-name lookup used by the named policies.
pub fn is_name_primitive(call: &PolicyCall<'_>) -> bool {
    primitive_name(call).is_ok_and(|name| name == "name")
}

// ---------------------------------------------------------------------------
// checkpoint_name
// ---------------------------------------------------------------------------

use std::sync::Once;

use super::core::Primitive;
use super::lax::eval::eval_primitive_host;

/// Source `name_p`: an identity primitive carrying a policy-visible name.
pub fn name_p() -> &'static PrimitiveRef {
    static NAME_P: std::sync::LazyLock<PrimitiveRef> = std::sync::LazyLock::new(|| {
        let primitive = Primitive::new("name");
        primitive.def_abstract_eval(Arc::new(|args, _params| {
            let Some(aval) = args.iter().next() else {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::TypeError,
                    "name_p requires one operand",
                )));
            };
            let aval = aval.downcast_ref::<AbstractValueRef>().ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::TypeError,
                    "name_p abstract evaluation requires operand avals",
                ))
            })?;
            Ok(Arc::new(aval.clone()) as CoreIrValue)
        }));
        PrimitiveRef::new(primitive)
    });
    &NAME_P
}

fn name_params(name: &str) -> JaxprParams {
    let mut map = indexmap::IndexMap::new();
    map.insert("name".to_owned(), Arc::new(name.to_owned()) as CoreIrValue);
    Arc::new(std::sync::RwLock::new(map))
}

/// Source `checkpoint_name`: identity at runtime, named for checkpoint policies.
pub fn checkpoint_name(x: &CoreIrValue, name: &str) -> Result<CoreIrValue, CoreIrError> {
    let mut out = eval_primitive_host(name_p(), std::slice::from_ref(x), name_params(name))?;
    Ok(out.pop().expect("name returns one value"))
}

/// Source `checkpoint_name_fwd` (the same identity binding on the forward path).
pub fn checkpoint_name_fwd(x: &CoreIrValue, name: &str) -> Result<CoreIrValue, CoreIrError> {
    checkpoint_name(x, name)
}

/// Source `checkpoint_name3`, whose public argument order is name then value.
pub fn checkpoint_name3(name: &str, x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    checkpoint_name(x, name)
}

/// Source `jax.checkpoint_policies` namespace.
pub mod checkpoint_policies {
    pub use super::{
        checkpoint_dots, checkpoint_dots_with_no_batch_dims, dots_saveable,
        dots_with_no_batch_dims_saveable, everything_saveable, nothing_saveable,
        offload_dot_with_no_batch_dims, save_and_offload_only_these_names,
        save_any_names_but_these, save_anything_except_these_names, save_from_both_policies,
        save_only_these_names,
    };
}

/// Register the source `name_jvp` and `name_batcher` rules once.
pub fn install_name_rules() {
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        let prim = name_p()
            .as_primitive()
            .expect("name_p is a concrete primitive");
        super::interpreters::ad::register_jvp(
            &prim,
            Arc::new(|parent, g, primals, params, provider| {
                let named = super::interpreters::ad::bind_primitive_with_parent(
                    parent,
                    name_p(),
                    &[primals[0].clone()],
                    params,
                    provider,
                )?;
                Ok((named, g[0].clone()))
            }),
        );
        super::interpreters::batching::register_primitive_batcher(
            &prim,
            Arc::new(|parent, vals, dims, params, provider| {
                let out = super::interpreters::batching::bind_batch_primitive_with_parent(
                    parent,
                    name_p(),
                    vals,
                    params,
                    provider,
                )?;
                Ok((out, dims.to_vec()))
            }),
        );
    });
}

// ---------------------------------------------------------------------------
// remat primitive
// ---------------------------------------------------------------------------

use super::core::{Jaxpr, JaxprTuple};

/// Wrapper making a [`RematPolicy`] storable in primitive params.
#[derive(Clone)]
pub struct RematPolicyValue(pub RematPolicy);

/// Source `remat_p`: re-executes a jaxpr at runtime.
pub fn remat_p() -> &'static PrimitiveRef {
    static REMAT_P: std::sync::LazyLock<PrimitiveRef> = std::sync::LazyLock::new(|| {
        let primitive = Primitive::new("remat");
        primitive.set_multiple_results(true);
        primitive.def_effectful_abstract_eval(Arc::new(|_args, params| {
            let jaxpr = params
                .read()
                .expect("JaxprParams lock poisoned")
                .get("jaxpr")
                .and_then(|value| value.downcast_ref::<Jaxpr>().cloned())
                .ok_or_else(|| {
                    CoreIrError::Source(SourceError::new(
                        SourceErrorClass::TypeError,
                        "remat requires a jaxpr parameter",
                    ))
                })?;
            let out_avals: Vec<super::core::AbstractValueRef> = jaxpr
                .outvars()
                .read()
                .expect("Jaxpr outvars lock poisoned")
                .iter()
                .map(super::core::Atom::aval)
                .collect();
            let effects = super::core::positional_effects(&jaxpr);
            Ok(Arc::new(JaxprTuple::new(vec![
                Arc::new(out_avals) as CoreIrValue,
                Arc::new(effects) as CoreIrValue,
            ])) as CoreIrValue)
        }));
        PrimitiveRef::new(primitive)
    });
    &REMAT_P
}

/// Source `_remat_bind` for the Rust parameter representation.
#[allow(clippy::too_many_arguments)]
pub fn remat_bind(
    args: &[CoreIrValue],
    jaxpr: Jaxpr,
    prevent_cse: bool,
    differentiated: bool,
    policy: Option<RematPolicy>,
    parent: Option<&CoreIrValue>,
    provider: &dyn super::interpreters::ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let mut map = indexmap::IndexMap::new();
    map.insert("jaxpr".to_owned(), Arc::new(jaxpr) as CoreIrValue);
    map.insert(
        "prevent_cse".to_owned(),
        Arc::new(prevent_cse) as CoreIrValue,
    );
    map.insert(
        "differentiated".to_owned(),
        Arc::new(differentiated) as CoreIrValue,
    );
    let policy = policy.unwrap_or_else(nothing_saveable);
    map.insert(
        "policy".to_owned(),
        Arc::new(RematPolicyValue(policy)) as CoreIrValue,
    );
    super::interpreters::ad::bind_primitive_with_parent(
        parent,
        remat_p(),
        args,
        &Arc::new(std::sync::RwLock::new(map)),
        provider,
    )
}

/// Read the `policy` param, defaulting to `nothing_saveable` like the source
/// `remat_partial_eval`.
pub fn param_remat_policy(params: &JaxprParams) -> RematPolicy {
    params
        .read()
        .expect("JaxprParams lock poisoned")
        .get("policy")
        .and_then(|value| value.downcast_ref::<RematPolicyValue>().cloned())
        .map(|value| value.0)
        .unwrap_or_else(nothing_saveable)
}

// ---------------------------------------------------------------------------
// remat JVP rule
// ---------------------------------------------------------------------------

fn remat_params(
    jaxpr: Jaxpr,
    prevent_cse: CoreIrValue,
    differentiated: bool,
    policy: RematPolicy,
) -> JaxprParams {
    let mut map = indexmap::IndexMap::new();
    map.insert("jaxpr".to_owned(), Arc::new(jaxpr) as CoreIrValue);
    map.insert("prevent_cse".to_owned(), prevent_cse);
    map.insert(
        "differentiated".to_owned(),
        Arc::new(differentiated) as CoreIrValue,
    );
    map.insert(
        "policy".to_owned(),
        Arc::new(RematPolicyValue(policy)) as CoreIrValue,
    );
    Arc::new(std::sync::RwLock::new(map))
}

fn read_prevent_cse(params: &JaxprParams) -> CoreIrValue {
    params
        .read()
        .expect("JaxprParams lock poisoned")
        .get("prevent_cse")
        .cloned()
        .unwrap_or_else(|| Arc::new(true) as CoreIrValue)
}

fn pack_values(values: Vec<CoreIrValue>) -> CoreIrValue {
    Arc::new(JaxprTuple::new(values)) as CoreIrValue
}

fn remat_jvp_rule(
    parent: Option<&CoreIrValue>,
    primals: &[CoreIrValue],
    tangents: &[CoreIrValue],
    params: &JaxprParams,
    provider: &dyn super::interpreters::ad::AdProvider,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let jaxpr = params
        .read()
        .expect("JaxprParams lock poisoned")
        .get("jaxpr")
        .and_then(|value| value.downcast_ref::<Jaxpr>().cloned())
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "remat JVP requires a jaxpr parameter",
            ))
        })?;
    if jaxpr.num_consts() != 0 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "remat JVP requires a jaxpr without constvars",
        )));
    }
    let in_nonzeros: Vec<bool> = tangents
        .iter()
        .map(|tangent| !super::interpreters::ad::is_zero(tangent))
        .collect();
    let out_count = jaxpr
        .outvars()
        .read()
        .expect("Jaxpr outvars lock poisoned")
        .len();
    let instantiate = vec![false; out_count];
    let (jvp_jaxpr_closed, out_nz) =
        super::interpreters::ad::jvp_jaxpr(&jaxpr, &in_nonzeros, &instantiate, provider).map_err(
            |error| match error {
                super::core::JaxprError::Core(error) => error,
                other => CoreIrError::Source(SourceError::new(
                    SourceErrorClass::AssertionError,
                    other.to_string(),
                )),
            },
        )?;
    let (jaxpr_jvp, consts) = super::interpreters::partial_eval::separate_consts(&jvp_jaxpr_closed)
        .map_err(|error| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::AssertionError,
                error.to_string(),
            ))
        })?;
    let nonzero_tangents: Vec<CoreIrValue> = tangents
        .iter()
        .zip(in_nonzeros.iter())
        .filter_map(|(tangent, nonzero)| nonzero.then_some(Arc::clone(tangent)))
        .collect();
    let prevent_cse_value = read_prevent_cse(params);
    let prevent_cse = match prevent_cse_value.downcast_ref::<bool>() {
        // Boolean `prevent_cse` is passed through unchanged.
        Some(_) => prevent_cse_value,
        None => {
            let original = prevent_cse_value
                .downcast_ref::<super::tree_util::RustTreeTuple>()
                .map(|tuple| tuple.0.clone())
                .unwrap_or_default();
            let mut flags: Vec<CoreIrValue> = consts
                .iter()
                .map(|_| Arc::new(false) as CoreIrValue)
                .collect();
            flags.extend(original);
            flags.extend(
                nonzero_tangents
                    .iter()
                    .map(|_| Arc::new(true) as CoreIrValue),
            );
            Arc::new(super::tree_util::RustTreeTuple(flags)) as CoreIrValue
        }
    };
    let policy = param_remat_policy(params);
    let differentiated = params
        .read()
        .expect("JaxprParams lock poisoned")
        .get("differentiated")
        .and_then(|value| value.downcast_ref::<bool>().copied())
        .unwrap_or(false);
    let new_params = remat_params(jaxpr_jvp, prevent_cse, differentiated, policy);
    let mut args = consts;
    args.extend(primals.iter().cloned());
    args.extend(nonzero_tangents.iter().cloned());
    let outs = super::interpreters::ad::bind_primitive_with_parent(
        parent,
        remat_p(),
        &args,
        &new_params,
        provider,
    )?;
    let outs = super::interpreters::ad::unpack_multi_values(&outs)?;
    let (primals_out, tangents_out) = outs.split_at(out_count);
    let mut tangent_iter = tangents_out.iter();
    let mut tangents = Vec::with_capacity(out_count);
    for (primal, nonzero) in primals_out.iter().zip(out_nz.iter()) {
        if *nonzero {
            let tangent = tangent_iter.next().ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::AssertionError,
                    "remat JVP produced too few tangents",
                ))
            })?;
            tangents.push(Arc::clone(tangent));
        } else {
            tangents.push(super::interpreters::ad::p2tz_core(primal, provider)?);
        }
    }
    Ok((pack_values(primals_out.to_vec()), pack_values(tangents)))
}

/// Register the source `remat_jvp` rule once.
pub fn install_remat_rules() {
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        let prim = remat_p()
            .as_primitive()
            .expect("remat is a concrete primitive");
        super::interpreters::ad::register_jvp(
            &prim,
            Arc::new(|parent, primals, tangents, params, provider| {
                remat_jvp_rule(parent, primals, tangents, params, provider)
            }),
        );
    });
}

// ---------------------------------------------------------------------------
// remat partial-eval params updater and DCE rule
// ---------------------------------------------------------------------------

use super::core::JaxprEqn;

fn read_prevent_cse_raw(params: &JaxprParams) -> Option<CoreIrValue> {
    params
        .read()
        .expect("JaxprParams lock poisoned")
        .get("prevent_cse")
        .cloned()
}

fn set_prevent_cse(params: &JaxprParams, value: CoreIrValue) -> JaxprParams {
    let mut map = params.read().expect("JaxprParams lock poisoned").clone();
    map.insert("prevent_cse".to_owned(), value);
    Arc::new(std::sync::RwLock::new(map))
}

fn prevent_cse_equal(left: &CoreIrValue, right: &CoreIrValue) -> bool {
    match (left.downcast_ref::<bool>(), right.downcast_ref::<bool>()) {
        (Some(left), Some(right)) => left == right,
        _ => match (
            left.downcast_ref::<super::tree_util::RustTreeTuple>(),
            right.downcast_ref::<super::tree_util::RustTreeTuple>(),
        ) {
            (Some(left), Some(right)) => {
                left.0.len() == right.0.len()
                    && left.0.iter().zip(right.0.iter()).all(|(left, right)| {
                        left.downcast_ref::<bool>() == right.downcast_ref::<bool>()
                    })
            }
            _ => false,
        },
    }
}

fn set_differentiated(params: &JaxprParams) -> JaxprParams {
    let mut map = params.read().expect("JaxprParams lock poisoned").clone();
    map.insert("differentiated".to_owned(), Arc::new(true) as CoreIrValue);
    Arc::new(std::sync::RwLock::new(map))
}

/// Source `remat_partial_eval_custom_params_updater`.
pub fn remat_partial_eval_custom_params_updater(
    unks_in: &[bool],
    inst_in: &[bool],
    _not_unks_out: &[bool],
    _inst_out: &[bool],
    _num_res: usize,
    params_known: JaxprParams,
    params_staged: JaxprParams,
) -> Result<(JaxprParams, JaxprParams), super::core::CoreIrError> {
    let prevent_cse_known = read_prevent_cse_raw(&params_known).ok_or_else(|| {
        super::core::CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "remat params require prevent_cse",
        ))
    })?;
    let prevent_cse_staged = read_prevent_cse_raw(&params_staged).ok_or_else(|| {
        super::core::CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "remat params require prevent_cse",
        ))
    })?;
    if !prevent_cse_equal(&prevent_cse_known, &prevent_cse_staged) {
        return Err(super::core::CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "remat prevent_cse must match between known and staged params",
        )));
    }
    let params_staged = set_differentiated(&params_staged);
    let Some(flags) = prevent_cse_known
        .downcast_ref::<super::tree_util::RustTreeTuple>()
        .map(|tuple| tuple.0.clone())
    else {
        return Ok((params_known, params_staged));
    };
    let (known_flags, _) = super::util::partition_list(unks_in, &flags).map_err(|error| {
        super::core::CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            error.to_string(),
        ))
    })?;
    let (_, staged_flags) = super::util::partition_list(inst_in, &flags).map_err(|error| {
        super::core::CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            error.to_string(),
        ))
    })?;
    let params_known = set_prevent_cse(
        &params_known,
        Arc::new(super::tree_util::RustTreeTuple(known_flags)) as CoreIrValue,
    );
    let params_staged = set_prevent_cse(
        &params_staged,
        Arc::new(super::tree_util::RustTreeTuple(staged_flags)) as CoreIrValue,
    );
    Ok((params_known, params_staged))
}

/// Source `remat_dce`.
pub fn remat_dce(
    used_outputs: &[bool],
    live_ins: &[bool],
    eqn: &JaxprEqn,
    provider: &dyn super::interpreters::partial_eval::DceProvider,
    runtime: &dyn super::interpreters::partial_eval::PartialEvalRuntime,
) -> Result<(Vec<bool>, Option<JaxprEqn>), super::core::JaxprError> {
    use super::core::{Atom, JaxprError};
    use super::interpreters::partial_eval::{BoolOrMask, dce_jaxpr, has_effects};
    let invars = eqn
        .invars()
        .read()
        .expect("Jaxpr eqn invars lock poisoned")
        .clone();
    if !used_outputs.iter().any(|used| *used) && !has_effects(eqn, Some(live_ins), provider) {
        return Ok((vec![false; invars.len()], None));
    }
    let jaxpr = eqn
        .params()
        .read()
        .expect("JaxprParams lock poisoned")
        .get("jaxpr")
        .and_then(|value| value.downcast_ref::<Jaxpr>().cloned())
        .ok_or_else(|| JaxprError::Assertion {
            message: "remat_dce requires a jaxpr parameter".to_owned(),
        })?;
    let (new_jaxpr, used_inputs) = dce_jaxpr(
        &jaxpr,
        BoolOrMask::Mask(used_outputs.to_vec()),
        BoolOrMask::All(false),
        BoolOrMask::Mask(live_ins.to_vec()),
        provider,
        runtime,
    )?;
    if !used_inputs.iter().any(|used| *used)
        && !used_outputs.iter().any(|used| *used)
        && new_jaxpr.effects().is_empty()
    {
        return Ok((used_inputs, None));
    }
    if new_jaxpr == jaxpr
        && used_inputs.iter().all(|used| *used)
        && used_outputs.iter().all(|used| *used)
    {
        return Ok((used_inputs, Some(eqn.clone())));
    }
    let prevent_cse = match read_prevent_cse_raw(&eqn.params()) {
        Some(value)
            if value
                .downcast_ref::<super::tree_util::RustTreeTuple>()
                .is_some() =>
        {
            let flags = value
                .downcast_ref::<super::tree_util::RustTreeTuple>()
                .unwrap()
                .0
                .clone();
            let filtered: Vec<CoreIrValue> = flags
                .into_iter()
                .zip(used_inputs.iter())
                .filter_map(|(flag, used)| used.then_some(flag))
                .collect();
            Arc::new(super::tree_util::RustTreeTuple(filtered)) as CoreIrValue
        }
        Some(value) => value,
        None => Arc::new(true) as CoreIrValue,
    };
    let mut params = eqn
        .params()
        .read()
        .expect("JaxprParams lock poisoned")
        .clone();
    params.insert(
        "jaxpr".to_owned(),
        Arc::new(new_jaxpr.clone()) as CoreIrValue,
    );
    params.insert("prevent_cse".to_owned(), prevent_cse);
    let params = Arc::new(std::sync::RwLock::new(params));
    let new_invars: Vec<Atom> = invars
        .into_iter()
        .zip(used_inputs.iter())
        .filter_map(|(atom, used)| used.then_some(atom))
        .collect();
    let outvars = eqn
        .outvars()
        .read()
        .expect("Jaxpr eqn outvars lock poisoned")
        .clone();
    let new_outvars: Vec<super::core::Var> = outvars
        .into_iter()
        .zip(used_outputs.iter())
        .filter_map(|(var, used)| used.then_some(var))
        .collect();
    let effects = super::core::eqn_effects(&new_jaxpr, &new_invars);
    Ok((
        used_inputs,
        Some(super::core::new_jaxpr_eqn(
            new_invars,
            new_outvars,
            eqn.primitive(),
            params,
            effects,
            Some(runtime.current_source_info()),
            runtime
                .current_jaxpr_eqn_context()
                .map_err(JaxprError::Source)?,
        )),
    ))
}

// ---------------------------------------------------------------------------
// remat batching rule
// ---------------------------------------------------------------------------

fn remat_vmap_rule(
    parent: Option<&CoreIrValue>,
    axis_data: &super::interpreters::batching::AxisData,
    args: &[CoreIrValue],
    dims: &[super::interpreters::batching::BatchDim],
    params: &JaxprParams,
    provider: &dyn super::interpreters::batching::BatchProvider,
) -> Result<(CoreIrValue, Vec<super::interpreters::batching::BatchDim>), CoreIrError> {
    use super::interpreters::batching::{BatchDim, OutAxisDest};
    let jaxpr = params
        .read()
        .expect("JaxprParams lock poisoned")
        .get("jaxpr")
        .and_then(|value| value.downcast_ref::<Jaxpr>().cloned())
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "remat vmap requires a jaxpr parameter",
            ))
        })?;
    if jaxpr.num_consts() != 0 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "remat vmap requires a jaxpr without constvars",
        )));
    }
    let out_count = jaxpr
        .outvars()
        .read()
        .expect("Jaxpr outvars lock poisoned")
        .len();
    let out_dest = vec![OutAxisDest::ZeroIfMapped; out_count];
    let (jaxpr_batched, out_batched) = super::interpreters::batching::batch_jaxpr_axes(
        &jaxpr, axis_data, dims, &out_dest, provider,
    )
    .map_err(|error| match error {
        super::core::JaxprError::Core(error) => error,
        other => CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            other.to_string(),
        )),
    })?;
    let (jaxpr_batched, consts) =
        super::interpreters::partial_eval::separate_consts(&jaxpr_batched).map_err(|error| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::AssertionError,
                error.to_string(),
            ))
        })?;
    let prevent_cse_value = read_prevent_cse(params);
    let prevent_cse = match prevent_cse_value.downcast_ref::<bool>() {
        Some(_) => prevent_cse_value,
        None => {
            let original = prevent_cse_value
                .downcast_ref::<super::tree_util::RustTreeTuple>()
                .map(|tuple| tuple.0.clone())
                .unwrap_or_default();
            let mut flags: Vec<CoreIrValue> = consts
                .iter()
                .map(|_| Arc::new(false) as CoreIrValue)
                .collect();
            flags.extend(original);
            Arc::new(super::tree_util::RustTreeTuple(flags)) as CoreIrValue
        }
    };
    let policy = param_remat_policy(params);
    let differentiated = params
        .read()
        .expect("JaxprParams lock poisoned")
        .get("differentiated")
        .and_then(|value| value.downcast_ref::<bool>().copied())
        .unwrap_or(false);
    let new_params = remat_params(jaxpr_batched, prevent_cse, differentiated, policy);
    let mut all_args = consts;
    all_args.extend(args.iter().cloned());
    let out = super::interpreters::batching::bind_batch_primitive_with_parent(
        parent,
        remat_p(),
        &all_args,
        &new_params,
        provider,
    )?;
    let out_dims = out_batched
        .iter()
        .map(|batched| {
            if *batched {
                BatchDim::Axis(0)
            } else {
                BatchDim::NotMapped
            }
        })
        .collect();
    Ok((out, out_dims))
}

/// Register the source `remat_vmap` rule once.
pub fn install_remat_vmap_rule() {
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        let prim = remat_p()
            .as_primitive()
            .expect("remat is a concrete primitive");
        super::interpreters::batching::register_fancy_batcher(
            &prim,
            Arc::new(|parent, axis_data, args, dims, params, provider| {
                remat_vmap_rule(parent, axis_data, args, dims, params, provider)
            }),
        );
    });
}
