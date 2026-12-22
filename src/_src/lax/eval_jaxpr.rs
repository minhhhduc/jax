//! Transformation rules for the `jax/_src/lax/eval_jaxpr.py` call primitive.
//!
//! The host/native runtime owns eager execution of a nested Jaxpr. This module
//! owns the source-facing primitive metadata and the transformations which can
//! be expressed through the Rust AD and batching interpreters.

use std::sync::{Arc, OnceLock, RwLock};

use indexmap::IndexMap;

use crate::_src::ad_util::Zero;
use crate::_src::core::{
    CoreIrError, CoreIrValue, Jaxpr, JaxprParams, JaxprTuple, Primitive, PrimitiveRef,
    SourceError, SourceErrorClass,
};
use crate::_src::interpreters::{ad, batching};

fn source_error(class: SourceErrorClass, message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(class, message))
}

fn jaxpr_error(error: crate::_src::core::JaxprError) -> CoreIrError {
    match error {
        crate::_src::core::JaxprError::Core(error) => error,
        crate::_src::core::JaxprError::Source(error) => CoreIrError::Source(error),
        other => source_error(SourceErrorClass::AssertionError, other.to_string()),
    }
}

fn call_jaxpr(params: &JaxprParams) -> Result<Jaxpr, CoreIrError> {
    params
        .read()
        .expect("eval_jaxpr params lock poisoned")
        .get("call_jaxpr")
        .and_then(|value| value.downcast_ref::<Jaxpr>().cloned())
        .ok_or_else(|| {
            source_error(
                SourceErrorClass::TypeError,
                "eval_jaxpr requires a `call_jaxpr` parameter",
            )
        })
}

fn with_call_jaxpr(params: &JaxprParams, jaxpr: Jaxpr) -> JaxprParams {
    let mut values = params
        .read()
        .expect("eval_jaxpr params lock poisoned")
        .clone();
    values.insert("call_jaxpr".to_owned(), Arc::new(jaxpr) as CoreIrValue);
    Arc::new(RwLock::new(values))
}

fn pack_results(primitive: &Primitive, values: Vec<CoreIrValue>) -> CoreIrValue {
    if primitive.multiple_results() {
        Arc::new(JaxprTuple::new(values))
    } else {
        values.into_iter().next().expect("single result is present")
    }
}

fn abstract_eval_call(
    primitive: &Primitive,
    args: &[CoreIrValue],
    params: &JaxprParams,
) -> Result<CoreIrValue, CoreIrError> {
    let jaxpr = call_jaxpr(params)?;
    let in_avals = jaxpr.in_avals();
    if args.len() != in_avals.len() {
        return Err(source_error(
            SourceErrorClass::TypeError,
            format!(
                "eval_jaxpr expected {} arguments, got {}",
                in_avals.len(),
                args.len()
            ),
        ));
    }
    let out = pack_results(
        primitive,
        jaxpr
            .out_avals()
            .into_iter()
            .map(|aval| Arc::new(aval) as CoreIrValue)
            .collect(),
    );
    Ok(Arc::new(JaxprTuple::new(vec![
        out,
        jaxpr.effects() as CoreIrValue,
    ])))
}

fn eval_impl_boundary(_: &[CoreIrValue], _: &JaxprParams) -> Result<CoreIrValue, CoreIrError> {
    Err(source_error(
        SourceErrorClass::ProviderError,
        "eval_jaxpr eager execution requires a host/provider evaluation context",
    ))
}

fn eval_jaxpr_jvp(
    primitive: &Primitive,
    parent: Option<&CoreIrValue>,
    primals: &[CoreIrValue],
    tangents: &[CoreIrValue],
    params: &JaxprParams,
    provider: &dyn ad::AdProvider,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let jaxpr = call_jaxpr(params)?;
    if primals.len() != tangents.len() {
        return Err(source_error(
            SourceErrorClass::AssertionError,
            format!(
                "eval_jaxpr JVP expected equal primal/tangent lengths, got {} and {}",
                primals.len(),
                tangents.len()
            ),
        ));
    }
    let nonzeros: Vec<bool> = tangents.iter().map(|value| !ad::is_zero(value)).collect();
    let nz_tangents: Vec<CoreIrValue> = tangents
        .iter()
        .zip(nonzeros.iter().copied())
        .filter_map(|(value, nonzero)| nonzero.then_some(Arc::clone(value)))
        .collect();
    let (jvp_jaxpr, nonzeros_out) = ad::jvp_jaxpr(&jaxpr, &nonzeros, &[false], provider)
        .map_err(jaxpr_error)?;
    let mut args = Vec::with_capacity(primals.len() + nz_tangents.len());
    args.extend(primals.iter().cloned());
    args.extend(nz_tangents);
    let bound = ad::bind_primitive_with_parent(
        parent,
        &PrimitiveRef::from(primitive),
        &args,
        &with_call_jaxpr(params, jvp_jaxpr),
        provider,
    )?;
    let values = ad::unpack_multi_values(&bound)?;
    let output_count = jaxpr.out_avals().len();
    if values.len() < output_count {
        return Err(source_error(
            SourceErrorClass::AssertionError,
            "eval_jaxpr JVP returned too few primal outputs",
        ));
    }
    let (primal_out, tangent_values) = values.split_at(output_count);
    let mut tangent_iter = tangent_values.iter();
    let mut tangent_out = Vec::with_capacity(output_count);
    for (aval, nonzero) in jaxpr.out_avals().iter().zip(nonzeros_out) {
        if nonzero {
            tangent_out.push(Arc::clone(tangent_iter.next().ok_or_else(|| {
                source_error(
                    SourceErrorClass::AssertionError,
                    "eval_jaxpr JVP returned too few nonzero tangents",
                )
            })?));
        } else {
            tangent_out.push(Arc::new(Zero::new(aval.to_tangent_aval()?)) as CoreIrValue);
        }
    }
    if tangent_iter.next().is_some() {
        return Err(source_error(
            SourceErrorClass::AssertionError,
            "eval_jaxpr JVP returned too many nonzero tangents",
        ));
    }
    Ok((
        Arc::new(JaxprTuple::new(primal_out.to_vec())) as CoreIrValue,
        Arc::new(JaxprTuple::new(tangent_out)) as CoreIrValue,
    ))
}

fn eval_jaxpr_batch(
    primitive: &Primitive,
    parent: Option<&CoreIrValue>,
    axis_data: &batching::AxisData,
    args: &[CoreIrValue],
    dims: &[batching::BatchDim],
    params: &JaxprParams,
    provider: &dyn batching::BatchProvider,
) -> Result<(CoreIrValue, Vec<batching::BatchDim>), CoreIrError> {
    let jaxpr = call_jaxpr(params)?;
    let (batched_jaxpr, out_dims) = batching::batch_jaxpr2(&jaxpr, axis_data, dims, provider)
        .map_err(jaxpr_error)?;
    let bound = batching::bind_batch_primitive_with_parent(
        parent,
        &PrimitiveRef::from(primitive),
        args,
        &with_call_jaxpr(params, batched_jaxpr),
        provider,
    )?;
    Ok((bound, out_dims))
}

pub fn eval_jaxpr_transpose(
    ct: CoreIrValue,
    args: &[CoreIrValue],
    params: &JaxprParams,
    provider: &dyn ad::AdProvider,
) -> Result<Option<IndexMap<String, CoreIrValue>>, CoreIrError> {
    let jaxpr = call_jaxpr(params)?;
    let consts = jaxpr
        .consts()
        .read()
        .expect("eval_jaxpr consts lock poisoned")
        .clone();
    let (_, logs) = ad::backward_pass(&jaxpr, false, &consts, args, &[ct], provider)
        .map_err(jaxpr_error)?;
    Ok(Some(logs))
}

/// Register the source call-primitive contract and the Rust transformations
/// which have an equivalent provider-backed implementation.
pub fn register_call_primitive_rules(
    primitive: &Primitive,
    _name: Option<&str>,
    _inline_jax_late: bool,
) {
    primitive.set_multiple_results(true);
    primitive.def_impl(Arc::new(eval_impl_boundary));
    let abstract_primitive = primitive.clone();
    primitive.def_effectful_abstract_eval(Arc::new(move |args, params| {
        abstract_eval_call(&abstract_primitive, args, params)
    }));

    let jvp_primitive = primitive.clone();
    ad::register_jvp(
        primitive,
        Arc::new(move |parent, primals, tangents, params, provider| {
            eval_jaxpr_jvp(&jvp_primitive, parent, primals, tangents, params, provider)
        }),
    );

    let linearize_primitive = primitive.clone();
    ad::register_linearize(
        primitive,
        Arc::new(move |parent, is_vjp, nonzeros, primals, params, provider| {
            ad::fallback_linearize_rule(
                parent,
                &PrimitiveRef::from(&linearize_primitive),
                is_vjp,
                nonzeros,
                primals,
                params,
                provider,
            )
        }),
    );

    ad::register_fancy_transpose(primitive, Arc::new(eval_jaxpr_transpose));

    let batch_primitive = primitive.clone();
    batching::register_fancy_batcher(
        primitive,
        Arc::new(move |parent, axis_data, args, dims, params, provider| {
            eval_jaxpr_batch(&batch_primitive, parent, axis_data, args, dims, params, provider)
        }),
    );
}

/// Return the canonical `eval_jaxpr` primitive, initializing its rules once.
pub fn eval_jaxpr_p() -> &'static Primitive {
    static PRIMITIVE: OnceLock<Primitive> = OnceLock::new();
    PRIMITIVE.get_or_init(|| {
        let primitive = Primitive::new("eval_jaxpr");
        register_call_primitive_rules(&primitive, Some("eval_jaxpr"), true);
        primitive
    })
}

/// Construct and register a source-shaped nested-call primitive.
pub fn create_call_primitive(name: impl Into<String>, inline_jax_late: bool) -> Primitive {
    let primitive = Primitive::new(name);
    register_call_primitive_rules(&primitive, None, inline_jax_late);
    primitive
}

/// Ensure the canonical primitive is initialized for callers that install
/// primitive registries at module setup time.
pub fn ensure_registered() {
    let _ = eval_jaxpr_p();
}
