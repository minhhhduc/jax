//! Port checks for `jax/_src/pallas/cost_estimate.py`.

use std::sync::Arc;

use indexmap::IndexMap;

use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Effects, Jaxpr, JaxprConstructionRuntime, JaxprEqnContext,
    JaxprEqnContextProvider, PrimitiveRef, ShapedArray, SourceError, Var, new_jaxpr_eqn, primitive,
};
use jax::_src::dtypes::DType;
use jax::_src::lax::lax;
use jax::_src::pallas::cost_estimate::{
    Context, CostEstimate, cost_estimate_jaxpr, estimate_cost, get_cost_rule, register_cost_rule,
};

struct EmptyCtxProvider;

impl JaxprEqnContextProvider for EmptyCtxProvider {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }
    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}

impl JaxprConstructionRuntime for EmptyCtxProvider {
    fn enable_checks(&self) -> bool {
        false
    }
}

fn ctx() -> JaxprEqnContext {
    JaxprEqnContext::new(&EmptyCtxProvider).unwrap()
}

fn shaped(shape: &[usize], dtype: DType) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(
        shape
            .iter()
            .map(|&dim| num_bigint::BigInt::from(dim))
            .collect(),
        dtype,
        false,
    ))
}

/// A jaxpr with one eqn `primitive(x, y) -> out` over `[3, 4]` f32 operands.
fn unary_jaxpr(primitive: PrimitiveRef) -> Jaxpr {
    let x = Var::new(shaped(&[3, 4], DType::Float32));
    let y = Var::new(shaped(&[3, 4], DType::Float32));
    let out = Var::new(shaped(&[3, 4], DType::Float32));
    Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone(), y.clone()],
        vec![Atom::Var(out.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x), Atom::Var(y)],
            vec![out],
            primitive,
            IndexMap::new(),
            Effects::new(),
            Some(jax::_src::source_info_util::new_source_info()),
            ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap()
}

#[test]
fn cost_estimate_jaxpr_sums_registered_rules() {
    // Binary ops cost 1 FLOP per output element.
    let estimate = cost_estimate_jaxpr(&unary_jaxpr(lax::add_p().clone()));
    assert_eq!(
        estimate,
        CostEstimate {
            flops: 12,
            transcendentals: 0,
            bytes_accessed: 0,
        }
    );

    // Transcendental unary ops count transcendental units.
    let estimate = cost_estimate_jaxpr(&unary_jaxpr(lax::cos_p().clone()));
    assert_eq!(
        estimate,
        CostEstimate {
            flops: 0,
            transcendentals: 12,
            bytes_accessed: 0,
        }
    );

    // Non-transcendental unary ops count FLOPs.
    let estimate = cost_estimate_jaxpr(&unary_jaxpr(lax::neg_p().clone()));
    assert_eq!(estimate.flops, 12);

    // Unknown primitives contribute nothing.
    let estimate = cost_estimate_jaxpr(&unary_jaxpr(PrimitiveRef::from(&primitive("copy"))));
    assert_eq!(estimate, CostEstimate::default());

    // Registered rules are discoverable per primitive.
    assert!(get_cost_rule(lax::add_p()).is_some());
    assert!(get_cost_rule(&PrimitiveRef::from(&primitive("copy"))).is_none());
}

#[test]
fn custom_rules_override_and_accumulate() {
    let custom = lax::mul_p().clone();
    let primitive = custom.as_primitive().expect("concrete primitive");
    register_cost_rule(
        &primitive,
        Arc::new(|ctx: &Context, _| CostEstimate {
            flops: ctx.avals_in.len() as u64 * 100,
            transcendentals: 0,
            bytes_accessed: 7,
        }),
    );
    let estimate = cost_estimate_jaxpr(&unary_jaxpr(custom));
    assert_eq!(estimate.flops, 200);
    assert_eq!(estimate.bytes_accessed, 7);
}

#[test]
fn estimate_cost_reports_the_tracing_boundary() {
    let error = estimate_cost().unwrap_err();
    assert!(error.to_string().contains("needs the Pallas tracing layer"));
}
