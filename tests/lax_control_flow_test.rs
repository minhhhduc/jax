//! `lax.cond` and `lax.while_loop` over the host execution provider.

use std::sync::Arc;

use indexmap::IndexMap;

use jax::_src::core::PrimitiveRef;
use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrError, CoreIrValue, Effects, Jaxpr, JaxprConstructionRuntime,
    JaxprEqnContext, JaxprEqnContextProvider, Literal, ShapedArray, SourceError, Var,
    new_jaxpr_eqn, primitive,
};
use jax::_src::dtypes::DType;
use jax::_src::host_array::{HostArray, HostScalar};
use jax::_src::lax::lax;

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

fn aval(dtype: DType) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(Vec::new(), dtype, false))
}

fn primitive_ref(name: &str) -> PrimitiveRef {
    PrimitiveRef::from(&primitive(name))
}

fn f32_literal(value: f32) -> Atom {
    Atom::Literal(Literal::new(
        Arc::new(HostArray::from_vec_f32(vec![value])) as CoreIrValue,
        aval(DType::Float32),
    ))
}

fn unary_binary_jaxpr(name: &str) -> Jaxpr {
    let x = Var::new(aval(DType::Float32));
    let out = Var::new(aval(DType::Float32));
    Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(out.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x), f32_literal(1.0)],
            vec![out],
            primitive_ref(name),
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

fn scalar_input(value: f32) -> CoreIrValue {
    Arc::new(HostArray::scalar(HostScalar::F32(value)).unwrap()) as CoreIrValue
}

fn scalar_output(value: &CoreIrValue) -> f32 {
    let host = (&**value as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .expect("expected HostArray");
    match host.scalar_value().expect("expected a scalar") {
        HostScalar::F32(value) => value,
        other => panic!("unexpected scalar {other:?}"),
    }
}

#[test]
fn cond_selects_the_indexed_branch() {
    let branches = [unary_binary_jaxpr("add"), unary_binary_jaxpr("mul")];
    let input = scalar_input(4.0);
    let outputs = lax::cond(0, std::slice::from_ref(&input), &branches).unwrap();
    assert_eq!(scalar_output(&outputs[0]), 5.0);
    let outputs = lax::cond(1, &[input], &branches).unwrap();
    assert_eq!(scalar_output(&outputs[0]), 4.0);
    assert!(matches!(
        lax::cond(2, &[scalar_input(1.0)], &branches),
        Err(CoreIrError::Source(_))
    ));
}

#[test]
fn while_loop_iterates_until_the_condition_is_false() {
    // cond: x < 5.0
    let x = Var::new(aval(DType::Float32));
    let pred = Var::new(AbstractValueRef::new(ShapedArray::new(
        Vec::new(),
        DType::Bool,
        false,
    )));
    let cond_jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(pred.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x), f32_literal(5.0)],
            vec![pred],
            primitive_ref("lt"),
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
    .unwrap();
    // body: x + 1.0
    let body_jaxpr = unary_binary_jaxpr("add");

    let outputs = lax::while_loop(&cond_jaxpr, &body_jaxpr, 0, 0, &[scalar_input(1.0)]).unwrap();
    assert_eq!(scalar_output(&outputs[0]), 5.0);

    // Already-false condition leaves the carry untouched.
    let outputs = lax::while_loop(&cond_jaxpr, &body_jaxpr, 0, 0, &[scalar_input(9.0)]).unwrap();
    assert_eq!(scalar_output(&outputs[0]), 9.0);
}

#[test]
fn control_flow_runs_inside_a_larger_jaxpr() {
    let branches = [unary_binary_jaxpr("add"), unary_binary_jaxpr("mul")];
    let x = Var::new(aval(DType::Float32));
    let index = Var::new(AbstractValueRef::new(ShapedArray::new(
        Vec::new(),
        DType::Int32,
        false,
    )));
    let out = Var::new(aval(DType::Float32));
    let branches_value: CoreIrValue = Arc::new(jax::_src::tree_util::PyTreeList(
        branches
            .iter()
            .map(|jaxpr| Arc::new(jaxpr.clone()) as CoreIrValue)
            .collect(),
    ));
    let mut params: IndexMap<String, CoreIrValue> = IndexMap::new();
    params.insert("branches".to_owned(), branches_value);
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![index.clone(), x.clone()],
        vec![Atom::Var(out.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(index), Atom::Var(x)],
            vec![out],
            lax::cond_p().clone(),
            params,
            Effects::new(),
            Some(jax::_src::source_info_util::new_source_info()),
            ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let args = [
        Arc::new(HostArray::from_vec_i32(vec![1])) as CoreIrValue,
        scalar_input(3.0),
    ];
    let mut provider = jax::_src::lax::eval::HostArrayEvalProvider;
    let results = jax::_src::core::eval_jaxpr(&jaxpr, &[], &args, false, &mut provider).unwrap();
    assert_eq!(scalar_output(&results[0]), 3.0);
}
