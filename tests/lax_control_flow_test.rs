//! `lax.cond`, `lax.while_loop`, and `lax.reduce_window` via StableHLO/PJRT.

use std::sync::Arc;

use indexmap::IndexMap;

use jax::_src::core::PrimitiveRef;
use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Effects, Jaxpr, JaxprConstructionRuntime,
    JaxprEqnContext, JaxprEqnContextProvider, Literal, ShapedArray, SourceError, Var,
    new_jaxpr_eqn, primitive,
};
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayScalar};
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
        Arc::new(NdArrayValue::scalar(NdArrayScalar::F32(value)).unwrap()) as CoreIrValue,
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
    Arc::new(NdArrayValue::scalar(NdArrayScalar::F32(value)).unwrap()) as CoreIrValue
}

fn scalar_output(value: &CoreIrValue) -> f32 {
    let host = (&**value as &dyn std::any::Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue");
    match host.scalar_value().expect("expected a scalar") {
        NdArrayScalar::F32(value) => value,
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
    // Upstream `jax/_src/lax/control_flow/conditionals.py:130-134` & `stablehlo.case`:
    // out-of-bounds branch indices clamp to `[0, branches.len() - 1]`.
    let clamped = lax::cond(2, &[scalar_input(4.0)], &branches).unwrap();
    assert_eq!(scalar_output(&clamped[0]), 4.0);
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
    let branches_value: CoreIrValue = Arc::new(jax::_src::tree_util::RustTreeList(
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
    let backend = jax::_src::api::default_cpu_backend().unwrap();
    let compiled =
        jax::_src::api::jit_compile_jaxpr(&backend.client, "cond_in_jaxpr", &jaxpr, &[]).unwrap();
    let idx_dev = jax::_src::api::device_put_default(
        &jax::numpy::array(1_i32).to_host().unwrap(),
    )
    .unwrap();
    let x_dev = jax::_src::api::device_put_default(
        &jax::numpy::array(3.0_f32).to_host().unwrap(),
    )
    .unwrap();
    let results = compiled.call(&[&idx_dev, &x_dev], None).unwrap();
    assert_eq!(results[0].as_f32_vec().unwrap(), vec![3.0]);
}

fn reducer_jaxpr(name: &str) -> Jaxpr {
    let left = Var::new(aval(DType::Float32));
    let right = Var::new(aval(DType::Float32));
    let out = Var::new(aval(DType::Float32));
    Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![left.clone(), right.clone()],
        vec![Atom::Var(out.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(left), Atom::Var(right)],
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

fn f32_vector(values: Vec<f32>) -> CoreIrValue {
    Arc::new(NdArrayValue::from_vec_f32(values)) as CoreIrValue
}

fn f32_values(value: &CoreIrValue) -> Vec<f32> {
    let host = (&**value as &dyn std::any::Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue");
    match host.storage() {
        jax::_src::ndarray_host::NdArrayStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

#[test]
fn reduce_window_sums_sliding_windows() {
    let add = reducer_jaxpr("add");
    let operand = f32_vector(vec![1.0, 2.0, 3.0, 4.0]);
    let init = scalar_input(0.0);

    let result = lax::reduce_window(
        std::slice::from_ref(&operand),
        std::slice::from_ref(&init),
        &add,
        &[2],
        &[1],
        &[(0, 0)],
        &[1],
        &[1],
    )
    .unwrap();
    assert_eq!(f32_values(&result), vec![3.0, 5.0, 7.0]);

    // Stride 2.
    let result = lax::reduce_window(
        std::slice::from_ref(&operand),
        std::slice::from_ref(&init),
        &add,
        &[2],
        &[2],
        &[(0, 0)],
        &[1],
        &[1],
    )
    .unwrap();
    assert_eq!(f32_values(&result), vec![3.0, 7.0]);

    // Explicit low padding includes the initial value in the first window.
    let result =
        lax::reduce_window(&[operand], &[init], &add, &[2], &[1], &[(1, 0)], &[1], &[1]).unwrap();
    assert_eq!(f32_values(&result), vec![1.0, 3.0, 5.0, 7.0]);
}
