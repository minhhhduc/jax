//! Port checks for the `jax/_src/pallas/utils.py` lowering helpers and the
//! scan/while -> fori_loop pattern matchers.

use std::sync::Arc;

use indexmap::IndexMap;

use jax::_src::core::{
    Atom, CoreIrValue, Effects, Jaxpr, JaxprConstructionRuntime, JaxprEqnContext,
    JaxprEqnContextProvider, Literal, PrimitiveRef, ShapedArray, SourceError, Var,
    new_jaxpr_eqn, primitive,
};
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayScalar, NdArrayStorage};
use jax::_src::pallas::utils::{
    pattern_match_scan_to_fori_loop, pattern_match_while_to_fori_loop, select_n_lowering_helper,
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

fn aval(dtype: DType) -> jax::_src::core::AbstractValueRef {
    jax::_src::core::AbstractValueRef::new(ShapedArray::new(Vec::new(), dtype, false))
}

fn primitive_ref(name: &str) -> PrimitiveRef {
    PrimitiveRef::from(&primitive(name))
}

fn i32_literal(value: i32) -> Atom {
    Atom::Literal(Literal::new(
        Arc::new(NdArrayValue::from_vec_i32(vec![value])) as CoreIrValue,
        aval(DType::Int32),
    ))
}

fn eqn(
    invars: Vec<Atom>,
    outvars: Vec<Var>,
    name: &str,
) -> jax::_src::core::JaxprEqn {
    new_jaxpr_eqn(
        invars,
        outvars,
        primitive_ref(name),
        IndexMap::new(),
        Effects::new(),
        Some(jax::_src::source_info_util::new_source_info()),
        ctx(),
    )
}

fn jaxpr(
    constvars: Vec<Var>,
    invars: Vec<Var>,
    outvars: Vec<Atom>,
    eqns: Vec<jax::_src::core::JaxprEqn>,
) -> Jaxpr {
    Jaxpr::new_normal(
        &EmptyCtxProvider,
        constvars,
        invars,
        outvars,
        eqns,
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap()
}

fn f32_arr(data: Vec<f32>) -> CoreIrValue {
    Arc::new(NdArrayValue::from_vec_f32(data)) as CoreIrValue
}

fn i32_data(value: &CoreIrValue) -> Vec<i32> {
    let host = (&**value as &dyn std::any::Any)
        .downcast_ref::<NdArrayValue>()
        .expect("host array");
    match host.storage() {
        NdArrayStorage::I32(values) => values.clone(),
        other => panic!("expected i32 storage, got {other:?}"),
    }
}

#[test]
fn select_n_lowering_helper_builds_a_balanced_select_tree() {
    let cases = [f32_arr(vec![10.0]), f32_arr(vec![20.0]), f32_arr(vec![30.0])];
    let pick = |which: i32| {
        let which = Arc::new(NdArrayValue::scalar(NdArrayScalar::I64(i64::from(which))).unwrap()) as CoreIrValue;
        let out = select_n_lowering_helper(&which, &cases).unwrap();
        let host = (&*out as &dyn std::any::Any)
            .downcast_ref::<NdArrayValue>()
            .expect("host array");
        match host.storage() {
            NdArrayStorage::F32(values) => values[0],
            other => panic!("expected f32 storage, got {other:?}"),
        }
    };
    assert_eq!(pick(0), 10.0);
    assert_eq!(pick(1), 20.0);
    assert_eq!(pick(2), 30.0);
    let which = Arc::new(NdArrayValue::scalar(NdArrayScalar::I64(0)).unwrap()) as CoreIrValue;
    assert!(select_n_lowering_helper(&which, &[]).is_err());
}

#[test]
fn scan_pattern_drops_the_loop_index_increment() {
    let provider = EmptyCtxProvider;
    let index = Var::new(aval(DType::Int32));
    let carry = Var::new(aval(DType::Float32));
    let next_index = Var::new(aval(DType::Int32));
    let body = jaxpr(
        Vec::new(),
        vec![index.clone(), carry.clone()],
        vec![Atom::Var(next_index.clone()), Atom::Var(carry)],
        vec![eqn(
            vec![Atom::Var(index), i32_literal(1)],
            vec![next_index],
            "add",
        )],
    );
    let (rewritten, matched) =
        pattern_match_scan_to_fori_loop(&provider, &body, 0, 2).unwrap();
    assert!(matched);
    assert_eq!(rewritten.eqns().read().expect("jaxpr lock").len(), 0);
    assert_eq!(rewritten.outvars().read().expect("jaxpr lock").len(), 1);

    // A float loop index is treated as DCEd.
    let index = Var::new(aval(DType::Float32));
    let carry = Var::new(aval(DType::Float32));
    let next_index = Var::new(aval(DType::Int32));
    let body = jaxpr(
        Vec::new(),
        vec![index.clone(), carry.clone()],
        vec![Atom::Var(next_index.clone()), Atom::Var(carry)],
        vec![eqn(
            vec![Atom::Var(index), i32_literal(1)],
            vec![next_index],
            "add",
        )],
    );
    let (_, matched) = pattern_match_scan_to_fori_loop(&provider, &body, 0, 2).unwrap();
    assert!(!matched);

    // No carry means no loop index (a single const input, no outputs).
    let konst = Var::new(aval(DType::Float32));
    let body = jaxpr(
        Vec::new(),
        vec![konst],
        Vec::new(),
        Vec::new(),
    );
    let (_, matched) = pattern_match_scan_to_fori_loop(&provider, &body, 1, 0).unwrap();
    assert!(!matched);

    // Extensive outputs/inputs are rejected with the source messages.
    let carry = Var::new(aval(DType::Float32));
    let body = jaxpr(
        Vec::new(),
        vec![carry.clone()],
        vec![Atom::Var(carry.clone()), Atom::Var(carry.clone()), Atom::Var(carry.clone())],
        Vec::new(),
    );
    let error = pattern_match_scan_to_fori_loop(&provider, &body, 0, 2).unwrap_err();
    assert!(error.to_string().contains("1 extensive output(s) is not supported."));
    let a = Var::new(aval(DType::Float32));
    let b = Var::new(aval(DType::Float32));
    let c = Var::new(aval(DType::Float32));
    let body = jaxpr(
        Vec::new(),
        vec![a.clone(), b.clone(), c],
        vec![Atom::Var(a), Atom::Var(b)],
        Vec::new(),
    );
    let error = pattern_match_scan_to_fori_loop(&provider, &body, 0, 2).unwrap_err();
    assert!(error
        .to_string()
        .contains("1 extensive argument(s) is not supported. Found 0 consts and 2 carry arguments."));
}

#[test]
fn while_pattern_rewrites_counted_loops() {
    let provider = EmptyCtxProvider;
    // cond: i < n
    let i = Var::new(aval(DType::Int32));
    let n = Var::new(aval(DType::Int32));
    let pred = Var::new(aval(DType::Bool));
    let cond = jaxpr(
        Vec::new(),
        vec![i.clone(), n.clone()],
        vec![Atom::Var(pred.clone())],
        vec![eqn(
            vec![Atom::Var(i.clone()), Atom::Var(n.clone())],
            vec![pred],
            "lt",
        )],
    );
    // body: (i, n, carry) -> (i + 1, n, carry)
    let carry = Var::new(aval(DType::Float32));
    let next_i = Var::new(aval(DType::Int32));
    let carry_out = Var::new(aval(DType::Float32));
    let body = jaxpr(
        Vec::new(),
        vec![i.clone(), n.clone(), carry.clone()],
        vec![
            Atom::Var(next_i.clone()),
            Atom::Var(n.clone()),
            Atom::Var(carry_out.clone()),
        ],
        vec![
            eqn(vec![Atom::Var(i), i32_literal(1)], vec![next_i], "add"),
            eqn(
                vec![Atom::Var(carry)],
                vec![carry_out],
                "copy",
            ),
        ],
    );
    let (rewritten, failure) =
        pattern_match_while_to_fori_loop(&provider, &cond, 0, &body, 0).unwrap();
    let rewritten = rewritten.expect("counted loop should match");
    assert!(failure.is_none());
    assert_eq!(rewritten.invars().read().expect("jaxpr lock").len(), 2);
    assert_eq!(rewritten.outvars().read().expect("jaxpr lock").len(), 1);
    assert_eq!(rewritten.eqns().read().expect("jaxpr lock").len(), 1);
}

#[test]
fn while_pattern_reports_the_source_failure_reasons() {
    let provider = EmptyCtxProvider;
    let i = Var::new(aval(DType::Int32));
    let n = Var::new(aval(DType::Int32));
    let pred = Var::new(aval(DType::Bool));
    let cond = jaxpr(
        Vec::new(),
        vec![i.clone(), n.clone()],
        vec![Atom::Var(pred.clone())],
        vec![eqn(
            vec![Atom::Var(i.clone()), Atom::Var(n.clone())],
            vec![pred],
            "lt",
        )],
    );
    let carry = Var::new(aval(DType::Float32));
    // Upper bound changes: outvars[1] is a different variable.
    let other_n = Var::new(aval(DType::Int32));
    let next_i = Var::new(aval(DType::Int32));
    let body = jaxpr(
        Vec::new(),
        vec![i.clone(), n.clone(), carry.clone()],
        vec![Atom::Var(next_i.clone()), Atom::Var(other_n)],
        vec![eqn(vec![Atom::Var(i.clone()), i32_literal(1)], vec![next_i], "add")],
    );
    let (rewritten, failure) =
        pattern_match_while_to_fori_loop(&provider, &cond, 0, &body, 0).unwrap();
    assert!(rewritten.is_none());
    assert_eq!(failure.as_deref(), Some("Loop upper bound is not constant."));

    // Body does not increment the index.
    let body = jaxpr(
        Vec::new(),
        vec![i.clone(), n.clone(), carry.clone()],
        vec![Atom::Var(i.clone()), Atom::Var(n.clone())],
        vec![eqn(vec![Atom::Var(carry)], vec![i.clone()], "copy")],
    );
    let (rewritten, failure) =
        pattern_match_while_to_fori_loop(&provider, &cond, 0, &body, 0).unwrap();
    assert!(rewritten.is_none());
    assert_eq!(
        failure.as_deref(),
        Some("Loop index not incremented in body.")
    );

    // Conditional jaxpr with consts.
    let (rewritten, failure) =
        pattern_match_while_to_fori_loop(&provider, &cond, 1, &body, 0).unwrap();
    assert!(rewritten.is_none());
    assert_eq!(
        failure.as_deref(),
        Some("Conditional jaxpr can't contain consts.")
    );

    // Non-`lt` condition.
    let pred2 = Var::new(aval(DType::Bool));
    let cond_gt = jaxpr(
        Vec::new(),
        vec![i.clone(), n.clone()],
        vec![Atom::Var(pred2.clone())],
        vec![eqn(
            vec![Atom::Var(i), Atom::Var(n)],
            vec![pred2],
            "gt",
        )],
    );
    let (rewritten, failure) =
        pattern_match_while_to_fori_loop(&provider, &cond_gt, 0, &body, 0).unwrap();
    assert!(rewritten.is_none());
    assert_eq!(
        failure.as_deref(),
        Some("Non-trivial conditional jaxprs not supported.")
    );

    // Fewer than two carry args in the condition.
    let single = Var::new(aval(DType::Int32));
    let pred3 = Var::new(aval(DType::Bool));
    let cond_single = jaxpr(
        Vec::new(),
        vec![single.clone()],
        vec![Atom::Var(pred3.clone())],
        Vec::new(),
    );
    let (rewritten, failure) =
        pattern_match_while_to_fori_loop(&provider, &cond_single, 0, &body, 0).unwrap();
    assert!(rewritten.is_none());
    assert_eq!(
        failure.as_deref(),
        Some("Conditional jaxpr have only two carry args.")
    );
}

#[test]
fn select_helper_and_i32_data_guard_compile() {
    // Keep the helper imports exercised independently of the tree shape.
    assert_eq!(i32_data(&(Arc::new(NdArrayValue::from_vec_i32(vec![1])) as CoreIrValue)), vec![1]);
}

#[test]
fn lowering_helpers_dispatch_by_dtype() {
    use jax::_src::pallas::utils::{erf_inv_lowering_helper, sign_lowering_helper};

    let ints = Arc::new(NdArrayValue::from_vec_i32(vec![-2, 0, 3])) as CoreIrValue;
    let out = sign_lowering_helper(&ints).unwrap();
    let NdArrayStorage::I32(values) = (&*out as &dyn std::any::Any)
        .downcast_ref::<NdArrayValue>()
        .expect("host array")
        .storage()
    else {
        panic!("expected i32 storage");
    };
    assert_eq!(values, &[-1, 0, 1]);

    let uints = Arc::new(NdArrayValue::from_vec_u8(vec![0, 5])) as CoreIrValue;
    let out = sign_lowering_helper(&uints).unwrap();
    let NdArrayStorage::U8(values) = (&*out as &dyn std::any::Any)
        .downcast_ref::<NdArrayValue>()
        .expect("host array")
        .storage()
    else {
        panic!("expected u8 storage");
    };
    assert_eq!(values, &[0, 1]);

    let floats = Arc::new(NdArrayValue::from_vec_f32(vec![-2.0, -0.0, 3.0, f32::NAN]))
        as CoreIrValue;
    let out = sign_lowering_helper(&floats).unwrap();
    let NdArrayStorage::F32(values) = (&*out as &dyn std::any::Any)
        .downcast_ref::<NdArrayValue>()
        .expect("host array")
        .storage()
    else {
        panic!("expected f32 storage");
    };
    assert_eq!(&values[..3], &[-1.0, 0.0, 1.0]);
    assert!(values[3].is_nan());

    assert!(erf_inv_lowering_helper(DType::Float32, 0.5).is_ok());
    assert!(erf_inv_lowering_helper(DType::Float64, 0.5).is_ok());
    let error = erf_inv_lowering_helper(DType::Int32, 0.5).unwrap_err();
    assert!(error
        .to_string()
        .contains("erf_inv_lowering_helper not implemented for int32"));
}
