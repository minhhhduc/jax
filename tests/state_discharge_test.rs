//! Structural state-discharge scaffolding (`jax/_src/state/discharge.py`).

use std::sync::{Arc, RwLock};

use num_bigint::BigInt;

use jax::_src::core::{
    AbstractValueRef, CoreIrValue, JaxprParams, MemorySpace, Primitive, ShapedArray, Var,
};
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::HostValueProvider;
use jax::_src::state::discharge::{
    DischargeContext, DischargeSelection, Environment, constrain, discharged_aval,
    get_discharge_rule, is_neutral_memory_space, plan_discharge, register_discharge_rule,
    register_neutral_memory_space, unconstrain,
};
use jax::_src::state::primitives::{
    broadcast_to, create_linear_p, with_memory_space_constraint, with_memory_space_constraint_p,
};
use jax::_src::state::types::AbstractRef;

fn shaped() -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(
        vec![BigInt::from(4)],
        DType::Float32,
        false,
    ))
}

#[test]
fn environment_binds_values_by_variable_identity() {
    let mut env = Environment::new();
    let var = Var::new(shaped());
    let value: CoreIrValue = Arc::new(3.5_f32);
    env.write(&var, Arc::clone(&value));
    assert!(Arc::ptr_eq(env.read(&var).unwrap(), &value));
    let other = Var::new(shaped());
    assert!(env.read(&other).is_none());
}

#[test]
fn discharged_aval_replaces_refs_with_inner_values() {
    let inner = shaped();
    let plain = discharged_aval(&inner, true, false);
    assert_eq!(
        plain.comparison().unwrap().shape,
        inner.comparison().unwrap().shape
    );

    let host_ref = AbstractValueRef::new(
        AbstractRef::new(inner.clone(), Some(MemorySpace::Host), None).unwrap(),
    );
    let discharged = discharged_aval(&host_ref, true, false);
    assert_eq!(
        discharged.comparison().unwrap().shape,
        inner.comparison().unwrap().shape
    );
    assert_eq!(
        discharged.comparison().unwrap().memory_space,
        MemorySpace::Host
    );

    let stripped = discharged_aval(&host_ref, true, true);
    assert_eq!(
        stripped.comparison().unwrap().memory_space,
        MemorySpace::Device
    );

    // `discharge=false` keeps the Ref aval.
    let kept = discharged_aval(&host_ref, false, true);
    assert!(kept.ref_parts().is_some());
}

#[test]
fn discharge_plan_normalizes_selection_and_memory_space() {
    let inner = shaped();
    let host_ref = AbstractValueRef::new(
        AbstractRef::new(inner.clone(), Some(MemorySpace::Host), None).unwrap(),
    );
    let in_avals = [host_ref.clone(), inner.clone()];

    let default = plan_discharge(&in_avals, None, true, false).unwrap();
    assert_eq!(default.options().should_discharge, vec![true, true]);
    assert_eq!(default.options().lower, true);
    assert_eq!(
        default.discharged_avals()[0]
            .comparison()
            .unwrap()
            .memory_space,
        MemorySpace::Host
    );

    let selected = [false, true];
    let stripped = plan_discharge(
        &in_avals,
        Some(DischargeSelection::PerInput(&selected)),
        false,
        true,
    )
    .unwrap();
    assert_eq!(stripped.options().should_discharge, selected);
    assert!(stripped.discharged_avals()[0].ref_parts().is_some());
    assert_eq!(
        stripped.discharged_avals()[1]
            .comparison()
            .unwrap()
            .memory_space,
        MemorySpace::Device
    );

    let all_kept =
        plan_discharge(&in_avals, Some(DischargeSelection::All(false)), true, true).unwrap();
    assert!(all_kept.discharged_avals()[0].ref_parts().is_some());
    assert!(
        plan_discharge(
            &in_avals,
            Some(DischargeSelection::PerInput(&[true])),
            true,
            false,
        )
        .is_err()
    );
}

#[test]
fn environment_reads_literals_and_reports_missing_vars() {
    let env = Environment::new();
    let literal = jax::_src::core::Literal::new(Arc::new(7_i32), shaped());
    assert_eq!(
        *env.read_atom(&jax::_src::core::Atom::Literal(literal))
            .unwrap()
            .downcast_ref::<i32>()
            .unwrap(),
        7
    );
    let missing = env.read_atom(&jax::_src::core::Atom::Var(Var::new(shaped())));
    assert!(matches!(
        missing,
        Err(jax::_src::core::CoreIrError::KeyError { .. })
    ));
}

#[test]
fn state_module_reexports_source_init_symbols() {
    let reference =
        jax::_src::state::shaped_array_ref(vec![BigInt::from(2)], DType::Float32, false).unwrap();
    assert_eq!(
        reference.inner_aval().comparison().unwrap().shape,
        vec![BigInt::from(2)]
    );
}

#[test]
fn neutral_memory_spaces_and_rule_registry() {
    assert!(is_neutral_memory_space(None));
    assert!(is_neutral_memory_space(Some(MemorySpace::Device)));
    assert!(is_neutral_memory_space(Some(MemorySpace::Any)));
    assert!(!is_neutral_memory_space(Some(MemorySpace::Host)));
    register_neutral_memory_space(MemorySpace::Host);
    assert!(is_neutral_memory_space(Some(MemorySpace::Host)));

    let prim = Primitive::new("discharge_probe");
    register_discharge_rule(
        &prim,
        Arc::new(|_ctx: &DischargeContext, args, _params| {
            Ok((vec![Some(Arc::clone(&args[0]))], vec![Arc::clone(&args[0])]))
        }),
    );
    let rule = get_discharge_rule(&jax::_src::core::PrimitiveRef::from(&prim)).unwrap();
    let x: CoreIrValue = Arc::new(1.0_f32);
    let ctx = DischargeContext {
        in_avals: vec![shaped()],
        out_avals: vec![shaped()],
        should_discharge: vec![true],
        strip_memory_space: false,
    };
    let params: JaxprParams = Arc::new(RwLock::new(Default::default()));
    let (invals, outvals) = rule(&ctx, std::slice::from_ref(&x), &params).unwrap();
    assert_eq!(invals.len(), 1);
    assert_eq!(outvals.len(), 1);
    assert!(Arc::ptr_eq(invals[0].as_ref().unwrap(), &x));
}

#[test]
fn memory_space_constraint_and_broadcast_primitives() {
    let mut map = indexmap::IndexMap::new();
    map.insert(
        "memory_space".to_owned(),
        Arc::new(MemorySpace::Host) as CoreIrValue,
    );
    let params = Arc::new(RwLock::new(map));
    let aval = shaped();
    let out = with_memory_space_constraint_p()
        .as_primitive()
        .unwrap()
        .abstract_eval(&[Arc::new(aval) as CoreIrValue], &params)
        .unwrap();
    let pair = out.downcast_ref::<jax::_src::core::JaxprTuple>().unwrap();
    let items = pair.items().to_vec();
    let constrained = items[0].downcast_ref::<AbstractValueRef>().unwrap();
    assert_eq!(
        constrained.comparison().unwrap().memory_space,
        MemorySpace::Host
    );

    let input: CoreIrValue = Arc::new(jax::_src::ndarray_host::NdArrayValue::from_vec_f32(vec![
        1.0, 2.0, 3.0,
    ]));
    let same = with_memory_space_constraint(&input, MemorySpace::Host).unwrap();
    let host = same
        .downcast_ref::<jax::_src::ndarray_host::NdArrayValue>()
        .unwrap();
    assert_eq!(host.shape(), &[3]);

    let broadcast = broadcast_to(
        &input,
        &[num_bigint::BigInt::from(2), num_bigint::BigInt::from(3)],
    )
    .unwrap();
    let host = broadcast
        .downcast_ref::<jax::_src::ndarray_host::NdArrayValue>()
        .unwrap();
    assert_eq!(host.shape(), &[2, 3]);
    match host.storage() {
        jax::_src::ndarray_host::NdArrayStorage::F32(values) => {
            assert_eq!(values, &vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
        }
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

#[test]
fn create_linear_abstract_eval_requires_shaped_types() {
    let mut map = indexmap::IndexMap::new();
    map.insert("ty".to_owned(), Arc::new(shaped()) as CoreIrValue);
    map.insert(
        "memory_space".to_owned(),
        Arc::new(MemorySpace::Device) as CoreIrValue,
    );
    let params = Arc::new(RwLock::new(map));
    let out = create_linear_p()
        .as_primitive()
        .unwrap()
        .abstract_eval(&[], &params)
        .unwrap();
    let pair = out.downcast_ref::<jax::_src::core::JaxprTuple>().unwrap();
    let items = pair.items().to_vec();
    let lin = items[0]
        .downcast_ref::<jax::_src::state::types::AbstractLinVal>()
        .unwrap();
    assert_eq!(lin.memory_space(), Some(MemorySpace::Device));
}

#[test]
fn unconstrain_and_constrain_follow_neutrality_rules() {
    let provider = HostValueProvider;
    let x: CoreIrValue = Arc::new(jax::_src::ndarray_host::NdArrayValue::from_vec_f32(vec![
        1.0, 2.0,
    ]));

    // Neutral memory spaces short-circuit without rebinding.
    let neutral = unconstrain(&x, None, false, &[], &provider).unwrap();
    assert!(Arc::ptr_eq(&neutral, &x));
    let stripped = constrain(&x, Some(MemorySpace::Host), true, &[], &provider).unwrap();
    assert!(Arc::ptr_eq(&stripped, &x));
    let neutral_host = constrain(&x, Some(MemorySpace::Device), false, &[], &provider).unwrap();
    assert!(Arc::ptr_eq(&neutral_host, &x));

    // A non-neutral constraint goes through with_memory_space_constraint and
    // preserves the value.
    let constrained = constrain(&x, Some(MemorySpace::Host), false, &[], &provider).unwrap();
    let host = constrained
        .downcast_ref::<jax::_src::ndarray_host::NdArrayValue>()
        .unwrap();
    match host.storage() {
        jax::_src::ndarray_host::NdArrayStorage::F32(values) => assert_eq!(values, &vec![1.0, 2.0]),
        other => panic!("expected f32 storage, got {other:?}"),
    }
    let unconstrained = unconstrain(&x, Some(MemorySpace::Host), false, &[], &provider).unwrap();
    assert_eq!(
        unconstrained
            .downcast_ref::<jax::_src::ndarray_host::NdArrayValue>()
            .unwrap()
            .shape(),
        &[2]
    );

    // The additional neutral list also short-circuits.
    let neutral_list = unconstrain(
        &x,
        Some(MemorySpace::Host),
        false,
        &[MemorySpace::Host],
        &provider,
    )
    .unwrap();
    assert!(Arc::ptr_eq(&neutral_list, &x));
}
