use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;

use jax::_src::core::{
    AbstractValue, AbstractValueRef, Atom, Jaxpr, JaxprConstructionRuntime, JaxprEqn,
    JaxprEqnReplacement, Literal, PrimitiveProvider, SourceError, Var, last_used,
};
use jax::_src::effects::Effects;
use jax::_src::linear_util::{DebugInfo, ResultPaths};

struct Aval;

impl AbstractValue for Aval {
    fn source_repr(&self) -> Result<String, SourceError> {
        Ok("aval".to_owned())
    }
}

struct Primitive;

impl PrimitiveProvider for Primitive {
    fn name(&self) -> Result<String, SourceError> {
        Ok("test_primitive".to_owned())
    }
}

#[derive(Default)]
struct Runtime;

impl JaxprConstructionRuntime for Runtime {
    fn enable_checks(&self) -> bool {
        false
    }
}

fn var() -> Var {
    Var::new(Aval)
}

fn eqn(invars: Vec<Atom>, outvars: Vec<Var>) -> JaxprEqn {
    JaxprEqn::new(
        invars,
        outvars,
        jax::_src::core::PrimitiveRef::new(Primitive),
        BTreeMap::new(),
        Effects::new(),
        Arc::new("source-info"),
        Arc::new("context"),
    )
}

fn jaxpr_with_inputs(inputs: Vec<Var>, outvars: Vec<Atom>, eqns: Vec<JaxprEqn>) -> Jaxpr {
    Jaxpr::new_normal(
        &Runtime,
        Vec::new(),
        inputs,
        outvars,
        eqns,
        Effects::new(),
        Some(DebugInfo::new("test", "test", None, ResultPaths::Unknown)),
        false,
        None,
    )
    .unwrap()
}

fn jaxpr(outvars: Vec<Atom>, eqns: Vec<JaxprEqn>) -> Jaxpr {
    jaxpr_with_inputs(Vec::new(), outvars, eqns)
}

fn key_ids(mapping: &indexmap::IndexMap<Var, Option<JaxprEqn>>) -> Vec<usize> {
    mapping.keys().map(Var::allocation_id).collect()
}

#[test]
fn last_used_preserves_output_seed_order_and_reverse_last_read_order() {
    let output = var();
    let first = var();
    let second = var();
    let third = var();
    let unused_input = var();
    let first_eqn = eqn(
        vec![
            Atom::Var(first.clone()),
            Atom::Literal(Literal::new(Arc::new(1_i32), AbstractValueRef::new(Aval))),
            Atom::Var(second.clone()),
            Atom::Var(first.clone()),
        ],
        vec![var()],
    );
    let second_eqn = eqn(
        vec![
            Atom::Var(third.clone()),
            Atom::Var(first.clone()),
            Atom::Var(output.clone()),
        ],
        vec![var()],
    );
    let third_eqn = eqn(vec![Atom::Var(third.clone())], vec![var()]);
    let jaxpr = jaxpr_with_inputs(
        vec![unused_input.clone()],
        vec![
            Atom::Var(output.clone()),
            Atom::Var(output.clone()),
            Atom::Literal(Literal::new(Arc::new(2_i32), AbstractValueRef::new(Aval))),
        ],
        vec![first_eqn.clone(), second_eqn.clone(), third_eqn.clone()],
    );

    let mapping = last_used(&jaxpr);
    assert_eq!(
        key_ids(&mapping),
        vec![
            output.allocation_id(),
            third.allocation_id(),
            first.allocation_id(),
            second.allocation_id()
        ]
    );
    assert_eq!(mapping.len(), 4);
    assert!(!mapping.contains_key(&unused_input));
    assert!(mapping.get(&output).unwrap().is_none());
    assert!(
        mapping
            .get(&third)
            .unwrap()
            .as_ref()
            .unwrap()
            .is_same(&third_eqn)
    );
    assert!(
        mapping
            .get(&first)
            .unwrap()
            .as_ref()
            .unwrap()
            .is_same(&second_eqn)
    );
    assert!(
        mapping
            .get(&second)
            .unwrap()
            .as_ref()
            .unwrap()
            .is_same(&first_eqn)
    );
}

#[test]
fn jaxpr_eqn_identity_clones_alias_and_replace_is_fresh() {
    let input = var();
    let output = var();
    let equation = eqn(vec![Atom::Var(input.clone())], vec![output.clone()]);
    let cloned = equation.clone();
    let replaced = equation.replace(JaxprEqnReplacement::default());
    let newly_constructed = eqn(vec![Atom::Var(input)], vec![output]);

    assert!(equation.is_same(&cloned));
    assert!(!equation.is_same(&replaced));
    assert!(!equation.is_same(&newly_constructed));
    assert!(Arc::ptr_eq(&equation.invars(), &replaced.invars()));
    assert!(Arc::ptr_eq(&equation.outvars(), &replaced.outvars()));
}

#[test]
fn last_used_macro_evaluates_jaxpr_expression_once() {
    let jaxpr = jaxpr(Vec::new(), Vec::new());
    let calls = Cell::new(0_u8);
    let mapping = jax::macros::_src::core::last_used!({
        calls.set(calls.get() + 1);
        &jaxpr
    });
    assert!(mapping.is_empty());
    assert_eq!(calls.get(), 1);
}
