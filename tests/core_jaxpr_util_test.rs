use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};

use indexmap::IndexMap;
use jax::_src::core::{
    AbstractValue, AbstractValueRef, Atom, CoreIrError, CoreIrValue, Jaxpr,
    JaxprConstructionRuntime, JaxprEqn, JaxprEqnReplacement, JaxprParams, Literal,
    PrimitiveProvider, SourceError, SourceErrorClass, Var, clean_up_dead_vars, last_used,
};
use jax::_src::effects::Effects;
use jax::_src::linear_util::{DebugInfo, ResultPaths};

struct Aval;

impl AbstractValue for Aval {
    fn source_repr(&self) -> Result<String, SourceError> {
        Ok("aval".to_owned())
    }
}

struct FailingAval;

impl AbstractValue for FailingAval {
    fn source_repr(&self) -> Result<String, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "aval repr failed",
        ))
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

fn failing_var() -> Var {
    Var::new(FailingAval)
}

fn value(value: i32) -> CoreIrValue {
    Arc::new(value)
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
fn jaxpr_eqn_params_preserve_owned_indexmap_order() {
    let mut params = IndexMap::new();
    params.insert("zeta".to_owned(), value(1));
    params.insert("alpha".to_owned(), value(2));
    params.insert("middle".to_owned(), value(3));
    let equation = JaxprEqn::new(
        Vec::new(),
        Vec::new(),
        jax::_src::core::PrimitiveRef::new(Primitive),
        params,
        Effects::new(),
        Arc::new("source-info"),
        Arc::new("context"),
    );
    let keys = equation
        .params()
        .read()
        .unwrap()
        .keys()
        .cloned()
        .collect::<Vec<_>>();
    assert_eq!(keys, ["zeta", "alpha", "middle"]);
}

#[test]
fn jaxpr_eqn_params_shared_constructor_and_replacement_retain_identity() {
    let mut initial = IndexMap::new();
    initial.insert("first".to_owned(), value(1));
    let shared: JaxprParams = Arc::new(RwLock::new(initial));
    let equation = JaxprEqn::new(
        Vec::new(),
        Vec::new(),
        jax::_src::core::PrimitiveRef::new(Primitive),
        Arc::clone(&shared),
        Effects::new(),
        Arc::new("source-info"),
        Arc::new("context"),
    );
    assert!(Arc::ptr_eq(&shared, &equation.params()));
    shared
        .write()
        .unwrap()
        .insert("external".to_owned(), value(2));
    assert!(equation.params().read().unwrap().contains_key("external"));

    let replacement_params: JaxprParams = Arc::new(RwLock::new(IndexMap::new()));
    replacement_params
        .write()
        .unwrap()
        .insert("replacement".to_owned(), value(3));
    let replaced = equation.replace(JaxprEqnReplacement {
        params: Some(Arc::clone(&replacement_params)),
        ..JaxprEqnReplacement::default()
    });
    assert!(Arc::ptr_eq(&replacement_params, &replaced.params()));
    replacement_params
        .write()
        .unwrap()
        .insert("after_replace".to_owned(), value(4));
    assert!(
        replaced
            .params()
            .read()
            .unwrap()
            .contains_key("after_replace")
    );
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

#[test]
fn clean_up_removes_each_duplicate_nonliteral_once_and_keeps_surviving_order() {
    let first = var();
    let removed = var();
    let last = var();
    let equation = eqn(
        vec![
            Atom::Var(removed.clone()),
            Atom::Literal(Literal::new(Arc::new(3_i32), AbstractValueRef::new(Aval))),
            Atom::Var(removed.clone()),
        ],
        vec![var()],
    );
    let mut env = IndexMap::new();
    env.insert(first.clone(), "first");
    env.insert(removed.clone(), "removed");
    env.insert(last.clone(), "last");
    let mut last_used_map = IndexMap::new();
    last_used_map.insert(removed.clone(), Some(equation.clone()));

    clean_up_dead_vars(&equation, &mut env, &last_used_map).unwrap();
    assert_eq!(env.keys().collect::<Vec<_>>(), vec![&first, &last]);
}

#[test]
fn clean_up_retains_literals_none_and_nonmatching_equation_entries() {
    let retained_none = var();
    let retained_other = var();
    let equation = eqn(
        vec![
            Atom::Var(retained_none.clone()),
            Atom::Literal(Literal::new(Arc::new(4_i32), AbstractValueRef::new(Aval))),
            Atom::Var(retained_other.clone()),
        ],
        vec![var()],
    );
    let other_equation = eqn(Vec::new(), Vec::new());
    let mut env = IndexMap::new();
    env.insert(retained_none.clone(), 1_i32);
    env.insert(retained_other.clone(), 2_i32);
    let mut last_used_map = IndexMap::new();
    last_used_map.insert(retained_none.clone(), None);
    last_used_map.insert(retained_other.clone(), Some(other_equation));

    clean_up_dead_vars(&equation, &mut env, &last_used_map).unwrap();
    assert_eq!(
        env.keys().collect::<Vec<_>>(),
        vec![&retained_none, &retained_other]
    );
}

fn assert_key_error(
    result: Result<(), CoreIrError>,
    expected_key: &Var,
    expected_message: Option<&str>,
) {
    let error = result.unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::KeyError));
    let CoreIrError::KeyError { key } = &error else {
        panic!("expected CoreIrError::KeyError")
    };
    assert!(key.same_identity(expected_key));
    assert_eq!(format!("{error}"), "KeyError");
    if let Some(message) = expected_message {
        assert_eq!(error.try_source_message().unwrap(), message);
    }
}

#[test]
fn clean_up_missing_last_used_key_preserves_var_payload_without_formatting() {
    let missing = var();
    let equation = eqn(vec![Atom::Var(missing.clone())], vec![var()]);
    let mut env = IndexMap::new();
    env.insert(missing.clone(), 1_u8);
    assert_key_error(
        clean_up_dead_vars(&equation, &mut env, &IndexMap::new()),
        &missing,
        Some(&missing.try_repr().unwrap()),
    );
    assert!(env.contains_key(&missing));
}

#[test]
fn clean_up_missing_environment_key_preserves_var_payload() {
    let missing = var();
    let equation = eqn(vec![Atom::Var(missing.clone())], vec![var()]);
    let mut last_used_map = IndexMap::new();
    last_used_map.insert(missing.clone(), Some(equation.clone()));
    let mut env: IndexMap<Var, u8> = IndexMap::new();
    assert_key_error(
        clean_up_dead_vars(&equation, &mut env, &last_used_map),
        &missing,
        Some(&missing.try_repr().unwrap()),
    );
}

#[test]
fn clean_up_key_diagnostic_preserves_fallible_var_repr_error() {
    let missing = failing_var();
    let equation = eqn(vec![Atom::Var(missing.clone())], vec![var()]);
    let mut env = IndexMap::new();
    env.insert(missing.clone(), 1_u8);
    let error = clean_up_dead_vars(&equation, &mut env, &IndexMap::new()).unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::KeyError));
    assert_eq!(
        error.try_source_message().unwrap_err().class,
        SourceErrorClass::ProviderError
    );
    assert!(env.contains_key(&missing));
}

struct DropProbe {
    lock: Arc<RwLock<Vec<Atom>>>,
    dropped: Arc<AtomicBool>,
}

impl Drop for DropProbe {
    fn drop(&mut self) {
        let _guard = self.lock.write().expect("equation lock poisoned");
        self.dropped.store(true, Ordering::SeqCst);
    }
}

#[test]
fn clean_up_releases_equation_input_lock_before_dropping_environment_value() {
    let removed = var();
    let equation = eqn(vec![Atom::Var(removed.clone())], vec![var()]);
    let lock = equation.invars();
    let dropped = Arc::new(AtomicBool::new(false));
    let mut env = IndexMap::new();
    env.insert(
        removed.clone(),
        DropProbe {
            lock,
            dropped: Arc::clone(&dropped),
        },
    );
    let mut last_used_map = IndexMap::new();
    last_used_map.insert(removed, Some(equation.clone()));

    clean_up_dead_vars(&equation, &mut env, &last_used_map).unwrap();
    assert!(dropped.load(Ordering::SeqCst));
}

#[test]
fn clean_up_macro_evaluates_equation_expression_once() {
    let removed = var();
    let equation = eqn(vec![Atom::Var(removed.clone())], vec![var()]);
    let mut env = IndexMap::new();
    env.insert(removed.clone(), 1_u8);
    let mut last_used_map = IndexMap::new();
    last_used_map.insert(removed, Some(equation.clone()));
    let calls = Cell::new(0_u8);
    jax::macros::_src::core::clean_up_dead_vars!(
        {
            calls.set(calls.get() + 1);
            &equation
        },
        &mut env,
        &last_used_map,
    )
    .unwrap();
    assert_eq!(calls.get(), 1);
    assert!(env.is_empty());
}
