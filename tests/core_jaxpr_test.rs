use std::collections::BTreeMap;
use std::error::Error;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqn,
    JaxprEqnReplacement, JaxprError, JaxprField, JaxprReplacement, Literal, PrimitiveProvider,
    SourceError, Var,
};
use jax::_src::effects::Effects;
use jax::_src::linear_util::{DebugInfo, ResultPaths};

#[derive(Default)]
struct Runtime {
    checks: bool,
    reads: AtomicUsize,
}

impl JaxprConstructionRuntime for Runtime {
    fn enable_checks(&self) -> bool {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.checks
    }
}

struct Aval;

impl jax::_src::core::AbstractValue for Aval {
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

fn debug(names: &[&str], result_count: usize) -> DebugInfo {
    DebugInfo::new(
        "test",
        "test at file.py:1",
        Some(names.iter().map(|name| (*name).to_owned()).collect()),
        ResultPaths::known((0..result_count).map(|index| format!("result{index}"))),
    )
}

fn var() -> Var {
    Var::new(Aval)
}

fn base_jaxpr(runtime: &Runtime, attached_consts: bool) -> Jaxpr {
    let constvar = var();
    let invar = var();
    Jaxpr::new_normal(
        runtime,
        vec![constvar.clone()],
        vec![invar.clone()],
        vec![Atom::Var(invar)],
        Vec::new(),
        Effects::new(),
        Some(debug(&["input"], 1)),
        false,
        attached_consts.then(|| vec![Arc::new(11_i32) as CoreIrValue]),
    )
    .unwrap()
}

#[test]
fn normal_properties_match_source_container_aliasing_and_debug_order() {
    let runtime = Runtime {
        checks: true,
        ..Runtime::default()
    };
    let jaxpr = base_jaxpr(&runtime, false);
    assert_eq!(runtime.reads.load(Ordering::SeqCst), 2);
    assert_eq!(jaxpr.all_invars().read().unwrap().len(), 2);
    assert_eq!(jaxpr.constvars().read().unwrap().len(), 0);
    assert_eq!(jaxpr.invars().read().unwrap().len(), 2);
    assert!(Arc::ptr_eq(&jaxpr.all_invars(), &jaxpr.invars()));
    assert_eq!(
        jaxpr.debug_info().arg_names().unwrap().as_ref(),
        &[String::new(), "input".to_owned()]
    );

    let sliced = jaxpr.constvars();
    sliced.write().unwrap().push(var());
    assert_eq!(jaxpr.all_invars().read().unwrap().len(), 2);

    let attached = base_jaxpr(&runtime, true);
    assert_eq!(attached.num_consts(), 1);
    assert_eq!(attached.invars().read().unwrap().len(), 1);
    assert!(!Arc::ptr_eq(&attached.all_invars(), &attached.invars()));
}

#[test]
fn normal_constructor_resolves_result_paths_before_the_two_check_reads() {
    let runtime = Runtime {
        checks: true,
        ..Runtime::default()
    };
    let resolved = Arc::new(AtomicUsize::new(0));
    let result_paths = Arc::clone(&resolved);
    let info = DebugInfo::new(
        "test",
        "test at file.py:1",
        Some(vec!["input".to_owned()]),
        ResultPaths::callable(move || {
            result_paths.fetch_add(1, Ordering::SeqCst);
            Ok(vec!["result0".to_owned()])
        }),
    );
    let invar = var();
    let jaxpr = Jaxpr::new_normal(
        &runtime,
        Vec::new(),
        vec![invar.clone()],
        vec![Atom::Var(invar)],
        Vec::new(),
        Effects::new(),
        Some(info),
        false,
        None,
    )
    .unwrap();
    assert_eq!(resolved.load(Ordering::SeqCst), 1);
    assert_eq!(runtime.reads.load(Ordering::SeqCst), 2);
    assert_eq!(
        jaxpr.debug_info().result_paths().as_slice().unwrap(),
        ["result0"]
    );
}

#[test]
fn legacy_and_with_consts_share_structure_but_copy_constants() {
    let runtime = Runtime::default();
    let base = base_jaxpr(&runtime, true);
    let legacy = Jaxpr::from_legacy(&base, vec![Arc::new(22_i32)]).unwrap();
    assert!(Arc::ptr_eq(&base.all_invars(), &legacy.all_invars()));
    assert!(Arc::ptr_eq(&base.outvars(), &legacy.outvars()));
    assert!(Arc::ptr_eq(&base.eqns(), &legacy.eqns()));
    assert!(Arc::ptr_eq(&base.effects(), &legacy.effects()));
    assert!(!Arc::ptr_eq(&base.consts(), &legacy.consts()));
    assert_eq!(
        legacy.debug_info().arg_names().unwrap().as_ref(),
        &["input".to_owned()]
    );

    let same = base.with_consts(vec![Arc::new(33_i32)]).unwrap();
    assert!(Arc::ptr_eq(&base.all_invars(), &same.all_invars()));
    assert!(Arc::ptr_eq(&base.debug_info(), &same.debug_info()));
    assert!(!Arc::ptr_eq(&base.consts(), &same.consts()));

    let unclamped = base_jaxpr(&runtime, false);
    let fully_const =
        Jaxpr::from_legacy(&unclamped, vec![Arc::new(1_i32), Arc::new(2_i32)]).unwrap();
    assert_eq!(fully_const.debug_info().arg_names().unwrap().len(), 0);
}

#[test]
fn normal_replace_freshens_lists_but_shares_unchanged_effects_and_debug() {
    let runtime = Runtime::default();
    let base = base_jaxpr(&runtime, true);
    let replaced = base.replace(&runtime, JaxprReplacement::default()).unwrap();
    assert!(!Arc::ptr_eq(&base.all_invars(), &replaced.all_invars()));
    assert!(!Arc::ptr_eq(&base.outvars(), &replaced.outvars()));
    assert!(!Arc::ptr_eq(&base.eqns(), &replaced.eqns()));
    assert!(Arc::ptr_eq(&base.effects(), &replaced.effects()));
    assert!(Arc::ptr_eq(&base.debug_info(), &replaced.debug_info()));

    let equal_invars = base.invars().read().unwrap().clone();
    let replacement = JaxprReplacement {
        invars: Some(Some(equal_invars)),
        ..JaxprReplacement::default()
    };
    let same_names = base.replace(&runtime, replacement).unwrap();
    assert!(Arc::ptr_eq(&base.debug_info(), &same_names.debug_info()));

    let changed = JaxprReplacement {
        invars: Some(Some(vec![var()])),
        ..JaxprReplacement::default()
    };
    let unknown_names = base.replace(&runtime, changed).unwrap();
    assert!(unknown_names.debug_info().arg_names().is_none());
}

#[test]
fn map_and_named_replace_preserve_source_order_and_unknown_boundaries() {
    let runtime = Runtime::default();
    let base = base_jaxpr(&runtime, true);
    let mapped = base.map_jaxpr(|jaxpr| Ok(jaxpr.clone())).unwrap();
    assert!(Arc::ptr_eq(&base.all_invars(), &mapped.all_invars()));
    assert!(!Arc::ptr_eq(&base.consts(), &mapped.consts()));

    let mut normal_fields = BTreeMap::new();
    normal_fields.insert("unknown".to_owned(), JaxprField::IsHigh(true));
    let error = base.replace_named(&runtime, normal_fields).unwrap_err();
    assert!(matches!(error, JaxprError::ValueError { .. }));

    let mut legacy_fields = BTreeMap::new();
    legacy_fields.insert("jaxpr".to_owned(), JaxprField::Jaxpr(None));
    legacy_fields.insert("unknown".to_owned(), JaxprField::IsHigh(true));
    let error = base.replace_named(&runtime, legacy_fields).unwrap_err();
    assert!(matches!(error, JaxprError::ValueError { .. }));
}

#[test]
fn replacement_normalizes_explicit_none_consts() {
    let runtime = Runtime::default();
    let base = base_jaxpr(&runtime, true);

    let typed = base
        .replace(
            &runtime,
            JaxprReplacement {
                consts: Some(None),
                ..JaxprReplacement::default()
            },
        )
        .unwrap();
    assert_eq!(typed.num_consts(), 0);

    let mut fields = BTreeMap::new();
    fields.insert("consts".to_owned(), JaxprField::Consts(None));
    let named = base.replace_named(&runtime, fields).unwrap();
    assert_eq!(named.num_consts(), 0);
}

#[test]
fn enabled_constructor_checks_return_classified_source_errors() {
    let runtime = Runtime {
        checks: true,
        ..Runtime::default()
    };
    let invar = var();
    let arg_mismatch = Jaxpr::new_normal(
        &runtime,
        Vec::new(),
        vec![invar.clone()],
        vec![Atom::Var(invar.clone())],
        Vec::new(),
        Effects::new(),
        Some(DebugInfo::new(
            "test",
            "test at file.py:1",
            Some(Vec::new()),
            ResultPaths::known(["result0"]),
        )),
        false,
        None,
    )
    .unwrap_err();
    assert_eq!(
        arg_mismatch.source_class(),
        Some(jax::_src::core::SourceErrorClass::AssertionError)
    );
    assert!(arg_mismatch.source().is_some());
    assert_eq!(
        arg_mismatch.to_string(),
        "(1, DebugInfo(traced_for='test', func_src_info='test at file.py:1', arg_names=(), result_paths=('result0',)))"
    );

    let result_mismatch = Jaxpr::new_normal(
        &runtime,
        Vec::new(),
        vec![invar.clone()],
        vec![Atom::Var(invar)],
        Vec::new(),
        Effects::new(),
        Some(debug(&["input"], 0)),
        false,
        None,
    )
    .unwrap_err();
    assert_eq!(
        result_mismatch.source_class(),
        Some(jax::_src::core::SourceErrorClass::AssertionError)
    );
    assert_eq!(
        result_mismatch.to_string(),
        "(1, DebugInfo(traced_for='test', func_src_info='test at file.py:1', arg_names=('input',), result_paths=()))"
    );
}

#[test]
fn named_unknowns_preserve_order_and_python_value_repr() {
    let runtime = Runtime::default();
    let base = base_jaxpr(&runtime, false);
    let error = base
        .replace_named(
            &runtime,
            vec![
                ("second".to_owned(), JaxprField::Consts(None)),
                ("first".to_owned(), JaxprField::IsHigh(true)),
            ],
        )
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "Unknown keyword arguments: {'second': None, 'first': True}"
    );
}

#[test]
fn recognized_field_with_wrong_variant_is_not_reported_unknown() {
    let runtime = Runtime::default();
    let base = base_jaxpr(&runtime, false);
    let error = base
        .replace_named(
            &runtime,
            vec![("invars".to_owned(), JaxprField::IsHigh(true))],
        )
        .unwrap_err();
    assert_eq!(
        error.source_class(),
        Some(jax::_src::core::SourceErrorClass::TypeError)
    );
    assert!(!error.to_string().contains("Unknown keyword arguments"));
}

#[test]
fn legacy_unknowns_precede_malformed_known_values() {
    let runtime = Runtime::default();
    let base = base_jaxpr(&runtime, true);
    for known in ["jaxpr", "consts"] {
        let error = base
            .replace_named(
                &runtime,
                vec![
                    ("jaxpr".to_owned(), JaxprField::Jaxpr(None)),
                    (known.to_owned(), JaxprField::IsHigh(true)),
                    ("unknown".to_owned(), JaxprField::IsHigh(true)),
                ],
            )
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "Unknown keyword arguments: {'unknown': True}"
        );
    }
}

#[test]
fn legacy_replacement_keeps_receiver_constants_when_jaxpr_changes() {
    let runtime = Runtime::default();
    let receiver = base_jaxpr(&runtime, true);
    let replacement = receiver
        .with_consts(vec![Arc::new(22_i32) as CoreIrValue, Arc::new(33_i32)])
        .unwrap();

    for explicit_none in [false, true] {
        let mut fields = vec![(
            "jaxpr".to_owned(),
            JaxprField::Jaxpr(Some(replacement.clone())),
        )];
        if explicit_none {
            fields.push(("consts".to_owned(), JaxprField::Consts(None)));
        }
        let result = receiver.replace_named(&runtime, fields).unwrap();
        assert_eq!(result.num_consts(), 1);
        let value = result.consts().read().unwrap()[0]
            .downcast_ref::<i32>()
            .copied();
        assert_eq!(value, Some(11));
    }
}

#[test]
fn ordered_dynamic_entries_use_mapping_last_value_first_position_semantics() {
    let runtime = Runtime::default();
    let base = base_jaxpr(&runtime, false);
    let error = base
        .replace_named(
            &runtime,
            vec![
                ("first".to_owned(), JaxprField::IsHigh(false)),
                ("second".to_owned(), JaxprField::IsHigh(true)),
                ("first".to_owned(), JaxprField::IsHigh(true)),
            ],
        )
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "Unknown keyword arguments: {'first': True, 'second': True}"
    );
}

#[test]
fn opaque_unknown_value_uses_fallible_source_repr_provider() {
    let runtime = Runtime::default();
    let base = base_jaxpr(&runtime, false);
    let error = base
        .replace_named(
            &runtime,
            vec![(
                "opaque".to_owned(),
                JaxprField::with_source_repr(|| {
                    Err(SourceError::with_cause(
                        jax::_src::core::SourceErrorClass::ProviderError,
                        "repr provider failed",
                        std::io::Error::other("opaque source"),
                    ))
                }),
            )],
        )
        .unwrap_err();
    assert_eq!(
        error.source_class(),
        Some(jax::_src::core::SourceErrorClass::ProviderError)
    );
    assert!(std::error::Error::source(&error).is_some());
    assert_eq!(error.to_string(), "repr provider failed");
}

#[test]
fn unknown_key_repr_uses_shared_python_quote_rules() {
    let runtime = Runtime::default();
    let base = base_jaxpr(&runtime, false);
    let error = base
        .replace_named(
            &runtime,
            vec![("odd'key\n".to_owned(), JaxprField::IsHigh(true))],
        )
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "Unknown keyword arguments: {\"odd'key\\n\": True}"
    );
}

#[test]
fn literal_and_equation_replacement_preserve_identity_storage() {
    let literal = Literal::new(Arc::new(1_i128), AbstractValueRef::new(Aval));
    let atom = Atom::Literal(literal.clone());
    assert_eq!(atom, Atom::Literal(literal.clone()));
    assert_ne!(
        atom,
        Atom::Literal(Literal::new(Arc::new(1_i128), AbstractValueRef::new(Aval)))
    );

    let primitive = jax::_src::core::PrimitiveRef::new(Primitive);
    let eqn = JaxprEqn::new(
        vec![atom],
        vec![var()],
        primitive.clone(),
        BTreeMap::new(),
        Effects::new(),
        Arc::new("source-info"),
        Arc::new("context"),
    );
    let replaced = eqn.replace(JaxprEqnReplacement::default());
    assert!(Arc::ptr_eq(&eqn.invars(), &replaced.invars()));
    assert!(Arc::ptr_eq(&eqn.outvars(), &replaced.outvars()));
    assert!(Arc::ptr_eq(&eqn.params(), &replaced.params()));
    assert!(eqn.primitive().same_identity(&replaced.primitive()));
    assert_eq!(primitive.name().unwrap(), "test_primitive");
}
