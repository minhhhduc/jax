use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

use indexmap::IndexMap;
use jax::_src::core::{
    _effect_free_abstract_eval, _generic_effectful_abstract_eval, Effects, GenericEffect,
    JaxprParams, Primitive,
};
use jax::_src::effects::{
    Effect, EffectTypeSet, EffectValue, control_flow_allowed_effects,
    custom_derivatives_allowed_effects, lowerable_effects, no_effects, remat_allowed_effects,
};

fn hash_of<T: Hash>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

fn params() -> JaxprParams {
    let mut values = IndexMap::new();
    values.insert(
        "z".to_owned(),
        Arc::new(1_i32) as jax::_src::core::CoreIrValue,
    );
    values.insert(
        "a".to_owned(),
        Arc::new(2_i32) as jax::_src::core::CoreIrValue,
    );
    Arc::new(std::sync::RwLock::new(values))
}

#[test]
fn effect_free_wrapper_is_lazy_forwards_payload_and_returns_canonical_no_effects() {
    let calls = Arc::new(Mutex::new(Vec::<(Vec<u8>, Vec<String>, usize)>::new()));
    let output = Arc::new("output".to_owned());
    let expected_output = output.clone();
    let calls_for_rule = calls.clone();
    let mut wrapped = _effect_free_abstract_eval(
        move |payload: &Vec<u8>, parameters: &JaxprParams| -> Result<Arc<String>, &'static str> {
            let keys = parameters
                .read()
                .expect("params lock")
                .keys()
                .cloned()
                .collect();
            calls_for_rule.lock().expect("calls lock").push((
                payload.clone(),
                keys,
                Arc::as_ptr(parameters) as usize,
            ));
            Ok(output.clone())
        },
    );

    assert!(calls.lock().expect("calls lock").is_empty());
    let payload = vec![3, 1, 4];
    let parameters = params();
    let (actual, effects) = wrapped(&payload, &parameters).expect("abstract eval");
    assert!(Arc::ptr_eq(&actual, &expected_output));
    assert!(std::ptr::eq(effects, &*no_effects));
    assert_eq!(
        *calls.lock().expect("calls lock"),
        vec![(
            payload,
            vec!["z".to_owned(), "a".to_owned()],
            Arc::as_ptr(&parameters) as usize
        )]
    );

    let second_payload = vec![9, 2];
    let (_, second_effects) = wrapped(&second_payload, &parameters).expect("second abstract eval");
    assert!(std::ptr::eq(second_effects, &*no_effects));
    assert_eq!(calls.lock().expect("calls lock").len(), 2);
}

#[test]
fn effect_free_wrapper_preserves_callback_error_and_calls_once() {
    let calls = Arc::new(Mutex::new(0_usize));
    let calls_for_rule = calls.clone();
    let mut wrapped = _effect_free_abstract_eval(
        move |_payload: &str, _parameters: &JaxprParams| -> Result<(), &'static str> {
            *calls_for_rule.lock().expect("calls lock") += 1;
            Err("provider failure")
        },
    );

    assert!(matches!(
        wrapped("payload", &params()),
        Err("provider failure")
    ));
    assert_eq!(*calls.lock().expect("calls lock"), 1);
}

#[test]
fn generic_wrapper_is_lazy_preserves_output_and_attaches_one_effect() {
    let calls = Arc::new(Mutex::new(0_usize));
    let output = Arc::new(42_u32);
    let expected_output = output.clone();
    let calls_for_rule = calls.clone();
    let primitive = Primitive::new("generic");
    let alias = primitive.clone();
    let mut wrapped = _generic_effectful_abstract_eval(
        move |payload: &[u8], parameters: &JaxprParams| -> Result<Arc<u32>, &'static str> {
            assert_eq!(payload, [5, 8]);
            assert!(Arc::ptr_eq(parameters, &parameters.clone()));
            *calls_for_rule.lock().expect("calls lock") += 1;
            Ok(output.clone())
        },
        primitive,
    );

    assert_eq!(*calls.lock().expect("calls lock"), 0);
    let (actual, effects) = wrapped(&[5, 8], &params()).expect("abstract eval");
    assert!(Arc::ptr_eq(&actual, &expected_output));
    assert_eq!(effects.len(), 1);
    let generic = effects
        .iter()
        .next()
        .and_then(EffectValue::downcast_ref::<GenericEffect>)
        .expect("GenericEffect");
    assert!(generic.primitive().same_identity(&alias));
    assert_eq!(*calls.lock().expect("calls lock"), 1);
}

#[test]
fn generic_wrapper_preserves_callback_error_without_attaching_effect() {
    let calls = Arc::new(Mutex::new(0_usize));
    let calls_for_rule = calls.clone();
    let mut wrapped = _generic_effectful_abstract_eval(
        move |_payload: &str, _parameters: &JaxprParams| -> Result<(), &'static str> {
            *calls_for_rule.lock().expect("calls lock") += 1;
            Err("generic failure")
        },
        Primitive::new("generic-error"),
    );

    assert!(matches!(
        wrapped("payload", &params()),
        Err("generic failure")
    ));
    assert_eq!(*calls.lock().expect("calls lock"), 1);
}

#[test]
fn generic_effect_uses_primitive_identity_not_name_and_deduplicates_effects() {
    let primitive = Primitive::new("same-name");
    let alias = primitive.clone();
    let other = Primitive::new("same-name");
    let first = GenericEffect::new(primitive.clone());
    let same = GenericEffect::new(alias);
    let distinct = GenericEffect::new(other);

    assert_eq!(first, same);
    assert_eq!(hash_of(&first), hash_of(&same));
    assert_ne!(first, distinct);
    assert_ne!(hash_of(&first), hash_of(&distinct));

    let before = hash_of(&first);
    primitive.set_name("renamed");
    assert_eq!(hash_of(&first), before);
    assert!(format!("{first:?}").contains("renamed"));
    assert!(format!("{first}").contains("renamed"));

    let mut effects = Effects::new();
    assert!(effects.insert(first.clone()));
    assert!(!effects.insert(same));
    assert!(effects.insert(distinct));
    assert_eq!(effects.len(), 2);
}

#[test]
fn generic_effect_is_registered_before_constructing_an_effect() {
    fn check_registry(registry: &EffectTypeSet) {
        let probe = GenericEffect::new(Primitive::new("registry-probe"));
        assert!(registry.contains(&probe));
    }

    check_registry(&lowerable_effects);
    check_registry(&control_flow_allowed_effects);
    check_registry(&custom_derivatives_allowed_effects);

    let probe = GenericEffect::new(Primitive::new("remat-probe"));
    assert!(!remat_allowed_effects.contains(&probe));
}

#[test]
fn effect_helpers_and_macros_share_the_same_core_and_evaluate_rules_once() {
    let calls = Arc::new(Mutex::new(0_usize));
    let calls_for_rule = calls.clone();
    let mut wrapped = jax::macros::_src::core::_effect_free_abstract_eval!(
        move |_payload: &u8, _params: &JaxprParams| -> Result<u8, &'static str> {
            *calls_for_rule.lock().expect("calls lock") += 1;
            Ok(7)
        }
    );
    assert_eq!(wrapped(&1, &params()).unwrap().0, 7);
    assert_eq!(*calls.lock().expect("calls lock"), 1);

    let primitive = Primitive::new("macro-generic");
    let mut generic = jax::macros::_src::core::_generic_effectful_abstract_eval!(
        |_payload: &u8, _params: &JaxprParams| -> Result<u8, &'static str> { Ok(9) },
        primitive.clone(),
    );
    let (_, effects) = generic(&1, &params()).unwrap();
    assert_eq!(effects.len(), 1);
    assert!(
        effects
            .iter()
            .next()
            .and_then(EffectValue::downcast_ref::<GenericEffect>)
            .is_some_and(|effect| effect.primitive().same_identity(&primitive))
    );
}

#[allow(dead_code)]
fn _effect_trait_is_object_safe(_: &dyn Effect) {}
