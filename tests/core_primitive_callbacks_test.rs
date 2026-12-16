use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use indexmap::IndexMap;
use jax::_src::core::{
    CoreIrError, CoreIrValue, JaxprParams, JaxprTuple, Primitive, PrimitiveCallback, SourceError,
    SourceErrorClass,
};
use jax::_src::effects::Effects;

fn params(entries: impl IntoIterator<Item = (&'static str, CoreIrValue)>) -> JaxprParams {
    let values = entries
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value))
        .collect::<IndexMap<_, _>>();
    Arc::new(RwLock::new(values))
}

fn raw(value: impl Send + Sync + 'static) -> CoreIrValue {
    Arc::new(value)
}

fn callback(value: CoreIrValue) -> PrimitiveCallback {
    Arc::new(move |_, _| Ok(Arc::clone(&value)))
}

#[test]
fn registration_is_lazy_and_returns_the_exact_callback_handle() {
    let primitive = Primitive::new("callbacks");
    let calls = Arc::new(AtomicUsize::new(0));
    let callback_calls = Arc::clone(&calls);
    let rule: PrimitiveCallback = Arc::new(move |args, _| {
        callback_calls.fetch_add(1, Ordering::SeqCst);
        assert_eq!(args.len(), 1);
        Ok(Arc::clone(&args[0]))
    });
    let returned = primitive.def_impl(Arc::clone(&rule));
    assert!(Arc::ptr_eq(&returned, &rule));
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    let value = raw(17_i32);
    let result = primitive
        .call_impl(&[Arc::clone(&value)], &params([]))
        .unwrap();
    assert!(Arc::ptr_eq(&result, &value));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn implementation_preserves_arbitrary_raw_returns_and_fresh_keyword_snapshots() {
    let primitive = Primitive::new("raw");
    let original_value = raw(42_i32);
    let original = params([("first", Arc::clone(&original_value))]);
    let seen_params = Arc::new(AtomicBool::new(false));
    let seen_params_callback = Arc::clone(&seen_params);
    let rule: PrimitiveCallback = Arc::new(move |args, callback_params| {
        assert_eq!(args.len(), 0);
        let mut values = callback_params.write().unwrap();
        assert_eq!(values.keys().cloned().collect::<Vec<_>>(), ["first"]);
        assert!(Arc::ptr_eq(values.get("first").unwrap(), &original_value));
        values.insert("callback_only".to_owned(), raw("local"));
        seen_params_callback.store(true, Ordering::SeqCst);
        Ok(Arc::new(JaxprTuple::new(vec![raw("opaque")])) as CoreIrValue)
    });
    primitive.def_impl(rule);

    let result = primitive.call_impl(&[], &original).unwrap();
    assert!(result.downcast_ref::<JaxprTuple>().is_some());
    assert!(seen_params.load(Ordering::SeqCst));
    assert!(!original.read().unwrap().contains_key("callback_only"));

    let forwarded = primitive.get_bind_params(Arc::clone(&original));
    assert!(Arc::ptr_eq(&forwarded, &original));
}

#[test]
fn effect_policies_pair_only_after_success_and_preserve_raw_identity() {
    let args = [raw("aval")];
    let empty = params([]);

    let pure = Primitive::new("pure");
    let pure_raw = raw("pure-raw");
    let pure_callback = callback(Arc::clone(&pure_raw));
    let pure_returned = pure.def_abstract_eval(Arc::clone(&pure_callback));
    assert!(Arc::ptr_eq(&pure_returned, &pure_callback));
    let pure_result = pure.abstract_eval(&args, &empty).unwrap();
    let pure_items = pure_result.downcast_ref::<JaxprTuple>().unwrap().items();
    assert_eq!(pure_items.len(), 2);
    assert!(Arc::ptr_eq(&pure_items[0], &pure_raw));
    let no_effects = pure_items[1]
        .downcast_ref::<&'static Effects>()
        .expect("effect-free result should carry the canonical borrowed set");
    assert!(no_effects.is_empty());
    let second = pure.abstract_eval(&args, &empty).unwrap();
    let second_items = second.downcast_ref::<JaxprTuple>().unwrap().items();
    assert!(Arc::ptr_eq(&pure_items[1], &second_items[1]));

    let generic = Primitive::new("generic");
    let generic_raw = raw("generic-raw");
    let generic_callback = callback(Arc::clone(&generic_raw));
    let generic_returned = generic.def_effectful_abstract_eval2(Arc::clone(&generic_callback));
    assert!(Arc::ptr_eq(&generic_returned, &generic_callback));
    let generic_result = generic.abstract_eval(&args, &empty).unwrap();
    let generic_items = generic_result.downcast_ref::<JaxprTuple>().unwrap().items();
    assert!(Arc::ptr_eq(&generic_items[0], &generic_raw));
    let generic_effects = generic_items[1].downcast_ref::<Effects>().unwrap();
    assert_eq!(generic_effects.len(), 1);
    assert!(generic_effects.iter().any(|effect| {
        effect
            .downcast_ref::<jax::_src::core::GenericEffect>()
            .is_some_and(|value| value.primitive().same_identity(&generic))
    }));

    let direct = Primitive::new("direct");
    let direct_raw = raw("direct-raw");
    let direct_callback = callback(Arc::clone(&direct_raw));
    let direct_returned = direct.def_effectful_abstract_eval(Arc::clone(&direct_callback));
    assert!(Arc::ptr_eq(&direct_returned, &direct_callback));
    let direct_result = direct.abstract_eval(&args, &empty).unwrap();
    assert!(Arc::ptr_eq(&direct_result, &direct_raw));

    let failed = Primitive::new("failed");
    failed.def_effectful_abstract_eval2(Arc::new(|_, _| {
        Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "callback failed",
        )))
    }));
    let error = failed.abstract_eval(&args, &empty).unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::ValueError));
    assert_eq!(error.to_string(), "callback failed");
}

#[test]
fn missing_rules_use_exact_source_diagnostics() {
    let primitive = Primitive::new("missing");
    let params = params([]);
    let implementation = primitive.call_impl(&[], &params).unwrap_err();
    assert_eq!(
        implementation.source_class(),
        Some(SourceErrorClass::NotImplementedError)
    );
    assert_eq!(
        implementation.to_string(),
        "Evaluation rule for 'missing' not implemented"
    );
    let abstract_eval = primitive.abstract_eval(&[], &params).unwrap_err();
    assert_eq!(
        abstract_eval.source_class(),
        Some(SourceErrorClass::NotImplementedError)
    );
    assert_eq!(
        abstract_eval.to_string(),
        "Abstract evaluation for 'missing' not implemented"
    );
}

struct ReentrantDrop {
    primitive: Primitive,
    dropped: Arc<AtomicBool>,
}

impl Drop for ReentrantDrop {
    fn drop(&mut self) {
        self.primitive.set_name("drop-reentered");
        self.dropped.store(true, Ordering::SeqCst);
    }
}

#[test]
fn callback_invocation_and_replacement_drop_allow_reentry() {
    let primitive = Primitive::new("reentry");
    let callback_primitive = primitive.clone();
    let invoking_callback: PrimitiveCallback = Arc::new(move |_, _| {
        callback_primitive.set_name("callback-reentered");
        Ok(raw("done"))
    });
    primitive.def_impl(invoking_callback);
    primitive.call_impl(&[], &params([])).unwrap();
    assert_eq!(primitive.repr(), "callback-reentered");

    let dropped = Arc::new(AtomicBool::new(false));
    let old = Arc::new(ReentrantDrop {
        primitive: primitive.clone(),
        dropped: Arc::clone(&dropped),
    });
    let old_callback: PrimitiveCallback = Arc::new(move |_, _| Ok(Arc::clone(&old) as CoreIrValue));
    primitive.def_impl(old_callback);
    primitive.def_impl(callback(raw("replacement")));
    assert!(dropped.load(Ordering::SeqCst));
    assert_eq!(primitive.repr(), "drop-reentered");
}

#[test]
fn function_and_bang_registration_and_invocation_share_the_core() {
    let primitive = Primitive::new("macros");
    let rule = callback(raw("value"));
    let returned = jax::macros::_src::core::primitive_def_impl!(&primitive, Arc::clone(&rule));
    assert!(Arc::ptr_eq(&returned, &rule));
    let result =
        jax::macros::_src::core::primitive_call_impl!(&primitive, &[], &params([])).unwrap();
    assert_eq!(result.downcast_ref::<&str>(), Some(&"value"));
}

#[test]
fn registered_getters_keep_identity_and_snapshot_replacements() {
    let primitive = Primitive::new("getter");
    let old_raw = raw("old");
    let old = callback(Arc::clone(&old_raw));
    primitive.def_impl(Arc::clone(&old));

    let first = primitive.get_impl();
    let second = primitive.get_impl();
    assert!(first.same_identity(&second));
    assert!(Arc::ptr_eq(&first.callback().unwrap(), &old));
    assert!(Arc::ptr_eq(
        &first.call(&[], &params([])).unwrap(),
        &old_raw
    ));

    let replacement_raw = raw("replacement");
    primitive.def_impl(callback(Arc::clone(&replacement_raw)));
    assert!(Arc::ptr_eq(
        &first.call(&[], &params([])).unwrap(),
        &old_raw
    ));
    let latest = jax::macros::_src::core::primitive_get_impl!(&primitive);
    assert!(!first.same_identity(&latest));
    assert!(Arc::ptr_eq(
        &latest.call(&[], &params([])).unwrap(),
        &replacement_raw
    ));
}

#[test]
fn extracted_abstract_getters_preserve_policy_and_owner_rules() {
    let pure = Primitive::new("pure-getter");
    let pure_raw = raw("pure");
    let pure_callback = callback(Arc::clone(&pure_raw));
    pure.def_abstract_eval(Arc::clone(&pure_callback));
    let pure_getter = pure.get_abstract_eval();
    assert!(pure_getter.same_identity(&pure.get_abstract_eval()));
    assert!(
        pure_getter.same_identity(&jax::macros::_src::core::primitive_get_abstract_eval!(
            &pure
        ))
    );
    assert!(pure_getter.primitive().is_none());
    assert!(pure_getter.callback().is_none());
    let pure_result = pure_getter.call(&[], &params([])).unwrap();
    assert!(pure_result.downcast_ref::<JaxprTuple>().is_some());

    let direct = Primitive::new("direct-getter");
    let direct_callback = callback(raw("direct"));
    direct.def_effectful_abstract_eval(Arc::clone(&direct_callback));
    let direct_getter = direct.get_abstract_eval();
    assert!(direct_getter.primitive().is_none());
    assert!(Arc::ptr_eq(
        &direct_getter.callback().unwrap(),
        &direct_callback
    ));
    assert!(Arc::ptr_eq(
        &direct_getter.call(&[], &params([])).unwrap(),
        &direct_getter.callback().unwrap()(&[], &params([])).unwrap()
    ));

    let generic = Primitive::new("generic-getter");
    let generic_callback = callback(raw("generic"));
    generic.def_effectful_abstract_eval2(Arc::clone(&generic_callback));
    let generic_getter = generic.get_abstract_eval();
    assert!(generic_getter.primitive().is_some());
    assert!(generic_getter.callback().is_none());
    generic.set_name("renamed-generic");
    drop(generic);
    let generic_result = generic_getter.call(&[], &params([])).unwrap();
    let effects = generic_result.downcast_ref::<JaxprTuple>().unwrap().items()[1]
        .downcast_ref::<Effects>()
        .unwrap()
        .clone();
    assert!(effects.iter().any(|effect| {
        effect
            .downcast_ref::<jax::_src::core::GenericEffect>()
            .is_some_and(|effect| effect.to_string() == "GenericEffect(prim=renamed-generic)")
    }));
}

#[test]
fn direct_identity_is_callback_based_but_wrappers_are_registration_based() {
    let callback = callback(raw("shared"));
    let first_primitive = Primitive::new("first");
    first_primitive.def_impl(Arc::clone(&callback));
    let first = first_primitive.get_impl();

    first_primitive.def_impl(Arc::clone(&callback));
    let reregistered = first_primitive.get_impl();
    assert!(first.same_identity(&reregistered));

    let second_primitive = Primitive::new("second");
    second_primitive.def_effectful_abstract_eval(Arc::clone(&callback));
    let direct_other_policy = second_primitive.get_abstract_eval();
    assert!(first.same_identity(&direct_other_policy));

    let pure = Primitive::new("pure-wrapper");
    pure.def_abstract_eval(Arc::clone(&callback));
    let pure_first = pure.get_abstract_eval();
    pure.def_abstract_eval(Arc::clone(&callback));
    let pure_second = pure.get_abstract_eval();
    assert!(!pure_first.same_identity(&pure_second));

    let generic = Primitive::new("generic-wrapper");
    generic.def_effectful_abstract_eval2(Arc::clone(&callback));
    let generic_first = generic.get_abstract_eval();
    generic.def_effectful_abstract_eval2(callback);
    let generic_second = generic.get_abstract_eval();
    assert!(!generic_first.same_identity(&generic_second));
}

#[test]
fn default_getters_are_fresh_bound_methods_and_keep_live_name() {
    let primitive = Primitive::new("default");
    let first = primitive.get_impl();
    let second = primitive.get_impl();
    assert!(!first.same_identity(&second));
    primitive.set_name("renamed-default");
    drop(primitive);
    let error = first.call(&[], &params([])).unwrap_err();
    assert_eq!(
        error.to_string(),
        "Evaluation rule for 'renamed-default' not implemented"
    );

    let primitive = Primitive::new("default-abstract");
    let getter = primitive.get_abstract_eval();
    primitive.set_name("renamed-abstract");
    drop(primitive);
    let error = getter.call(&[], &params([])).unwrap_err();
    assert_eq!(
        error.to_string(),
        "Abstract evaluation for 'renamed-abstract' not implemented"
    );
}

#[test]
fn extracted_callback_invocation_allows_getter_reentry() {
    let primitive = Primitive::new("getter-reentry");
    let reentered = Arc::new(AtomicBool::new(false));
    let callback_primitive = primitive.clone();
    let callback_reentered = Arc::clone(&reentered);
    let rule: PrimitiveCallback = Arc::new(move |_, _| {
        let nested = callback_primitive.get_impl();
        callback_reentered.store(nested.primitive().is_none(), Ordering::SeqCst);
        Ok(raw("done"))
    });
    primitive.def_impl(rule);
    primitive.get_impl().call(&[], &params([])).unwrap();
    assert!(reentered.load(Ordering::SeqCst));
}
