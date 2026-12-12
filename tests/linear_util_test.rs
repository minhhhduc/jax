use std::any::Any;
use std::error::Error;
use std::sync::{Arc, Mutex, Weak};

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::deprecations;
use jax::_src::linear_util::{
    DebugInfo, DebugInfoReplacement, EmptyStoreValue, EqualStore, KeyPathProvider, ResultPaths,
    Store, StoreException, clean_keystr_arg_names, empty_store_value, initial_result_paths,
    missing_debug_info,
};
use jax::macros::_src::linear_util::{
    clean_keystr_arg_names as clean_keystr_arg_names_macro,
    initial_result_paths as initial_result_paths_macro,
};
use num_bigint::BigInt;

#[derive(Debug)]
struct ComparisonError;

impl std::fmt::Display for ComparisonError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("comparison failed")
    }
}

impl Error for ComparisonError {}

struct DropProbe {
    store: Weak<Store<DropProbe>>,
}

impl Drop for DropProbe {
    fn drop(&mut self) {
        // Reset must drop values after releasing the state lock, or this
        // re-entrant presence probe would deadlock.
        if let Some(store) = self.store.upgrade() {
            let _ = store.is_occupied();
        }
    }
}

#[derive(Clone)]
struct Paths(Vec<String>);

impl KeyPathProvider for Paths {
    fn generate_key_paths(&self) -> Result<Vec<String>, SourceError> {
        Ok(self.0.clone())
    }
}

#[test]
fn marker_is_a_singleton_and_macros_forward() {
    let first = initial_result_paths();
    let second = initial_result_paths_macro!();
    assert!(first.is_same(&second));
    assert_eq!(
        clean_keystr_arg_names("[<flat index 0>][<flat index 12>]"),
        "[0][12]"
    );
    assert_eq!(clean_keystr_arg_names_macro!("<flat index 3>"), "3");
}

#[test]
fn callable_is_evaluated_once_only_by_resolution_and_keeps_errors() {
    let calls = Arc::new(Mutex::new(0_u8));
    let seen = Arc::clone(&calls);
    let debug = DebugInfo::new(
        "jit",
        "f at source.rs:12",
        Some(vec!["x".to_owned()]),
        ResultPaths::callable(move || {
            *seen.lock().unwrap() += 1;
            Ok(vec!["result".to_owned()])
        }),
    );
    let resolved = debug.resolve_result_paths().unwrap();
    assert_eq!(*calls.lock().unwrap(), 1);
    assert_eq!(resolved.safe_result_paths(1), vec!["result"]);
    assert_eq!(*calls.lock().unwrap(), 1);

    let failure = DebugInfo::new(
        "jit",
        "f",
        None,
        ResultPaths::callable(move || {
            Err(SourceError::new(
                SourceErrorClass::ProviderError,
                "provider failed",
            ))
        }),
    );
    let error = failure.resolve_result_paths().unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert_eq!(error.to_string(), "provider failed");
}

#[test]
fn fallible_checks_preserve_initial_and_callable_source_repr_boundaries() {
    let marker = initial_result_paths();
    let marker_repr = marker.try_source_repr().unwrap();
    let marker_clone_repr = marker.clone().try_source_repr().unwrap();
    assert_eq!(marker_repr, marker_clone_repr);
    let initial = DebugInfo::new(
        "jit",
        "f",
        Some(vec!["x".to_owned()]),
        ResultPaths::Initial(marker),
    );
    let initial_arg = initial.try_assert_arg_names(0).unwrap_err();
    assert_eq!(initial_arg.class, SourceErrorClass::AssertionError);
    assert_eq!(
        initial_arg.to_string(),
        format!(
            "(0, DebugInfo(traced_for='jit', func_src_info='f', arg_names=('x',), result_paths={marker_repr}))"
        )
    );
    let initial_result = initial.try_assert_result_paths(1).unwrap_err();
    assert_eq!(initial_result.class, SourceErrorClass::AssertionError);
    assert_eq!(
        initial_result.to_string(),
        format!(
            "DebugInfo(traced_for='jit', func_src_info='f', arg_names=('x',), result_paths={marker_repr})"
        )
    );

    let callable = DebugInfo::new(
        "jit",
        "f",
        Some(vec!["x".to_owned()]),
        ResultPaths::callable_with_repr(
            || Ok(vec!["result".to_owned()]),
            || Ok("source_callable_repr()".to_owned()),
        ),
    );
    let callable_error = callable.try_assert_result_paths(0).unwrap_err();
    assert_eq!(callable_error.class, SourceErrorClass::AssertionError);
    assert_eq!(
        callable_error.to_string(),
        "DebugInfo(traced_for='jit', func_src_info='f', arg_names=('x',), result_paths=source_callable_repr())"
    );

    let repr_failure = DebugInfo::new(
        "jit",
        "f",
        None,
        ResultPaths::callable_with_repr(
            || Ok(Vec::new()),
            || {
                Err(SourceError::with_cause(
                    SourceErrorClass::ProviderError,
                    "callable repr failed",
                    std::io::Error::other("repr cause"),
                ))
            },
        ),
    );
    let error = repr_failure.try_assert_result_paths(1).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert!(std::error::Error::source(&error).is_some());
    assert_eq!(error.to_string(), "callable repr failed");
}

#[test]
fn source_name_and_location_parsing_preserve_spacing_and_bigints() {
    let debug = DebugInfo::new(
        "jit",
        "old  at file name:١٢٣٤٥٦٧٨٩٠١٢٣٤٥٦٧٨٩٠",
        None,
        ResultPaths::Unknown,
    );
    assert_eq!(debug.func_name(), "old");
    assert_eq!(debug.func_filename(), None);

    let debug = DebugInfo::new("jit", "old at file:name:12", None, ResultPaths::Unknown);
    assert_eq!(debug.func_filename().as_deref(), Some("file:name"));
    assert_eq!(debug.func_lineno(), Some(BigInt::from(12_u8)));
    assert_eq!(
        debug.replace_func_name("new").func_src_info().as_ref(),
        "new at file:name:12"
    );
}

#[test]
fn source_regex_newline_and_cleaning_edges_match_python() {
    let embedded_newline = DebugInfo::new("jit", "f at file\nname:12", None, ResultPaths::Unknown);
    assert_eq!(embedded_newline.func_filename(), None);
    assert_eq!(embedded_newline.func_lineno(), None);

    let terminal_newline = DebugInfo::new("jit", "f at file:12\n", None, ResultPaths::Unknown);
    assert_eq!(terminal_newline.func_filename().as_deref(), Some("file"));
    assert_eq!(terminal_newline.func_lineno(), Some(BigInt::from(12_u8)));

    let multiple_terminal_newlines =
        DebugInfo::new("jit", "f at file:12\n\n", None, ResultPaths::Unknown);
    assert_eq!(multiple_terminal_newlines.func_filename(), None);
    assert_eq!(multiple_terminal_newlines.func_lineno(), None);

    assert_eq!(clean_keystr_arg_names("a<flat index >b"), "a<flat index >b");
    assert_eq!(clean_keystr_arg_names("a<flat index ١>b"), "a١b");
}

#[test]
fn safety_checks_are_asymmetric_like_source() {
    let debug = DebugInfo::new(
        "jit",
        "f",
        Some(vec!["x".to_owned(), "y".to_owned()]),
        ResultPaths::known(["a", "b"]),
    );
    assert_eq!(debug.safe_arg_names(2), vec!["x", "y"]);
    assert_eq!(
        debug.filter_arg_names(&[true, false]),
        Some(vec!["x".to_owned()])
    );
    assert_eq!(debug.safe_result_paths(2), vec!["a", "b"]);
    assert_eq!(
        debug.filter_result_paths(&[true]),
        Some(vec!["a".to_owned()])
    );
    assert_eq!(debug.with_unknown_names().safe_arg_names(1), vec![""]);
    assert_eq!(debug.with_unknown_names().safe_result_paths(1), vec![""]);
}

#[test]
fn provider_controls_result_tree_and_errors_are_not_normalized() {
    let debug = DebugInfo::new("jit", "f", None, ResultPaths::Unknown);
    let paths = Paths(vec!["[<flat index 0>]".to_owned(), "['x']".to_owned()]);
    let result = debug.set_result_paths(&paths).unwrap();
    assert_eq!(
        result.safe_result_paths(2),
        vec!["result[0]", "result['x']"]
    );
}

#[test]
fn missing_info_uses_shared_warning_provider_and_promotion() {
    deprecations::clear_warnings();
    deprecations::set_warning_filter(deprecations::WarningFilter::Always);
    let debug = missing_debug_info("core.Jaxpr").unwrap();
    assert_eq!(debug.func_name(), "<missing_debug_info>");
    let warnings = deprecations::take_warnings();
    assert_eq!(warnings.len(), 1);
    assert_eq!(warnings[0].category, "DeprecationWarning");
    assert!(
        warnings[0]
            .message
            .starts_with("core.Jaxpr is missing a DebugInfo object.")
    );

    deprecations::set_warning_filter(deprecations::WarningFilter::Error);
    let error = missing_debug_info("core.Jaxpr").unwrap_err();
    assert_eq!(
        error.class,
        deprecations::ErrorClass::Custom("DeprecationWarning".to_owned())
    );
    deprecations::reset_warning_filter();
    deprecations::clear_warnings();
}

#[test]
fn replacement_shares_unchanged_named_tuple_fields() {
    let debug = DebugInfo::new("jit", "f", Some(vec!["x".to_owned()]), ResultPaths::Unknown);
    let replaced = debug.replace(DebugInfoReplacement {
        func_src_info: Some("g".to_owned()),
        ..DebugInfoReplacement::default()
    });
    assert!(Arc::ptr_eq(debug.traced_for(), replaced.traced_for()));
    assert!(Arc::ptr_eq(
        debug.arg_names().unwrap(),
        replaced.arg_names().unwrap()
    ));
}

#[test]
fn stores_distinguish_empty_from_valid_none_and_preserve_identity() {
    let empty_one = empty_store_value();
    let empty_two = empty_store_value();
    assert!(empty_one.is_same(&empty_two));

    let store = Store::<Option<i32>>::new();
    assert!(!store.is_occupied());
    assert_eq!(store.val().unwrap_err().to_string(), "Store empty");
    store.store(None).unwrap();
    assert!(store.is_occupied());
    let first = store.val().unwrap();
    let second = store.val().unwrap();
    assert!(Arc::ptr_eq(&first, &second));
    assert_eq!(*first, None);
    assert_eq!(
        store.store(Some(1)).unwrap_err().to_string(),
        "Store occupied"
    );
    store.reset();
    assert!(!store.is_occupied());

    let false_store = Store::new();
    false_store.store(false).unwrap();
    assert!(false_store.is_occupied());
    let zero_store = Store::new();
    zero_store.store(0_i32).unwrap();
    assert!(zero_store.is_occupied());
    let empty_string_store = Store::new();
    empty_string_store.store(String::new()).unwrap();
    assert!(empty_string_store.is_occupied());
}

#[test]
fn canonical_empty_marker_store_is_still_empty_but_fresh_marker_is_occupied() {
    let canonical = empty_store_value();
    let fresh = EmptyStoreValue::fresh();
    assert!(canonical.is_same(&empty_store_value()));
    assert!(!canonical.is_same(&fresh));

    let store = Store::<EmptyStoreValue>::new();
    store.store(canonical.clone()).unwrap();
    assert!(!store.is_occupied());
    assert_eq!(store.val().unwrap_err().to_string(), "Store empty");

    store.store(fresh.clone()).unwrap();
    assert!(store.is_occupied());
    let stored = store.val().unwrap();
    assert!(stored.is_same(&fresh));
    assert_eq!(
        store.store(canonical).unwrap_err().to_string(),
        "Store occupied"
    );
}

#[test]
fn equal_store_applies_canonical_marker_identity_rule() {
    let canonical = empty_store_value();
    let store = EqualStore::<EmptyStoreValue>::new();
    store.store(canonical.clone()).unwrap();
    assert!(!store.is_occupied());
    assert_eq!(store.val().unwrap_err().to_string(), "Store empty");

    let fresh = EmptyStoreValue::new();
    store.store(fresh.clone()).unwrap();
    assert!(store.is_occupied());
    assert!(store.val().unwrap().is_same(&fresh));
    assert_eq!(
        store.store(canonical).unwrap_err().to_string(),
        "Store occupied with not-equal value"
    );
}

#[test]
fn core_ir_any_handle_detects_only_direct_canonical_marker() {
    type CoreIrValue = Arc<dyn Any + Send + Sync>;

    let store = Store::<CoreIrValue>::new();
    let canonical: CoreIrValue = Arc::new(empty_store_value());
    store.store(canonical).unwrap();
    assert!(!store.is_occupied());

    let fresh: CoreIrValue = Arc::new(EmptyStoreValue::fresh());
    store.store(fresh.clone()).unwrap();
    assert!(store.is_occupied());
    let stored = store.val().unwrap();
    let marker = stored
        .as_ref()
        .downcast_ref::<EmptyStoreValue>()
        .expect("fresh marker remains the stored dynamic value");
    assert!(
        marker.is_same(
            fresh
                .as_ref()
                .downcast_ref::<EmptyStoreValue>()
                .expect("fresh handle contains marker")
        )
    );
}

#[test]
fn equal_store_keeps_equal_original_and_rejects_different_values() {
    let store = EqualStore::new();
    store.store(String::from("value")).unwrap();
    let original = store.val().unwrap();
    store.store(String::from("value")).unwrap();
    assert!(Arc::ptr_eq(&original, &store.val().unwrap()));
    let error = store.store(String::from("other")).unwrap_err();
    assert_eq!(error.to_string(), "Store occupied with not-equal value");
    assert!(error.source().is_none());
    assert!(Arc::ptr_eq(&original, &store.val().unwrap()));
}

#[test]
fn equal_store_suppresses_comparison_and_truthiness_errors() {
    let store = EqualStore::new();
    store.store(1_i32).unwrap();
    let comparison_error = store
        .store_with(2_i32, |_old, _new| Err::<bool, _>(ComparisonError))
        .unwrap_err();
    assert_eq!(comparison_error.to_string(), "Store occupied");
    assert!(comparison_error.source().is_none());

    let truthiness_error = store
        .store_with(2_i32, |_old, _new| Err::<bool, _>(ComparisonError))
        .unwrap_err();
    assert_eq!(truthiness_error, comparison_error);
}

#[test]
fn equal_store_retains_provider_source_error_as_suppressed_context() {
    let store = EqualStore::new();
    store.store(1_i32).unwrap();
    let provider_error = SourceError::with_cause(
        SourceErrorClass::ProviderError,
        "provider comparison failed",
        ComparisonError,
    );
    let error = store
        .store_with(2_i32, move |_old, _new| Err::<bool, _>(provider_error))
        .unwrap_err();
    assert_eq!(error.to_string(), "Store occupied");
    assert!(error.source().is_none());
    assert!(error.suppresses_context());
    let context = error.handler_context().unwrap();
    let source = context.provider_source_error().unwrap();
    assert_eq!(source.class, SourceErrorClass::ProviderError);
    assert_eq!(source.message, "provider comparison failed");
    assert_eq!(source.cause().unwrap().to_string(), "comparison failed");
}

#[test]
fn equal_store_false_comparison_retains_original_occupied_context() {
    let store = EqualStore::new();
    store.store(1_i32).unwrap();
    let error = store
        .store_with(2_i32, |_old, _new| Ok::<bool, StoreException>(false))
        .unwrap_err();
    assert_eq!(error.to_string(), "Store occupied with not-equal value");
    assert!(error.source().is_none());
    assert!(error.suppresses_context());
    assert_eq!(
        error
            .handler_context()
            .unwrap()
            .occupied_error()
            .unwrap()
            .to_string(),
        "Store occupied"
    );
}

#[test]
fn equal_store_provider_runs_without_lock_and_current_mutation_survives() {
    let store = Arc::new(EqualStore::<String>::new());
    store.store("old".to_owned()).unwrap();
    let callback_store = Arc::clone(&store);
    store
        .store_with("new".to_owned(), move |_old, _new| {
            callback_store.reset();
            callback_store.store("callback".to_owned()).unwrap();
            Ok::<bool, StoreException>(true)
        })
        .unwrap();
    assert_eq!(&*store.val().unwrap(), "callback");
}

#[test]
fn reset_drops_old_value_after_state_guard() {
    let store = Arc::new(Store::<DropProbe>::new());
    store
        .store(DropProbe {
            store: Arc::downgrade(&store),
        })
        .unwrap();
    store.reset();
    assert!(!store.is_occupied());
}

#[test]
fn store_constructor_macros_forward_to_typed_constructors() {
    let store: Store<i32> = jax::macros::_src::linear_util::store!();
    let equal_store: EqualStore<i32> = jax::macros::_src::linear_util::equal_store!();
    assert!(!store.is_occupied());
    assert!(!equal_store.is_occupied());
    assert!(jax::macros::_src::linear_util::empty_store_value!().is_same(&empty_store_value()));
}
