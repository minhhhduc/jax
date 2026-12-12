use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use jax::_src::deprecations::{self, AttributeLookupError, DeprecatedAttribute, ErrorClass};
use num_bigint::BigInt;

static TEST_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap()
}

fn module_lookup() -> deprecations::DeprecationLookup<i32> {
    deprecations::deprecation_getattr(
        "jax._src.internal_test_util.deprecation_module",
        HashMap::from([
            (
                "y".to_owned(),
                DeprecatedAttribute::warning("Please use x", 101),
            ),
            (
                "z".to_owned(),
                DeprecatedAttribute::accelerated("Please do not use z"),
            ),
        ]),
    )
}

fn warn_from_one_callsite(id: &str, message: &str) {
    deprecations::warn(id, message, 1).unwrap();
}

fn warn_from_another_callsite(id: &str, message: &str) {
    deprecations::warn(id, message, 1).unwrap();
}

#[test]
fn module_lookup_warns_returns_values_and_reports_attribute_errors() {
    let _lock = test_lock();
    deprecations::clear_warnings();
    let lookup = module_lookup();

    assert_eq!(lookup.get("y").unwrap().as_ref(), &101);
    let warnings = deprecations::take_warnings();
    assert_eq!(warnings.len(), 1);
    assert_eq!(warnings[0].message, "Please use x");
    assert_eq!(warnings[0].stacklevel, BigInt::from(2_u8));
    assert_eq!(warnings[0].category, "DeprecationWarning");
    assert_eq!(
        warnings[0].module.as_deref(),
        Some("jax._src.internal_test_util.deprecation_module")
    );
    assert!(warnings[0].file.ends_with("deprecation_test.rs"));
    assert!(warnings[0].line > 0);
    assert_eq!(
        lookup.get("z"),
        Err(AttributeLookupError::Deprecated(
            "Please do not use z".to_owned()
        ))
    );
    assert_eq!(
        lookup.get("w"),
        Err(AttributeLookupError::Missing {
            module: "jax._src.internal_test_util.deprecation_module".to_owned(),
            name: "w".to_owned(),
        })
    );
}

#[test]
fn successful_lookup_cache_preserves_identity_and_survives_acceleration() {
    let _lock = test_lock();
    deprecations::clear_warnings();
    let mut lookup = module_lookup();

    let first = lookup.get("y").unwrap();
    assert_eq!(deprecations::take_warnings().len(), 1);
    let second = lookup.get("y").unwrap();
    assert!(std::sync::Arc::ptr_eq(&first, &second));
    assert!(deprecations::take_warnings().is_empty());

    deprecations::accelerate_getattr_deprecation(&mut lookup, ["y"]).unwrap();
    assert!(deprecations::is_accelerated_attribute(&lookup, "y").unwrap());
    let cached = lookup.get("y").unwrap();
    assert!(std::sync::Arc::ptr_eq(&first, &cached));
    assert!(deprecations::take_warnings().is_empty());
}

#[test]
fn accelerating_an_unknown_attribute_returns_a_structured_error() {
    let _lock = test_lock();
    let mut lookup = module_lookup();

    assert_eq!(
        deprecations::accelerate_getattr_deprecation(&mut lookup, ["missing"]),
        Err(AttributeLookupError::KeyError {
            name: "missing".to_owned()
        })
    );
    assert_eq!(
        AttributeLookupError::KeyError {
            name: "missing".to_owned()
        }
        .category(),
        "KeyError"
    );
}

#[test]
fn attribute_errors_use_python_repr_for_quotes_and_controls() {
    let _lock = test_lock();
    let lookup = deprecations::deprecation_getattr::<i32>(
        "jax._src.mod'o",
        [(
            "line\x01".to_owned(),
            DeprecatedAttribute::warning("unused", 1),
        )],
    );
    let error = lookup.get("name\"\x01").unwrap_err();
    assert_eq!(
        error.to_string(),
        "module \"jax._src.mod'o\" has no attribute 'name\"\\x01'"
    );

    deprecations::register("control\x01");
    deprecations::unregister("control\x01").unwrap();
    assert_eq!(
        deprecations::unregister("control\x01")
            .unwrap_err()
            .to_string(),
        "deprecation_id='control\\x01' not registered."
    );

    for (name, escaped) in [
        ("\u{200b}", "\\u200b"),
        ("\u{2028}", "\\u2028"),
        ("\u{00a0}", "\\xa0"),
    ] {
        let error = lookup.get(name).unwrap_err().to_string();
        assert!(
            error.contains(escaped),
            "expected Python repr escape {escaped:?} in {error:?}"
        );
    }
    let non_ascii = lookup.get("café").unwrap_err().to_string();
    assert!(non_ascii.contains("café"));
}

#[test]
fn attribute_errors_escape_unicode_categories_python_repr_rejects() {
    let _lock = test_lock();
    let lookup = deprecations::deprecation_getattr::<i32>("jax.module", []);

    for (name, escaped) in [
        ("\u{e000}", "\\ue000"),       // Co: private use
        ("\u{0378}", "\\u0378"),       // Cn: unassigned in Unicode 15.0
        ("\u{f0000}", "\\U000f0000"),  // Co: supplementary private use
        ("\u{10ffff}", "\\U0010ffff"), // Cn: non-character
        ("\u{200b}", "\\u200b"),       // Cf: format
        ("\u{00a0}", "\\xa0"),         // Zs: non-breaking space
        ("\u{2028}", "\\u2028"),       // Zl: line separator
        ("\u{2029}", "\\u2029"),       // Zp: paragraph separator
        ("\u{0001}", "\\x01"),         // Cc: ASCII control
    ] {
        let error = lookup.get(name).unwrap_err().to_string();
        assert_eq!(
            error,
            format!("module 'jax.module' has no attribute '{escaped}'")
        );
    }
}

#[test]
fn attribute_errors_keep_printable_unicode_categories_literal() {
    let _lock = test_lock();
    let lookup = deprecations::deprecation_getattr::<i32>("jax.module", []);

    for name in ["é", "\u{0301}", "中", "😀", "!", "€"] {
        let error = lookup.get(name).unwrap_err().to_string();
        assert_eq!(
            error,
            format!("module 'jax.module' has no attribute '{name}'")
        );
    }
}

#[test]
fn attribute_errors_follow_cpython_quote_selection() {
    let _lock = test_lock();

    for (name, expected) in [
        ("plain", "'plain'"),
        ("single'quote", "\"single'quote\""),
        ("double\"quote", "'double\"quote'"),
        ("both'quotes\"", "'both\\'quotes\"'"),
    ] {
        let error = AttributeLookupError::KeyError {
            name: name.to_owned(),
        };
        assert_eq!(error.to_string(), expected);
    }
}

#[test]
fn python_repr_uses_the_cpython_312_unicode_profile() {
    assert_eq!(unicode_general_category::UNICODE_VERSION, (15, 0, 0));
}

#[test]
fn failed_attribute_lookups_are_not_cached() {
    let _lock = test_lock();
    deprecations::clear_warnings();
    let lookup = module_lookup();

    for _ in 0..2 {
        assert_eq!(
            lookup.get("z"),
            Err(AttributeLookupError::Deprecated(
                "Please do not use z".to_owned()
            ))
        );
        assert_eq!(
            lookup.get("w"),
            Err(AttributeLookupError::Missing {
                module: "jax._src.internal_test_util.deprecation_module".to_owned(),
                name: "w".to_owned(),
            })
        );
    }
    assert!(deprecations::take_warnings().is_empty());
}

#[test]
fn named_deprecations_register_accelerate_warn_and_unregister() {
    let _lock = test_lock();
    deprecations::clear_warnings();
    let id = "rust-jax-deprecation-test";
    deprecations::register(id);
    assert!(!deprecations::is_accelerated(id).unwrap());

    deprecations::warn(id, "This API is deprecated.", 1).unwrap();
    let warnings = deprecations::take_warnings();
    assert_eq!(warnings.len(), 1);
    assert_eq!(warnings[0].message, "This API is deprecated.");
    assert_eq!(warnings[0].stacklevel, BigInt::from(2_u8));
    assert_eq!(warnings[0].category, "DeprecationWarning");
    assert!(warnings[0].module.is_none());
    assert!(warnings[0].file.ends_with("deprecation_test.rs"));
    assert!(warnings[0].line > 0);
    deprecations::accelerate(id).unwrap();
    assert!(deprecations::is_accelerated(id).unwrap());
    let error =
        deprecations::warn_with_error(id, "wrong type", 1, ErrorClass::TypeError).unwrap_err();
    assert_eq!(error.class, ErrorClass::TypeError);
    assert_eq!(error.to_string(), "wrong type");

    deprecations::register(id);
    assert!(!deprecations::is_accelerated(id).unwrap());
    deprecations::unregister(id).unwrap();
    let expected = "deprecation_id='rust-jax-deprecation-test' not registered.";
    assert_eq!(
        deprecations::accelerate(id).unwrap_err().to_string(),
        expected
    );
    assert_eq!(
        deprecations::is_accelerated(id).unwrap_err().to_string(),
        expected
    );
    assert_eq!(
        deprecations::unregister(id).unwrap_err().to_string(),
        expected
    );
}

#[test]
fn custom_error_factories_preserve_source_error_class_names() {
    let _lock = test_lock();
    let id = "rust-jax-custom-error";
    deprecations::register(id);
    deprecations::accelerate(id).unwrap();

    let factory = deprecations::CustomErrorFactory::new("RuntimeError");
    let error = deprecations::warn_with_error_factory(id, "custom", 1, &factory).unwrap_err();
    assert_eq!(
        error.class,
        deprecations::ErrorClass::Custom("RuntimeError".to_owned())
    );
    assert_eq!(error.to_string(), "custom");
    let macro_error =
        jax::warn_deprecation_with_factory!(id, "macro custom", 1, &factory).unwrap_err();
    assert_eq!(
        macro_error.class,
        deprecations::ErrorClass::Custom("RuntimeError".to_owned())
    );
    deprecations::unregister(id).unwrap();
}

#[test]
fn warning_filter_controls_capture_delivery() {
    let _lock = test_lock();
    let id = "rust-jax-warning-filter";
    deprecations::register(id);

    deprecations::set_warning_filter(deprecations::WarningFilter::Ignore);
    deprecations::warn(id, "ignored", 1).unwrap();
    assert!(deprecations::take_warnings().is_empty());

    deprecations::set_warning_filter(deprecations::WarningFilter::Always);
    deprecations::warn(id, "always", 1).unwrap();
    deprecations::warn(id, "always", 1).unwrap();
    assert_eq!(deprecations::take_warnings().len(), 2);

    deprecations::set_warning_filter(deprecations::WarningFilter::Default);
    warn_from_one_callsite(id, "default");
    warn_from_one_callsite(id, "default");
    assert_eq!(deprecations::take_warnings().len(), 1);

    deprecations::set_warning_filter(deprecations::WarningFilter::Error);
    let error = deprecations::warn(id, "error", 1).unwrap_err();
    assert_eq!(
        error.class,
        deprecations::ErrorClass::Custom("DeprecationWarning".to_owned())
    );
    assert_eq!(error.to_string(), "error");
    assert!(deprecations::take_warnings().is_empty());

    deprecations::reset_warning_filter();
    deprecations::unregister(id).unwrap();
}

#[test]
fn warning_handler_receives_filtered_capture_events() {
    let _lock = test_lock();
    let id = "rust-jax-warning-handler";
    deprecations::register(id);
    deprecations::set_warning_filter(deprecations::WarningFilter::Always);
    let delivered = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&delivered);
    deprecations::install_warning_handler(Arc::new(move |warning| {
        sink.lock().unwrap().push(warning.clone());
    }));

    deprecations::warn(id, "handled", 1).unwrap();
    assert_eq!(delivered.lock().unwrap().len(), 1);

    deprecations::clear_warning_handler();
    deprecations::reset_warning_filter();
    deprecations::take_warnings();
    deprecations::unregister(id).unwrap();
}

#[test]
fn warning_filters_distinguish_callsite_once_and_module_scope() {
    let _lock = test_lock();
    let id = "rust-jax-warning-scope";
    deprecations::register(id);

    deprecations::set_warning_filter(deprecations::WarningFilter::Default);
    warn_from_one_callsite(id, "site");
    warn_from_another_callsite(id, "site");
    assert_eq!(deprecations::take_warnings().len(), 2);

    deprecations::set_warning_filter(deprecations::WarningFilter::Once);
    warn_from_one_callsite(id, "once");
    warn_from_another_callsite(id, "once");
    assert_eq!(deprecations::take_warnings().len(), 1);

    deprecations::set_warning_filter(deprecations::WarningFilter::Module);
    warn_from_one_callsite(id, "module");
    warn_from_another_callsite(id, "module");
    assert_eq!(deprecations::take_warnings().len(), 1);

    deprecations::reset_warning_filter();
    deprecations::unregister(id).unwrap();
}

#[test]
fn category_aware_warning_provider_preserves_user_warning_errors_and_capture() {
    let _lock = test_lock();
    deprecations::set_warning_filter(deprecations::WarningFilter::Always);
    deprecations::warn_with_category("cache too large", "UserWarning", 1).unwrap();
    let warning = deprecations::take_warnings()
        .pop()
        .expect("captured warning");
    assert_eq!(warning.category, "UserWarning");
    assert_eq!(warning.stacklevel, BigInt::from(2_u8));

    deprecations::set_warning_filter(deprecations::WarningFilter::Error);
    let error = deprecations::warn_with_category("cache too large", "UserWarning", 1)
        .expect_err("error filter promotes UserWarning");
    assert_eq!(error.class, ErrorClass::Custom("UserWarning".to_owned()));
    assert_eq!(error.message, "cache too large");
    deprecations::reset_warning_filter();
}

#[test]
fn warning_error_filter_applies_to_module_attribute_lookup() {
    let _lock = test_lock();
    deprecations::set_warning_filter(deprecations::WarningFilter::Error);
    let lookup = module_lookup();

    assert_eq!(
        lookup.get("y"),
        Err(AttributeLookupError::Warning("Please use x".to_owned()))
    );
    deprecations::reset_warning_filter();
}

#[test]
fn function_like_macros_share_the_deprecation_core() {
    let _lock = test_lock();
    deprecations::clear_warnings();
    let id = "rust-jax-deprecation-macro-test";
    jax::register_deprecation!(id);
    assert!(!jax::is_deprecation_accelerated!(id).unwrap());
    jax::warn_deprecation!(id, "macro warning", 1).unwrap();
    assert_eq!(jax::_src::deprecations::take_warnings().len(), 1);
    jax::accelerate_deprecation!(id).unwrap();
    assert!(jax::is_deprecation_accelerated!(id).unwrap());
    assert!(jax::warn_deprecation!(id, "macro error", 1).is_err());
    jax::unregister_deprecation!(id).unwrap();
}
