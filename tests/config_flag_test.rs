use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use jax::_src::config::{
    ConfigHookError, Flag, FlagHook, SourceErrorClass, bool_flag, enum_flag, flag, float_flag,
    int_flag, parse_bool_value, string_flag,
};
use num_bigint::BigInt;

type ReentryCallback = Box<dyn Fn(Arc<String>) -> Result<(), ConfigHookError> + Send + Sync>;
type ReentryCallbackSlot = Arc<Mutex<Option<ReentryCallback>>>;

struct ReentryHook {
    callback: ReentryCallbackSlot,
}

impl FlagHook<String> for ReentryHook {
    fn call(&self, value: Arc<String>) -> Result<(), ConfigHookError> {
        let callback = self.callback.lock().unwrap().take();
        match callback {
            Some(callback) => callback(value),
            None => Ok(()),
        }
    }
}

#[test]
fn flag_value_is_arc_shared_and_set_publishes_before_hook() {
    let flag = Flag::new("example", Arc::new("initial".to_owned()));
    let alias = flag.clone();
    assert_eq!(flag.name(), "example");
    assert!(Arc::ptr_eq(&flag.value(), &alias.value()));

    alias._set(Arc::new("updated".to_owned())).unwrap();
    assert_eq!(&*flag.value(), "updated");

    let erased: Arc<dyn std::any::Any + Send + Sync> = Arc::new("erased".to_owned());
    let erased_flag = Flag::new("erased", Arc::clone(&erased));
    assert!(Arc::ptr_eq(&erased_flag.value(), &erased));

    let callback_slot = Arc::new(Mutex::new(None));
    let observed = Arc::new(Mutex::new(Vec::<Arc<String>>::new()));
    let hook = ReentryHook {
        callback: Arc::clone(&callback_slot),
    };
    let hooked = Flag::with_hook("hooked", Arc::new("before".to_owned()), hook).unwrap();
    let reentry = hooked.clone();
    let observed_in_callback = Arc::clone(&observed);
    *callback_slot.lock().unwrap() = Some(Box::new(move |value| {
        observed_in_callback.lock().unwrap().push(value);
        reentry._set(Arc::new("inner".to_owned()))
    }));

    let outer = Arc::new("outer".to_owned());
    hooked._set(Arc::clone(&outer)).unwrap();
    assert_eq!(&*hooked.value(), "inner");
    assert!(Arc::ptr_eq(&observed.lock().unwrap()[0], &outer));
}

#[test]
fn flag_hook_failure_keeps_new_value_and_aliases_observe_it() {
    let should_fail = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let should_fail_in_hook = Arc::clone(&should_fail);
    let flag = Flag::with_hook(
        "failing",
        Arc::new("old".to_owned()),
        move |_value: Arc<String>| {
            if should_fail_in_hook.load(Ordering::SeqCst) {
                Err(ConfigHookError::new("hook failed"))
            } else {
                Ok(())
            }
        },
    )
    .unwrap();
    let alias = flag.clone();
    should_fail.store(true, Ordering::SeqCst);
    let new_value = Arc::new("new".to_owned());
    let error = flag._set(Arc::clone(&new_value)).unwrap_err();
    assert_eq!(error.to_string(), "hook failed");
    assert!(Arc::ptr_eq(&alias.value(), &new_value));
}

#[test]
fn flag_constructor_calls_initial_hook_and_propagates_failure() {
    let seen = Arc::new(Mutex::new(Vec::<Arc<String>>::new()));
    let seen_in_hook = Arc::clone(&seen);
    let default = Arc::new("default".to_owned());
    let flag = Flag::with_hook(
        "initial",
        Arc::clone(&default),
        move |value: Arc<String>| {
            seen_in_hook.lock().unwrap().push(value);
            Ok(())
        },
    )
    .unwrap();
    assert!(Arc::ptr_eq(&seen.lock().unwrap()[0], &default));
    assert!(Arc::ptr_eq(&flag.value(), &default));

    let failure = Flag::with_hook(
        "initial-failure",
        Arc::new("default".to_owned()),
        |_value: Arc<String>| Err(ConfigHookError::new("initial hook failed")),
    )
    .err()
    .unwrap();
    assert_eq!(failure.to_string(), "initial hook failed");
}

#[test]
fn flag_bool_is_always_a_typed_base_flag_error_without_side_effects() {
    let hook_calls = Arc::new(AtomicUsize::new(0));
    let hook_calls_in_hook = Arc::clone(&hook_calls);
    let flag = Flag::with_hook(
        "bool",
        Arc::new("value".to_owned()),
        move |_value: Arc<String>| {
            hook_calls_in_hook.fetch_add(1, Ordering::SeqCst);
            Ok(())
        },
    )
    .unwrap();

    let error = parse_bool_value(&flag).unwrap_err();
    assert_eq!(
        error.to_string(),
        "bool() not supported for instances of type 'Flag' (did you mean to use 'Flag.value' instead?)"
    );
    assert_eq!(error.source_class(), Some(SourceErrorClass::TypeError));
    assert_eq!(hook_calls.load(Ordering::SeqCst), 1);
    assert_eq!(&*flag.value(), "value");
}

#[test]
fn flag_function_and_macro_evaluate_constructor_arguments_once() {
    let direct_calls = Arc::new(AtomicUsize::new(0));
    let direct_name_calls = Arc::clone(&direct_calls);
    let direct = flag(
        {
            direct_name_calls.fetch_add(1, Ordering::SeqCst);
            "direct"
        },
        Arc::new("value".to_owned()),
    );
    assert_eq!(direct_calls.load(Ordering::SeqCst), 1);

    let macro_calls = Arc::new(AtomicUsize::new(0));
    let macro_name_calls = Arc::clone(&macro_calls);
    let macro_flag = jax::macros::_src::config::flag!(
        {
            macro_name_calls.fetch_add(1, Ordering::SeqCst);
            "macro"
        },
        Arc::new("value".to_owned())
    );
    assert_eq!(macro_calls.load(Ordering::SeqCst), 1);
    assert_eq!(&*direct.value(), &*macro_flag.value());
}

#[test]
fn flag_hook_function_and_macro_call_initial_hook() {
    let direct_calls = Arc::new(AtomicUsize::new(0));
    let direct_calls_in_hook = Arc::clone(&direct_calls);
    let direct = jax::_src::config::flag_with_hook(
        "direct-hook",
        Arc::new("value".to_owned()),
        move |_value: Arc<String>| {
            direct_calls_in_hook.fetch_add(1, Ordering::SeqCst);
            Ok(())
        },
    )
    .unwrap();

    let macro_calls = Arc::new(AtomicUsize::new(0));
    let macro_calls_in_hook = Arc::clone(&macro_calls);
    let macro_flag = jax::macros::_src::config::flag_with_hook!(
        "macro-hook",
        Arc::new("value".to_owned()),
        move |_value: Arc<String>| {
            macro_calls_in_hook.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    )
    .unwrap();
    assert_eq!(direct_calls.load(Ordering::SeqCst), 1);
    assert_eq!(macro_calls.load(Ordering::SeqCst), 1);
    assert_eq!(&*direct.value(), &*macro_flag.value());
}

#[test]
fn typed_flag_factories_preserve_source_values() {
    assert!(bool_flag("bool", true).value().as_ref());
    assert_eq!(
        int_flag("int", BigInt::from(17_u8)).value().as_ref(),
        &BigInt::from(17_u8)
    );
    assert_eq!(*float_flag("float", 1.25).value(), 1.25);
    assert_eq!(&*string_flag("string", "value".to_owned()).value(), "value");
    assert_eq!(&*enum_flag("enum", "strict".to_owned()).value(), "strict");
}
