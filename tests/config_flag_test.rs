use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use jax::_src::config::{
    ConfigHookError, Flag, FlagHook, SourceErrorClass, flag, parse_bool_value,
};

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
    let flag = Flag::new("example", "initial".to_owned());
    let alias = flag.clone();
    assert_eq!(flag.name(), "example");
    assert!(Arc::ptr_eq(&flag.value(), &alias.value()));

    alias._set("updated".to_owned()).unwrap();
    assert_eq!(&*flag.value(), "updated");

    let callback_slot = Arc::new(Mutex::new(None));
    let observed = Arc::new(Mutex::new(Vec::<String>::new()));
    let hook = ReentryHook {
        callback: Arc::clone(&callback_slot),
    };
    let hooked = Flag::with_hook("hooked", "before".to_owned(), hook);
    let reentry = hooked.clone();
    let observed_in_callback = Arc::clone(&observed);
    *callback_slot.lock().unwrap() = Some(Box::new(move |value| {
        observed_in_callback.lock().unwrap().push((*value).clone());
        reentry._set("inner".to_owned())
    }));

    hooked._set("outer".to_owned()).unwrap();
    assert_eq!(&*hooked.value(), "inner");
    assert_eq!(*observed.lock().unwrap(), vec!["outer".to_owned()]);
}

#[test]
fn flag_hook_failure_keeps_new_value_and_aliases_observe_it() {
    let flag = Flag::with_hook("failing", "old".to_owned(), |_value: Arc<String>| {
        Err(ConfigHookError::new("hook failed"))
    });
    let alias = flag.clone();
    let error = flag._set("new".to_owned()).unwrap_err();
    assert_eq!(error.to_string(), "hook failed");
    assert_eq!(&*alias.value(), "new");
}

#[test]
fn flag_bool_is_always_a_typed_base_flag_error_without_side_effects() {
    let hook_calls = Arc::new(AtomicUsize::new(0));
    let hook_calls_in_hook = Arc::clone(&hook_calls);
    let flag = Flag::with_hook("bool", "value".to_owned(), move |_value: Arc<String>| {
        hook_calls_in_hook.fetch_add(1, Ordering::SeqCst);
        Ok(())
    });

    let error = parse_bool_value(&flag).unwrap_err();
    assert_eq!(
        error.to_string(),
        "bool() not supported for instances of type 'Flag' (did you mean to use 'Flag.value' instead?)"
    );
    assert_eq!(error.source_class(), Some(SourceErrorClass::TypeError));
    assert_eq!(hook_calls.load(Ordering::SeqCst), 0);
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
        "value".to_owned(),
    );
    assert_eq!(direct_calls.load(Ordering::SeqCst), 1);

    let macro_calls = Arc::new(AtomicUsize::new(0));
    let macro_name_calls = Arc::clone(&macro_calls);
    let macro_flag = jax::macros::_src::config::flag!(
        {
            macro_name_calls.fetch_add(1, Ordering::SeqCst);
            "macro"
        },
        "value".to_owned()
    );
    assert_eq!(macro_calls.load(Ordering::SeqCst), 1);
    assert_eq!(&*direct.value(), &*macro_flag.value());
}
