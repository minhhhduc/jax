use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use indexmap::IndexMap;

use jax::_src::core::{CoreIrValue, SourceError, SourceErrorClass};
use jax::_src::util::{
    CallableMetadataProvider, CallableWrapsProvider, WrapsAttributeDefault, set_module, wraps,
};

#[derive(Default)]
struct State {
    events: Vec<String>,
    values: HashMap<String, CoreIrValue>,
    fail: Option<(String, SourceErrorClass)>,
    falsey_doc: bool,
    delete_name_after_set: bool,
}

struct Callable {
    role: &'static str,
    state: Arc<Mutex<State>>,
}

impl Callable {
    fn event(&self, event: impl Into<String>) -> Result<(), SourceError> {
        let event = event.into();
        let mut state = self.state.lock().expect("state lock");
        state.events.push(event.clone());
        if let Some((failed, class)) = &state.fail
            && failed == &event
        {
            return Err(SourceError::new(*class, "provider failure"));
        }
        Ok(())
    }

    fn set_value(&self, name: &str, value: CoreIrValue) {
        self.state
            .lock()
            .expect("state lock")
            .values
            .insert(format!("{}:{name}", self.role), value);
    }
}

impl CallableMetadataProvider for Callable {
    fn callable_attribute(&self, name: &str) -> Result<Option<CoreIrValue>, SourceError> {
        self.event(format!("attr:{name}"))?;
        if self.role == "wrapped" && name == "__name__" {
            return Ok(Some(Arc::new("original".to_owned())));
        }
        Ok(None)
    }
}

impl CallableWrapsProvider for Callable {
    fn wraps_get_attribute(
        &self,
        name: &str,
        default: WrapsAttributeDefault,
    ) -> Result<CoreIrValue, SourceError> {
        self.event(format!("get:{name}"))?;
        if self.role == "wrapped" {
            if name == "__doc__" && self.state.lock().expect("state lock").falsey_doc {
                return Ok(Arc::new(String::new()));
            }
            return Ok(match name {
                "__doc__" => Arc::new("original doc".to_owned()),
                "__annotations__" => Arc::new(IndexMap::<String, CoreIrValue>::new()),
                "__module__" => Arc::new("module".to_owned()),
                "__qualname__" => Arc::new("Qualified.original".to_owned()),
                _ => match default {
                    WrapsAttributeDefault::Fallback(value) => value,
                    WrapsAttributeDefault::Doc => Arc::new(String::new()),
                    WrapsAttributeDefault::EmptyDict => {
                        Arc::new(IndexMap::<String, CoreIrValue>::new())
                    }
                    WrapsAttributeDefault::UnknownModule => Arc::new("<unknown module>".to_owned()),
                },
            });
        }
        match name {
            "__name__" => self
                .state
                .lock()
                .expect("state lock")
                .values
                .get("target:__name__")
                .cloned()
                .ok_or_else(|| SourceError::new(SourceErrorClass::AttributeError, "missing")),
            _ => match default {
                WrapsAttributeDefault::Fallback(value) => Ok(value),
                WrapsAttributeDefault::Doc => Ok(Arc::new(String::new())),
                WrapsAttributeDefault::EmptyDict => {
                    Ok(Arc::new(IndexMap::<String, CoreIrValue>::new()))
                }
                WrapsAttributeDefault::UnknownModule => Ok(Arc::new("<unknown module>".to_owned())),
            },
        }
    }

    fn wraps_get_required_attribute(&self, name: &str) -> Result<CoreIrValue, SourceError> {
        self.event(format!("required:{name}"))?;
        self.state
            .lock()
            .expect("state lock")
            .values
            .get(&format!("target:{name}"))
            .cloned()
            .ok_or_else(|| SourceError::new(SourceErrorClass::AttributeError, "missing"))
    }

    fn wraps_update_dict(
        &self,
        _wrapped: &dyn CallableMetadataProvider,
    ) -> Result<(), SourceError> {
        self.event("dict")
    }

    fn wraps_set_attribute(&self, name: &str, value: CoreIrValue) -> Result<(), SourceError> {
        self.event(format!("set:{name}"))?;
        self.set_value(name, value);
        if name == "__name__" && self.state.lock().expect("state lock").delete_name_after_set {
            self.state
                .lock()
                .expect("state lock")
                .values
                .remove("target:__name__");
        }
        Ok(())
    }

    fn wraps_format_name(
        &self,
        _template: &str,
        _name: &CoreIrValue,
    ) -> Result<CoreIrValue, SourceError> {
        self.event("format:name")?;
        Ok(Arc::new("formatted name".to_owned()))
    }

    fn wraps_format_doc(
        &self,
        _template: &str,
        name: &CoreIrValue,
        _doc: &CoreIrValue,
        _kwargs: &IndexMap<String, CoreIrValue>,
    ) -> Result<CoreIrValue, SourceError> {
        self.event("format:doc")?;
        Ok(Arc::new(format!("doc:{}", string_value(name))))
    }

    fn wraps_set_wrapped(
        &self,
        _wrapped: &dyn CallableMetadataProvider,
    ) -> Result<(), SourceError> {
        self.event("set:__wrapped__")
    }
}

fn values() -> (Arc<Callable>, Arc<Callable>, Arc<Mutex<State>>) {
    let state = Arc::new(Mutex::new(State::default()));
    let wrapped = Arc::new(Callable {
        role: "wrapped",
        state: Arc::clone(&state),
    });
    let target = Arc::new(Callable {
        role: "target",
        state: Arc::clone(&state),
    });
    (wrapped, target, state)
}

fn string_value(value: &CoreIrValue) -> &str {
    value.downcast_ref::<String>().expect("string value")
}

#[test]
fn wraps_preserves_source_order_and_target_identity() {
    let (wrapped, target, state) = values();
    let mut kwargs = IndexMap::new();
    kwargs.insert("suffix".to_owned(), Arc::new("!".to_owned()) as CoreIrValue);
    let factory = wraps(
        Arc::clone(&wrapped),
        Some("{fun}".to_owned()),
        Some("{fun}: {doc} {suffix}".to_owned()),
        kwargs,
    );

    let result = factory.apply(Arc::clone(&target)).expect("wraps succeeds");
    assert!(Arc::ptr_eq(&result, &target));
    assert_eq!(
        &state.lock().expect("state lock").events,
        &[
            "attr:__name__",
            "get:__doc__",
            "dict",
            "get:__annotations__",
            "set:__annotations__",
            "format:name",
            "set:__name__",
            "get:__module__",
            "set:__module__",
            "format:doc",
            "set:__doc__",
            "required:__name__",
            "get:__qualname__",
            "set:__qualname__",
            "set:__wrapped__",
        ]
    );
    let state = state.lock().expect("state lock");
    assert_eq!(
        string_value(state.values.get("target:__name__").expect("name")),
        "formatted name"
    );
    assert_eq!(
        string_value(state.values.get("target:__doc__").expect("doc")),
        "doc:original"
    );
}

#[test]
fn wraps_swallows_source_exception_after_partial_mutation() {
    let (wrapped, target, state) = values();
    state.lock().expect("state lock").fail =
        Some(("set:__module__".to_owned(), SourceErrorClass::RuntimeError));
    let result = wraps(Arc::clone(&wrapped), None, None, IndexMap::new())
        .apply(Arc::clone(&target))
        .expect("Exception is swallowed");
    assert!(Arc::ptr_eq(&result, &target));
    let state = state.lock().expect("state lock");
    assert!(state.values.contains_key("target:__annotations__"));
    assert!(state.values.contains_key("target:__name__"));
    assert!(!state.values.contains_key("target:__module__"));
}

#[test]
fn wraps_swallows_runtime_warning_as_source_exception() {
    let (wrapped, target, state) = values();
    state.lock().expect("state lock").fail =
        Some(("format:name".to_owned(), SourceErrorClass::RuntimeWarning));
    let result = wraps(
        Arc::clone(&wrapped),
        Some("{fun}".to_owned()),
        None,
        IndexMap::new(),
    )
    .apply(Arc::clone(&target));
    let result = result.expect("RuntimeWarning is swallowed by source Exception");
    assert!(Arc::ptr_eq(&result, &target));
    assert!(
        !state
            .lock()
            .expect("state lock")
            .values
            .contains_key("target:__name__")
    );
}

#[test]
fn wraps_provider_owns_falsey_doc_and_non_attribute_failures_are_swallowed() {
    let (wrapped, target, state) = values();
    state.lock().expect("state lock").falsey_doc = true;
    let result = wraps(Arc::clone(&wrapped), None, None, IndexMap::new())
        .apply(Arc::clone(&target))
        .expect("falsey doc");
    assert!(Arc::ptr_eq(&result, &target));
    assert_eq!(
        string_value(
            state
                .lock()
                .expect("state lock")
                .values
                .get("target:__doc__")
                .expect("doc")
        ),
        ""
    );

    let (wrapped, target, state) = values();
    state.lock().expect("state lock").fail =
        Some(("get:__doc__".to_owned(), SourceErrorClass::ProviderError));
    let result = wraps(Arc::clone(&wrapped), None, None, IndexMap::new())
        .apply(Arc::clone(&target))
        .expect("provider Exception is swallowed");
    assert!(Arc::ptr_eq(&result, &target));
    assert_eq!(
        &state.lock().expect("state lock").events,
        &["attr:__name__", "get:__doc__"]
    );
}

#[test]
fn wraps_borrowed_provider_forwarding_preserves_identity() {
    let (wrapped, target, _) = values();
    let wrapped_ref = Arc::new(&*wrapped);
    let target_ref = Arc::new(&*target);
    let result = wraps(wrapped_ref, None, None, IndexMap::new())
        .apply(Arc::clone(&target_ref))
        .expect("borrowed provider");
    assert!(Arc::ptr_eq(&result, &target_ref));
}

#[test]
fn wraps_required_name_read_stops_later_qualname_mutation() {
    let (wrapped, target, state) = values();
    state.lock().expect("state lock").delete_name_after_set = true;
    let result = wraps(Arc::clone(&wrapped), None, None, IndexMap::new())
        .apply(Arc::clone(&target))
        .expect("AttributeError is swallowed");
    assert!(Arc::ptr_eq(&result, &target));
    let events = &state.lock().expect("state lock").events;
    assert!(events.contains(&"required:__name__".to_owned()));
    assert!(!events.contains(&"get:__qualname__".to_owned()));
    assert!(!events.contains(&"set:__wrapped__".to_owned()));
}

#[test]
fn wraps_macro_forwards_once_to_the_same_factory() {
    let (wrapped, target, _) = values();
    let factory =
        jax::macros::_src::util::wraps!(Arc::clone(&wrapped), None, None, IndexMap::new(),);
    let result = factory.apply(Arc::clone(&target)).expect("wraps macro");
    assert!(Arc::ptr_eq(&result, &target));
}

#[test]
fn set_module_sets_arbitrary_value_and_preserves_callable_identity() {
    let (_, target, state) = values();
    let module: CoreIrValue = Arc::new(17_u32);
    let result = set_module(Some(Arc::clone(&module)))
        .apply(Arc::clone(&target))
        .expect("set_module succeeds");
    assert!(Arc::ptr_eq(&result, &target));
    let state = state.lock().expect("state lock");
    assert_eq!(state.events, ["set:__module__"]);
    let stored = state.values.get("target:__module__").expect("module");
    assert!(Arc::ptr_eq(stored, &module));
}

#[test]
fn set_module_none_skips_provider_and_preserves_identity() {
    let (_, target, state) = values();
    let result = set_module(None)
        .apply(Arc::clone(&target))
        .expect("set_module None succeeds");
    assert!(Arc::ptr_eq(&result, &target));
    assert!(state.lock().expect("state lock").events.is_empty());
}

#[test]
fn set_module_propagates_provider_failure_and_macro_matches_function() {
    let (_, target, state) = values();
    state.lock().expect("state lock").fail =
        Some(("set:__module__".to_owned(), SourceErrorClass::RuntimeError));
    let error = match set_module(Some(Arc::new("jax.test".to_owned()))).apply(Arc::clone(&target)) {
        Ok(_) => panic!("provider error was swallowed"),
        Err(error) => error,
    };
    assert_eq!(error.class, SourceErrorClass::RuntimeError);

    let (_, macro_target, macro_state) = values();
    let factory = jax::macros::_src::util::set_module!(Some(Arc::new(23_u8) as CoreIrValue));
    let result = factory
        .apply(Arc::clone(&macro_target))
        .expect("set_module macro");
    assert!(Arc::ptr_eq(&result, &macro_target));
    assert_eq!(
        macro_state.lock().expect("state lock").events,
        ["set:__module__"]
    );
}

#[test]
fn set_module_macro_evaluates_module_once() {
    let (_, target, _) = values();
    let target_handle = Arc::clone(&target);
    let evaluations = AtomicUsize::new(0);
    let factory = jax::macros::_src::util::set_module!({
        evaluations.fetch_add(1, Ordering::SeqCst);
        Some(Arc::new(31_u8) as CoreIrValue)
    });
    assert_eq!(evaluations.load(Ordering::SeqCst), 1);
    let result = factory.apply(target).expect("set_module macro");
    assert_eq!(evaluations.load(Ordering::SeqCst), 1);
    assert!(Arc::ptr_eq(&result, &target_handle));
}
