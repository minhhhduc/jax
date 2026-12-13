use std::cell::RefCell;
use std::error::Error;
use std::fmt;
use std::rc::Rc;
use std::sync::Arc;

use jax::_src::config::{Config, ConfigMetadata, NativeConfigProvider, NativeSlot};
use jax::_src::core::{TraceLeakProvider, TraceStateProvider, tracing_context};

#[derive(Clone, Debug, Eq, PartialEq)]
enum Value {
    Object(Rc<String>),
    Weak(Rc<String>),
    None(Rc<()>),
    Leaks(bool),
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ProviderError(&'static str);

impl fmt::Display for ProviderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

impl Error for ProviderError {}

#[derive(Default)]
struct ProviderState {
    globals: Vec<Value>,
    locals: Vec<NativeSlot<Value>>,
    names: Vec<String>,
    metadata: Vec<ConfigMetadata>,
    events: Vec<String>,
    fail_weak: bool,
    weak_ref_calls: usize,
    fail_weak_call: Option<usize>,
    fail_set: Option<usize>,
    check_leaks: bool,
    leaks: bool,
}

struct Provider {
    state: RefCell<ProviderState>,
}

impl Provider {
    fn new() -> Self {
        Self {
            state: RefCell::new(ProviderState::default()),
        }
    }

    fn clear_events(&self) {
        self.state.borrow_mut().events.clear();
    }

    fn events(&self) -> Vec<String> {
        self.state.borrow().events.clone()
    }

    fn fail_weak(&self, value: bool) {
        self.state.borrow_mut().fail_weak = value;
    }

    fn fail_weak_call(&self, call: Option<usize>) {
        self.state.borrow_mut().fail_weak_call = call;
    }

    fn fail_set(&self, id: Option<usize>) {
        self.state.borrow_mut().fail_set = id;
    }

    fn set_check_leaks(&self, value: bool) {
        self.state.borrow_mut().check_leaks = value;
    }

    fn set_leaks(&self, value: bool) {
        self.state.borrow_mut().leaks = value;
    }

    fn record(&self, event: impl Into<String>) {
        self.state.borrow_mut().events.push(event.into());
    }
}

impl NativeConfigProvider for Provider {
    type Value = Value;
    type Id = usize;
    type Error = ProviderError;

    fn register(
        &self,
        name: &str,
        default: Self::Value,
        metadata: ConfigMetadata,
    ) -> Result<Self::Id, Self::Error> {
        let mut state = self.state.borrow_mut();
        let id = state.globals.len();
        state.names.push(name.to_owned());
        state.metadata.push(metadata);
        state.globals.push(default);
        state.locals.push(NativeSlot::Unset);
        state.events.push(format!("register:{name}"));
        Ok(id)
    }

    fn is_none(&self, value: &Self::Value) -> bool {
        matches!(value, Value::None(_))
    }

    fn get(&self, id: Self::Id) -> Result<Self::Value, Self::Error> {
        self.record(format!("get:{id}"));
        let state = self.state.borrow();
        Ok(match &state.locals[id] {
            NativeSlot::Unset => state.globals[id].clone(),
            NativeSlot::Value(value) => value.clone(),
        })
    }

    fn get_global(&self, id: Self::Id) -> Result<Self::Value, Self::Error> {
        Ok(self.state.borrow().globals[id].clone())
    }

    fn get_local(&self, id: Self::Id) -> Result<NativeSlot<Self::Value>, Self::Error> {
        Ok(self.state.borrow().locals[id].clone())
    }

    fn set_global(&self, id: Self::Id, value: Self::Value) -> Result<(), Self::Error> {
        self.state.borrow_mut().globals[id] = value;
        Ok(())
    }

    fn set_local(&self, id: Self::Id, value: NativeSlot<Self::Value>) -> Result<(), Self::Error> {
        let label = match value {
            NativeSlot::Unset => "unset",
            NativeSlot::Value(_) => "value",
        };
        let mut state = self.state.borrow_mut();
        state.events.push(format!("set:{id}:{label}"));
        if state.fail_set == Some(id) {
            return Err(ProviderError("set_local failed"));
        }
        state.locals[id] = value;
        Ok(())
    }

    fn swap_local(
        &self,
        id: Self::Id,
        value: NativeSlot<Self::Value>,
    ) -> Result<NativeSlot<Self::Value>, Self::Error> {
        Ok(std::mem::replace(
            &mut self.state.borrow_mut().locals[id],
            value,
        ))
    }

    fn jit_configs(&self) -> Result<Vec<Self::Value>, Self::Error> {
        Ok(Vec::new())
    }
    fn jit_config_names(&self) -> Result<Vec<String>, Self::Error> {
        Ok(Vec::new())
    }
    fn trace_context(&self) -> Result<Vec<Self::Value>, Self::Error> {
        Ok(Vec::new())
    }
    fn trace_context_names(&self) -> Result<Vec<String>, Self::Error> {
        Ok(Vec::new())
    }
    fn jaxpr_eqn_ctx_vals(&self) -> Result<Vec<Self::Value>, Self::Error> {
        Ok(Vec::new())
    }
    fn jaxpr_eqn_ctx_names(&self) -> Result<Vec<String>, Self::Error> {
        Ok(Vec::new())
    }
    fn swap_local_jaxpr_eqn_ctx(
        &self,
        _values: &[NativeSlot<Self::Value>],
    ) -> Result<Vec<NativeSlot<Self::Value>>, Self::Error> {
        Ok(Vec::new())
    }
    fn set_local_jaxpr_eqn_ctx(
        &self,
        _values: &[NativeSlot<Self::Value>],
    ) -> Result<(), Self::Error> {
        Ok(())
    }
}

impl TraceStateProvider for Provider {
    fn weak_ref(&self, value: &Self::Value) -> Result<Self::Value, Self::Error> {
        self.record("weak_ref");
        let mut state = self.state.borrow_mut();
        state.weak_ref_calls += 1;
        if state.fail_weak || state.fail_weak_call == Some(state.weak_ref_calls) {
            return Err(ProviderError("weakref failed"));
        }
        drop(state);
        match value {
            Value::Object(value) => Ok(Value::Weak(Rc::clone(value))),
            _ => Err(ProviderError("not an object")),
        }
    }

    fn same_identity(&self, left: &Self::Value, right: &Self::Value) -> Result<bool, Self::Error> {
        self.record("same_identity");
        Ok(match (left, right) {
            (Value::Object(left), Value::Object(right))
            | (Value::Weak(left), Value::Weak(right)) => Rc::ptr_eq(left, right),
            (Value::None(left), Value::None(right)) => Rc::ptr_eq(left, right),
            _ => false,
        })
    }

    fn none_value(&self) -> Self::Value {
        Value::None(Rc::new(()))
    }
}

impl TraceLeakProvider for Provider {
    fn check_tracer_leaks_enabled(&self) -> Result<bool, Self::Error> {
        self.record("check_leaks");
        Ok(self.state.borrow().check_leaks)
    }

    fn invalidate_trace(&self, _trace: &Self::Value) -> Result<(), Self::Error> {
        self.record("invalidate");
        Ok(())
    }

    fn dereference_weak(&self, weak: &Self::Value) -> Result<Option<Self::Value>, Self::Error> {
        self.record("deref");
        match weak {
            Value::Weak(value) => Ok(Some(Value::Object(Rc::clone(value)))),
            _ => Ok(None),
        }
    }

    fn find_leaked_tracers(&self, _live_trace: &Self::Value) -> Result<Self::Value, Self::Error> {
        self.record("find_leaks");
        Ok(Value::Leaks(self.state.borrow().leaks))
    }

    fn value_truthy(&self, value: &Self::Value) -> Result<bool, Self::Error> {
        self.record("truthy");
        match value {
            Value::Leaks(value) => Ok(*value),
            _ => Err(ProviderError("invalid leak value")),
        }
    }

    fn leaked_tracer_error(
        &self,
        _live_trace: &Self::Value,
        _leaked_tracers: &Self::Value,
    ) -> Result<String, Self::Error> {
        self.record("leak_error");
        Ok("leaked tracers".to_owned())
    }
}

fn object(name: &str) -> Value {
    Value::Object(Rc::new(name.to_owned()))
}

#[allow(clippy::arc_with_non_send_sync)]
fn context() -> (
    Arc<Provider>,
    jax::_src::core::TracingContext<Provider>,
    Value,
    Value,
) {
    let provider = Arc::new(Provider::new());
    let config = Config::new(Arc::clone(&provider));
    let eval = object("eval");
    let axis = object("axis");
    let context = tracing_context(&config, eval.clone(), axis.clone()).unwrap();
    (provider, context, eval, axis)
}

#[test]
fn context_defaults_metadata_aliases_and_identity_short_circuit() {
    let (provider, context, eval, axis) = context();
    assert!(matches!(context.trace().unwrap(), Value::Object(_)));
    assert!(context.is_top_level().unwrap());
    assert!(!context.is_empty().unwrap());
    assert!(context.trace_state_strong_ref().value().unwrap() == eval);
    assert_eq!(context.axis_env().unwrap(), axis);
    assert_eq!(context.trace_state().name(), "trace_state");
    assert_eq!(
        context.trace_state_strong_ref().name(),
        "trace_state_strong_ref"
    );
    assert_eq!(context.axis_env_state().name(), "axis_env_state");
    let metadata = provider.state.borrow().metadata.clone();
    assert!(metadata[0].include_in_jit_key);
    assert!(!metadata[0].include_in_trace_context);
    assert_eq!(metadata[1], ConfigMetadata::default());
    assert!(metadata[2].include_in_jit_key);
    assert!(metadata[2].include_in_trace_context);

    let config = Config::new(Arc::clone(&provider));
    let fresh = tracing_context(&config, object("eval-2"), object("axis-2")).unwrap();
    let clone = fresh.clone();
    clone.set_trace(None).unwrap();
    assert!(fresh.is_empty().unwrap());
    assert!(!fresh.is_top_level().unwrap());
}

#[test]
fn context_set_trace_and_reset_preserve_order_and_unset_distinction() {
    let (provider, context, _, _) = context();
    let replacement = object("replacement");
    provider.clear_events();
    context.set_trace(Some(replacement)).unwrap();
    assert_eq!(
        provider.events(),
        ["set:1:value", "weak_ref", "set:0:value"]
    );

    provider.clear_events();
    context.set_trace(None).unwrap();
    assert_eq!(provider.events(), ["set:1:value", "set:0:value"]);
    assert!(context.is_empty().unwrap());

    provider.clear_events();
    context.reset().unwrap();
    assert_eq!(
        provider.events(),
        ["set:0:unset", "set:1:unset", "set:2:unset"]
    );
    assert!(!context.is_empty().unwrap());
}

#[test]
fn context_treats_native_none_as_source_none_and_restores_saved_trace() {
    let (provider, context, _, _) = context();
    let saved = context.trace().unwrap();
    let native_none = Value::None(Rc::new(()));
    provider.clear_events();
    context.set_trace(Some(native_none.clone())).unwrap();
    assert_eq!(provider.events(), ["set:1:value", "set:0:value"]);
    let state = provider.state.borrow();
    let strong = match &state.locals[1] {
        NativeSlot::Value(Value::None(value)) => Rc::clone(value),
        other => panic!("unexpected strong trace slot: {other:?}"),
    };
    let weak = match &state.locals[0] {
        NativeSlot::Value(Value::None(value)) => Rc::clone(value),
        other => panic!("unexpected weak trace slot: {other:?}"),
    };
    assert!(Rc::ptr_eq(&strong, &weak));
    drop(state);

    context.set_trace(None).unwrap();
    provider.clear_events();
    context.set_trace(Some(saved)).unwrap();
    assert_eq!(
        provider.events(),
        ["set:1:value", "weak_ref", "set:0:value"]
    );
    assert!(!context.is_empty().unwrap());
}

#[test]
fn context_preserves_partial_state_when_weakref_fails() {
    let (provider, context, _, _) = context();
    provider.clear_events();
    provider.fail_weak(true);
    let error = context.set_trace(Some(object("replacement"))).unwrap_err();
    assert_eq!(error.to_string(), "native config provider: weakref failed");
    assert_eq!(provider.events(), ["set:1:value", "weak_ref"]);
}

#[test]
fn take_current_trace_enters_returns_previous_and_restores_on_exit() {
    let (provider, context, eval, _) = context();
    let mut manager = jax::macros::_src::core::take_current_trace!(context.clone());
    let previous = manager.enter().unwrap();
    assert_eq!(previous, Some(eval.clone()));
    assert!(context.is_empty().unwrap());
    manager.exit(None, None, None).unwrap();
    assert_eq!(context.trace().unwrap(), eval);
    assert!(provider.events().iter().any(|event| event == "weak_ref"));
}

#[test]
fn take_current_trace_repeated_enter_exit_and_clone_alias_previous_state() {
    let (_, context, _, _) = context();
    let replacement = object("replacement");
    let mut manager = jax::_src::core::take_current_trace(context.clone());
    assert!(manager.enter().unwrap().is_some());
    context.set_trace(Some(replacement.clone())).unwrap();
    assert_eq!(manager.enter().unwrap(), Some(replacement.clone()));
    manager.exit(None, None, None).unwrap();
    assert_eq!(context.trace().unwrap(), replacement);
    manager
        .exit(
            Some(&Value::None(Rc::new(()))),
            Some(&Value::None(Rc::new(()))),
            None,
        )
        .unwrap();
    assert_eq!(context.trace().unwrap(), replacement);

    let mut alias = manager.clone();
    context.set_trace(None).unwrap();
    alias.exit(None, None, None).unwrap();
    assert!(!context.is_empty().unwrap());
}

#[test]
fn take_current_trace_clones_share_mutable_previous_slot() {
    let (_, context, eval, _) = context();
    let replacement = object("replacement");
    let mut manager = jax::_src::core::take_current_trace(context.clone());
    manager.enter().unwrap();
    context.set_trace(Some(replacement.clone())).unwrap();
    let mut alias = manager.clone();
    alias.enter().unwrap();
    manager.exit(None, None, None).unwrap();
    assert_eq!(context.trace().unwrap(), replacement);
    assert_ne!(context.trace().unwrap(), eval);
}

#[test]
fn set_current_trace_restores_before_optional_leak_checks_in_source_order() {
    let (provider, context, eval, _) = context();
    provider.set_check_leaks(true);
    let trace = object("set-trace");
    let mut manager =
        jax::macros::_src::core::set_current_trace!(context.clone(), trace.clone(), true);
    manager.enter().unwrap();
    assert_eq!(context.trace().unwrap(), trace);
    provider.clear_events();
    manager.exit(None, None, None).unwrap();
    let events = provider.events();
    assert_eq!(context.trace().unwrap(), eval);
    assert_eq!(
        events,
        [
            "set:1:value",
            "weak_ref",
            "set:0:value",
            "check_leaks",
            "invalidate",
            "weak_ref",
            "deref",
            "find_leaks",
            "truthy",
        ]
    );
}

#[test]
fn set_current_trace_does_not_probe_leaks_when_disabled_and_clone_prev_aliases() {
    let (provider, context, eval, _) = context();
    let trace = object("set-trace");
    let mut manager = jax::_src::core::set_current_trace(context.clone(), trace.clone(), false);
    manager.enter().unwrap();
    let mut alias = manager.clone();
    let replacement = object("replacement");
    context.set_trace(Some(replacement.clone())).unwrap();
    alias.enter().unwrap();
    manager.exit(None, None, None).unwrap();
    assert_eq!(context.trace().unwrap(), replacement);
    manager.exit(None, None, None).unwrap();
    assert_eq!(context.trace().unwrap(), replacement);
    assert_ne!(context.trace().unwrap(), eval);
    assert!(!provider.events().iter().any(|event| event == "check_leaks"));
}

#[test]
fn set_current_trace_leak_error_consumes_trace_and_preserves_restore() {
    let (provider, context, eval, _) = context();
    provider.set_check_leaks(true);
    provider.set_leaks(true);
    let mut manager = jax::_src::core::set_current_trace(context.clone(), object("leaky"), true);
    manager.enter().unwrap();
    let error = manager.exit(None, None, None).unwrap_err();
    assert_eq!(error.to_string(), "leaked tracers");
    assert_eq!(context.trace().unwrap(), eval);
    let missing = manager.exit(None, None, None).unwrap_err();
    assert_eq!(
        missing.to_string(),
        "'SetCurrentTraceContextManager' object has no attribute 'trace'"
    );
}

#[test]
fn set_current_trace_preserves_trace_when_leak_weakref_fails() {
    let (provider, context, eval, _) = context();
    provider.set_check_leaks(true);
    let mut manager = jax::_src::core::set_current_trace(context.clone(), object("leaky"), true);
    manager.enter().unwrap();
    provider.fail_weak_call(Some(4));

    assert!(manager.exit(None, None, None).is_err());
    assert_eq!(context.trace().unwrap(), eval);

    // The failed provider operation occurred before source `del self.trace`;
    // a retry therefore still reaches the leak-checking path.
    provider.fail_weak_call(None);
    manager.exit(None, None, None).unwrap();
}

#[test]
fn axis_env_clean_and_reset_helpers_preserve_source_order() {
    let (provider, context, eval, axis) = context();

    provider.clear_events();
    assert_eq!(jax::_src::core::get_axis_env(&context).unwrap(), axis);
    assert_eq!(provider.events(), ["get:2"]);

    context.set_trace(None).unwrap();
    provider.clear_events();
    assert!(jax::macros::_src::core::trace_state_clean!(&context).unwrap());
    assert_eq!(provider.events(), ["get:1"]);

    let replacement = object("replacement");
    context.set_trace(Some(replacement)).unwrap();
    provider.clear_events();
    assert!(!jax::_src::core::trace_state_clean(&context).unwrap());
    assert_eq!(provider.events(), ["get:1", "get:1", "same_identity"]);

    provider.clear_events();
    assert!(!jax::macros::_src::core::reset_trace_state!(&context).unwrap());
    assert_eq!(
        provider.events(),
        [
            "get:1",
            "same_identity",
            "set:0:unset",
            "set:1:unset",
            "set:2:unset"
        ]
    );
    assert_eq!(context.trace().unwrap(), eval);

    provider.clear_events();
    assert!(jax::_src::core::reset_trace_state(&context).unwrap());
    assert_eq!(
        provider.events(),
        ["get:1", "same_identity", "get:2", "same_identity"]
    );
}

#[test]
fn take_current_trace_reports_missing_previous_and_preserves_partial_failures() {
    let (provider, context, eval, _) = context();
    let mut manager = jax::_src::core::take_current_trace(context.clone());
    let error = manager.exit(None, None, None).unwrap_err();
    assert_eq!(
        error.to_string(),
        "'TakeCurrentTraceContextManager' object has no attribute 'prev'"
    );

    provider.fail_set(Some(0));
    assert!(manager.enter().is_err());
    assert!(context.is_empty().unwrap());
    provider.fail_set(None);
    manager.exit(None, None, None).unwrap();
    assert_eq!(context.trace().unwrap(), eval);

    manager.enter().unwrap();
    provider.fail_set(Some(0));
    assert!(manager.exit(None, None, None).is_err());
    assert_eq!(context.trace().unwrap(), eval);
}

#[test]
fn take_current_trace_constructor_macro_evaluates_context_once() {
    let (_, context, _, _) = context();
    let calls = Rc::new(RefCell::new(0_usize));
    let calls_for_expr = Rc::clone(&calls);
    let mut manager = jax::macros::_src::core::take_current_trace!({
        *calls_for_expr.borrow_mut() += 1;
        context.clone()
    });
    assert_eq!(*calls.borrow(), 1);
    manager.enter().unwrap();
    manager.exit(None, None, None).unwrap();
}
