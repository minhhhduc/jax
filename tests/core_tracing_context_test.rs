use std::cell::{Cell, RefCell};
use std::error::Error;
use std::fmt;
use std::rc::Rc;
use std::rc::Weak;
use std::sync::Arc;

use jax::_src::config::{Config, ConfigMetadata, NativeConfigProvider, NativeSlot};
use jax::_src::core::{
    AxisEnvProvider, SourceError, SourceErrorClass, TraceContextError, TraceIntrospectionProvider,
    TraceLeakProvider, TraceStateProvider, TraceWeakRefProvider, tracing_context,
};
use jax::_src::util::{HashProtocol, HashableWrapper};

#[derive(Clone, Debug)]
enum Value {
    Object(Rc<String>),
    ParentProbe(Rc<String>, Rc<ProbeDrop>),
    Weak(Rc<String>),
    WeakRef(Weak<String>),
    None(Rc<()>),
    Leaks(bool),
}

#[derive(Debug)]
struct ProbeDrop {
    events: Rc<RefCell<Vec<&'static str>>>,
}

impl Drop for ProbeDrop {
    fn drop(&mut self) {
        self.events.borrow_mut().push("drop");
    }
}

struct RecursionGuard {
    budget: Rc<RefCell<Option<usize>>>,
    events: Rc<RefCell<Vec<String>>>,
    id: usize,
}

impl Drop for RecursionGuard {
    fn drop(&mut self) {
        self.events.borrow_mut().push(format!("drop:{}", self.id));
        if let Some(budget) = self.budget.borrow_mut().as_mut() {
            *budget += 1;
        }
    }
}

impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Object(left), Self::Object(right)) => left == right,
            (Self::ParentProbe(left, _), Self::ParentProbe(right, _)) => left == right,
            (Self::Object(left), Self::ParentProbe(right, _))
            | (Self::ParentProbe(left, _), Self::Object(right)) => left == right,
            (Self::Weak(left), Self::Weak(right)) => left == right,
            (Self::WeakRef(left), Self::WeakRef(right)) => left.ptr_eq(right),
            (Self::None(left), Self::None(right)) => Rc::ptr_eq(left, right),
            (Self::Leaks(left), Self::Leaks(right)) => left == right,
            _ => false,
        }
    }
}

impl Eq for Value {}

struct NameSizePairs(Vec<(String, i64)>);
struct AxisNames(Vec<String>);

struct AxisSizes {
    values: RefCell<Option<Vec<Value>>>,
    truthy: bool,
    old_env: Weak<String>,
    observations: Rc<RefCell<Vec<bool>>>,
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
    parent_edges: Vec<(Rc<String>, Rc<String>)>,
    parent_sequence: Vec<Option<Rc<String>>>,
    parent_lookup_count: usize,
    parent_fail_after: Option<usize>,
    stack_text: Option<String>,
    introspection_error: Option<SourceErrorClass>,
    axis_names: Rc<Vec<Value>>,
    axis_sizes_truthy: bool,
    axis_query_error: Option<(&'static str, SourceErrorClass)>,
    axis_frame_value: Option<Rc<Value>>,
    last_axis_name: Option<Rc<Value>>,
    axis_replace_env: Option<Value>,
    fail_weak: bool,
    fail_trace_weak: bool,
    fail_weak_equal: bool,
    fail_axis: Option<&'static str>,
    fail_set: Option<usize>,
    check_leaks: bool,
    leaks: bool,
}

struct Provider {
    state: RefCell<ProviderState>,
    probe_order: Rc<RefCell<Vec<&'static str>>>,
    recursion_budget: Rc<RefCell<Option<usize>>>,
    recursion_events: Rc<RefCell<Vec<String>>>,
    next_recursion_id: Cell<usize>,
    axis_lifetime_observations: Rc<RefCell<Vec<bool>>>,
}

impl Provider {
    fn new() -> Self {
        Self {
            state: RefCell::new(ProviderState::default()),
            probe_order: Rc::new(RefCell::new(Vec::new())),
            recursion_budget: Rc::new(RefCell::new(None)),
            recursion_events: Rc::new(RefCell::new(Vec::new())),
            next_recursion_id: Cell::new(0),
            axis_lifetime_observations: Rc::new(RefCell::new(Vec::new())),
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

    fn fail_trace_weak(&self, value: bool) {
        self.state.borrow_mut().fail_trace_weak = value;
    }

    fn fail_weak_equal(&self, value: bool) {
        self.state.borrow_mut().fail_weak_equal = value;
    }

    fn fail_axis(&self, operation: Option<&'static str>) {
        self.state.borrow_mut().fail_axis = operation;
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

    fn set_parent(&self, child: &Value, parent: &Value) {
        let child = value_identity(child);
        let parent = value_identity(parent);
        self.state.borrow_mut().parent_edges.push((child, parent));
    }

    fn set_stack_text(&self, text: impl Into<String>) {
        self.state.borrow_mut().stack_text = Some(text.into());
    }

    fn set_introspection_error(&self, class: Option<SourceErrorClass>) {
        self.state.borrow_mut().introspection_error = class;
    }

    fn set_axis_query(&self, names: Vec<Value>, truthy: bool) {
        let mut state = self.state.borrow_mut();
        state.axis_names = Rc::new(names);
        state.axis_sizes_truthy = truthy;
        state.axis_query_error = None;
    }

    fn set_axis_query_error(&self, operation: Option<&'static str>, class: SourceErrorClass) {
        self.state.borrow_mut().axis_query_error = operation.map(|operation| (operation, class));
    }

    fn set_axis_frame_value(&self, value: Value) {
        self.state.borrow_mut().axis_frame_value = Some(Rc::new(value));
    }

    fn set_axis_replacement(&self, value: Value) {
        self.state.borrow_mut().axis_replace_env = Some(value);
    }

    fn axis_lifetime_observations(&self) -> Vec<bool> {
        self.axis_lifetime_observations.borrow().clone()
    }

    fn clear_axis_lifetime_observations(&self) {
        self.axis_lifetime_observations.borrow_mut().clear();
    }

    fn last_axis_name(&self) -> Option<Value> {
        let handle = {
            let state = self.state.borrow();
            state.last_axis_name.as_ref().map(Rc::clone)
        };
        handle.map(|value| (*value).clone())
    }

    fn axis_error(&self, operation: &'static str) -> Result<(), SourceError> {
        let error = self.state.borrow().axis_query_error;
        match error {
            Some((expected, class)) if expected == operation => {
                Err(SourceError::new(class, "axis query failed"))
            }
            _ => Ok(()),
        }
    }

    fn set_parent_sequence(&self, sequence: Vec<Option<Value>>) {
        let mut state = self.state.borrow_mut();
        state.parent_sequence = sequence
            .into_iter()
            .rev()
            .map(|value| value.map(|value| value_identity(&value)))
            .collect();
        state.parent_lookup_count = 0;
    }

    fn set_parent_fail_after(&self, count: Option<usize>) {
        let mut state = self.state.borrow_mut();
        state.parent_fail_after = count;
        state.parent_lookup_count = 0;
    }

    fn set_recursion_budget(&self, budget: Option<usize>) {
        *self.recursion_budget.borrow_mut() = budget;
        self.recursion_events.borrow_mut().clear();
        self.next_recursion_id.set(0);
    }

    fn recursion_events(&self) -> Vec<String> {
        self.recursion_events.borrow().clone()
    }

    fn recursion_budget(&self) -> Option<usize> {
        *self.recursion_budget.borrow()
    }

    fn probe_order(&self) -> Vec<&'static str> {
        self.probe_order.borrow().clone()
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
        let state = self.state.borrow_mut();
        if state.fail_weak {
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
            | (Value::Object(left), Value::ParentProbe(right, _))
            | (Value::ParentProbe(left, _), Value::Object(right))
            | (Value::ParentProbe(left, _), Value::ParentProbe(right, _))
            | (Value::Weak(left), Value::Weak(right)) => Rc::ptr_eq(left, right),
            (Value::WeakRef(left), Value::WeakRef(right)) => left.ptr_eq(right),
            (Value::None(left), Value::None(right)) => Rc::ptr_eq(left, right),
            _ => false,
        })
    }

    fn none_value(&self) -> Self::Value {
        Value::None(Rc::new(()))
    }
}

impl AxisEnvProvider for Provider {
    type NameSizePairs = NameSizePairs;
    type AxisNames = AxisNames;

    fn extend_pure(
        &self,
        _axis_env: &Self::Value,
        name_size_pairs: &Self::NameSizePairs,
    ) -> Result<Self::Value, Self::Error> {
        self.record(format!("extend_pure:{}", name_size_pairs.0.len()));
        if self.state.borrow().fail_axis == Some("extend_pure") {
            return Err(ProviderError("extend_pure failed"));
        }
        Ok(object("extended"))
    }

    fn add_spmd_axis_names(
        &self,
        _axis_env: &Self::Value,
        axis_names: &Self::AxisNames,
    ) -> Result<Self::Value, Self::Error> {
        self.record(format!("add_spmd:{}", axis_names.0.len()));
        if self.state.borrow().fail_axis == Some("add_spmd") {
            return Err(ProviderError("add_spmd failed"));
        }
        Ok(object("spmd"))
    }

    fn add_explicit_mesh_axis_names(
        &self,
        _axis_env: &Self::Value,
        axis_names: &Self::AxisNames,
    ) -> Result<Self::Value, Self::Error> {
        self.record(format!("add_explicit:{}", axis_names.0.len()));
        if self.state.borrow().fail_axis == Some("add_explicit") {
            return Err(ProviderError("add_explicit failed"));
        }
        Ok(object("explicit"))
    }

    fn remove_explicit_mesh_axis_names(
        &self,
        _axis_env: &Self::Value,
        axis_names: &Self::AxisNames,
    ) -> Result<Self::Value, Self::Error> {
        self.record(format!("remove_explicit:{}", axis_names.0.len()));
        if self.state.borrow().fail_axis == Some("remove_explicit") {
            return Err(ProviderError("remove_explicit failed"));
        }
        Ok(object("removed"))
    }
}

impl jax::_src::core::AxisEnvIntrospectionProvider for Provider {
    type AxisSizes = AxisSizes;

    fn axis_sizes(&self, _axis_env: &Self::Value) -> Result<Self::AxisSizes, SourceError> {
        self.record("axis_sizes");
        self.axis_error("attribute")?;
        let axis_env = value_identity(_axis_env);
        let replacement = self.state.borrow_mut().axis_replace_env.take();
        if let Some(replacement) = replacement {
            let (old_global, old_local) = {
                let mut state = self.state.borrow_mut();
                let old_global = std::mem::replace(&mut state.globals[2], replacement);
                let old_local = std::mem::replace(&mut state.locals[2], NativeSlot::Unset);
                (old_global, old_local)
            };
            drop(old_global);
            drop(old_local);
        }
        let (axis_names, truthy) = {
            let state = self.state.borrow();
            (Rc::clone(&state.axis_names), state.axis_sizes_truthy)
        };
        Ok(AxisSizes {
            values: RefCell::new(Some((*axis_names).clone())),
            truthy,
            old_env: Rc::downgrade(&axis_env),
            observations: Rc::clone(&self.axis_lifetime_observations),
        })
    }

    fn axis_sizes_truthy(&self, axis_sizes: &Self::AxisSizes) -> Result<bool, SourceError> {
        self.record("axis_sizes_truthy");
        self.axis_error("truthy")?;
        axis_sizes
            .observations
            .borrow_mut()
            .push(axis_sizes.old_env.upgrade().is_some());
        Ok(axis_sizes.truthy)
    }

    fn axis_sizes_keys(
        &self,
        axis_sizes: &Self::AxisSizes,
    ) -> Result<Vec<Self::Value>, SourceError> {
        self.record("axis_sizes_keys");
        self.axis_error("keys")?;
        axis_sizes
            .observations
            .borrow_mut()
            .push(axis_sizes.old_env.upgrade().is_some());
        axis_sizes
            .values
            .borrow_mut()
            .take()
            .ok_or_else(|| SourceError::new(SourceErrorClass::RuntimeError, "keys consumed"))
    }

    fn axis_size(
        &self,
        _axis_env: &Self::Value,
        axis_name: &Self::Value,
    ) -> Result<Self::Value, SourceError> {
        self.record("axis_size");
        self.axis_error("size")?;
        let axis_name = axis_name.clone();
        self.state.borrow_mut().last_axis_name = Some(Rc::new(axis_name));
        let frame = self.state.borrow().axis_frame_value.as_ref().map(Rc::clone);
        Ok(frame
            .map(|frame| (*frame).clone())
            .unwrap_or_else(|| object("axis-size")))
    }
}

impl TraceWeakRefProvider for Provider {
    fn trace_weak_ref(&self, trace: &Self::Value) -> Result<Self::Value, Self::Error> {
        self.record("trace_weak_ref");
        if self.state.borrow().fail_trace_weak {
            return Err(ProviderError("trace weakref failed"));
        }
        match trace {
            Value::Object(value) => Ok(Value::WeakRef(Rc::downgrade(value))),
            _ => Err(ProviderError("not an object")),
        }
    }

    fn weak_ref_equal(&self, left: &Self::Value, right: &Self::Value) -> Result<bool, Self::Error> {
        self.record("weak_equal");
        if self.state.borrow().fail_weak_equal {
            return Err(ProviderError("weak equality failed"));
        }
        Ok(match (left, right) {
            (Value::WeakRef(left), Value::WeakRef(right)) => left.ptr_eq(right),
            _ => false,
        })
    }
}

impl TraceIntrospectionProvider for Provider {
    type TraceRecursionGuard = RecursionGuard;

    fn trace_recursion_enter(&self) -> Result<Self::TraceRecursionGuard, SourceError> {
        let id = self.next_recursion_id.get();
        self.next_recursion_id.set(id + 1);
        self.recursion_events
            .borrow_mut()
            .push(format!("enter:{id}"));
        let mut budget = self.recursion_budget.borrow_mut();
        if let Some(remaining) = budget.as_mut() {
            if *remaining == 0 {
                return Err(SourceError::new(
                    SourceErrorClass::RecursionError,
                    "maximum recursion depth exceeded",
                ));
            }
            *remaining -= 1;
        }
        drop(budget);
        Ok(RecursionGuard {
            budget: Rc::clone(&self.recursion_budget),
            events: Rc::clone(&self.recursion_events),
            id,
        })
    }

    fn trace_parent_lookup(&self, trace: &Self::Value) -> Result<Self::Value, SourceError> {
        self.probe_order.borrow_mut().push("lookup");
        self.record("parent_lookup");
        if let Some(class) = self.state.borrow().introspection_error {
            return Err(SourceError::new(class, "trace introspection failed"));
        }
        let identity = value_identity(trace);
        let parent = {
            let mut state = self.state.borrow_mut();
            let lookup_count = state.parent_lookup_count;
            state.parent_lookup_count += 1;
            if state.parent_fail_after == Some(lookup_count) {
                return Err(SourceError::new(
                    SourceErrorClass::RuntimeError,
                    "trace parent lookup failed",
                ));
            }
            state.parent_sequence.pop().or_else(|| {
                state
                    .parent_edges
                    .iter()
                    .find(|(child, _)| Rc::ptr_eq(child, &identity))
                    .map(|(_, parent)| Some(Rc::clone(parent)))
            })
        };
        let Some(parent) = parent.flatten() else {
            return Err(SourceError::new(
                SourceErrorClass::AttributeError,
                "parent_trace unavailable",
            ));
        };
        Ok(Value::ParentProbe(
            parent,
            Rc::new(ProbeDrop {
                events: Rc::clone(&self.probe_order),
            }),
        ))
    }

    fn trace_stack_str(&self, stack: &[Self::Value]) -> Result<String, SourceError> {
        if let Some(text) = self.state.borrow().stack_text.clone() {
            return Ok(text);
        }
        Ok(format!(
            "[{}]",
            stack.iter().map(value_name).collect::<Vec<_>>().join(", ")
        ))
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
            Value::WeakRef(value) => Ok(value.upgrade().map(Value::Object)),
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

fn value_identity(value: &Value) -> Rc<String> {
    match value {
        Value::Object(value) => Rc::clone(value),
        Value::ParentProbe(value, guard) => {
            let _ = guard;
            Rc::clone(value)
        }
        _ => panic!("expected trace object"),
    }
}

fn value_name(value: &Value) -> String {
    value_identity(value).as_str().to_owned()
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
            "trace_weak_ref",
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
    let mut manager = jax::macros::_src::core::set_current_trace!(context.clone(), trace.clone());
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
    let trace = object("leaky");
    let mut manager = jax::_src::core::set_current_trace(context.clone(), trace.clone(), true);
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
fn set_current_trace_clones_share_trace_attribute_deletion() {
    let (provider, context, eval, _) = context();
    provider.set_check_leaks(true);
    let mut manager = jax::_src::core::set_current_trace(context.clone(), object("trace"), true);
    let mut alias = manager.clone();
    manager.enter().unwrap();
    manager.exit(None, None, None).unwrap();
    assert_eq!(context.trace().unwrap(), eval);
    let error = alias.exit(None, None, None).unwrap_err();
    assert_eq!(
        error.to_string(),
        "'SetCurrentTraceContextManager' object has no attribute 'trace'"
    );
}

#[test]
fn set_current_trace_drops_last_strong_trace_before_weak_deref() {
    let (provider, context, eval, _) = context();
    provider.set_check_leaks(true);
    let mut manager = jax::_src::core::set_current_trace(context.clone(), object("trace"), true);
    manager.enter().unwrap();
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
            "trace_weak_ref",
            "deref",
        ]
    );
}

#[test]
fn set_current_trace_preserves_trace_when_leak_weakref_fails() {
    let (provider, context, eval, _) = context();
    provider.set_check_leaks(true);
    let mut manager = jax::_src::core::set_current_trace(context.clone(), object("leaky"), true);
    manager.enter().unwrap();
    provider.fail_trace_weak(true);

    assert!(manager.exit(None, None, None).is_err());
    assert_eq!(context.trace().unwrap(), eval);

    // The failed provider operation occurred before source `del self.trace`;
    // a retry therefore still reaches the leak-checking path.
    provider.fail_trace_weak(false);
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
fn axis_context_managers_delegate_optional_none_and_restore_alias_state() {
    let (provider, context, _, axis) = context();
    let names = vec!["a".to_owned(), "b".to_owned()];

    provider.clear_events();
    let mut extend = jax::macros::_src::core::extend_axis_env_nd!(
        context.clone(),
        NameSizePairs(vec![("a".to_owned(), 2_i64)])
    );
    extend.enter().unwrap();
    assert_eq!(context.axis_env().unwrap(), object("extended"));
    assert_eq!(
        provider.events(),
        ["get:2", "extend_pure:1", "set:2:value", "get:2"]
    );
    extend.exit().unwrap();
    assert_eq!(context.axis_env().unwrap(), axis);

    provider.clear_events();
    let mut spmd = jax::_src::core::add_spmd_axis_names(context.clone(), None);
    spmd.enter().unwrap();
    assert_eq!(provider.events(), ["get:2"]);
    spmd.exit().unwrap();

    provider.clear_events();
    let mut explicit = jax::macros::_src::core::add_explicit_mesh_axis_names!(
        context.clone(),
        Some(AxisNames(names.to_vec()))
    );
    explicit.enter().unwrap();
    assert_eq!(context.axis_env().unwrap(), object("explicit"));
    explicit.exit().unwrap();

    provider.clear_events();
    let mut remove = jax::macros::_src::core::remove_explicit_mesh_axis_names!(
        context.clone(),
        Some(AxisNames(names))
    );
    remove.enter().unwrap();
    assert_eq!(context.axis_env().unwrap(), object("removed"));
    remove.exit().unwrap();
    assert_eq!(context.axis_env().unwrap(), axis);

    provider.fail_axis(Some("extend_pure"));
    let mut failed =
        jax::_src::core::extend_axis_env_nd(context.clone(), NameSizePairs(Vec::new()));
    assert!(failed.enter().is_err());
    provider.fail_axis(None);
    failed.exit().unwrap();
    assert_eq!(context.axis_env().unwrap(), axis);
}

#[test]
fn axis_context_manager_clone_aliases_share_previous_and_missing_errors_are_named() {
    let (_provider, context, _, _) = context();
    let mut manager = jax::_src::core::add_spmd_axis_names(
        context.clone(),
        Some(AxisNames(vec!["axis".to_owned()])),
    );
    manager.enter().unwrap();
    let mut alias = manager.clone();
    context.set_axis_env(object("replacement")).unwrap();
    alias.enter().unwrap();
    manager.exit().unwrap();
    assert_eq!(context.axis_env().unwrap(), object("replacement"));
    alias.exit().unwrap();
    assert_eq!(context.axis_env().unwrap(), object("replacement"));

    let mut missing = jax::_src::core::remove_explicit_mesh_axis_names(context, None);
    let error = missing.exit().unwrap_err();
    assert_eq!(
        error.to_string(),
        "'RemoveExplicitMeshAxisNamesContextManager' object has no attribute 'prev'"
    );
}

#[test]
fn opaque_trace_state_reads_twice_and_delegates_weak_equality() {
    let (provider, context, eval, _) = context();
    provider.clear_events();
    let opaque = jax::macros::_src::core::get_opaque_trace_state!(&context).unwrap();
    assert_eq!(provider.events(), ["get:1", "get:1", "trace_weak_ref"]);
    let clone = opaque.clone();
    assert!(opaque.same(&clone).unwrap());
    assert_eq!(provider.events().last().unwrap(), "weak_equal");

    let replacement = object("replacement");
    context.set_trace(Some(replacement)).unwrap();
    let other = jax::_src::core::get_opaque_trace_state(&context, Some(&eval)).unwrap();
    assert!(!opaque.same(&other).unwrap());

    provider.fail_weak_equal(true);
    assert!(opaque.same(&other).is_err());
    provider.fail_weak_equal(false);

    context.reset().unwrap();
    assert!(opaque.same(&opaque).unwrap());
}

#[test]
fn opaque_trace_state_rejects_empty_trace_and_direct_helpers_ignore_arguments() {
    let (provider, context, _, _) = context();
    context.set_trace(None).unwrap();
    provider.clear_events();
    let error = jax::macros::_src::core::get_opaque_trace_state!(&context, None)
        .err()
        .expect("empty trace must reject opaque state");
    assert!(error.to_string().is_empty());
    assert_eq!(provider.events(), ["get:1"]);

    context.set_trace(None).unwrap();
    assert!(jax::macros::_src::core::trace_state_clean!(&context).unwrap());
    let current = jax::macros::_src::core::unsafe_get_current_trace!(&context).unwrap();
    assert!(matches!(current, Value::None(_)));
    let top = jax::macros::_src::core::find_top_trace!(&context, "ignored").unwrap();
    assert_eq!(top, current);
}

#[test]
fn opaque_trace_state_constructor_alias_setter_and_hash_protocol() {
    let (provider, context, eval, _) = context();
    let first_ref = provider.trace_weak_ref(&eval).unwrap();
    let second_value = object("second");
    let second_ref = provider.trace_weak_ref(&second_value).unwrap();
    let state =
        jax::macros::_src::core::opaque_trace_state!(Arc::clone(&provider), first_ref.clone());
    let alias = state.clone();
    let other = jax::_src::core::OpaqueTraceState::new(Arc::clone(&provider), first_ref);
    assert!(state.source_identity(&alias));
    assert!(!state.source_identity(&other));
    assert!(state.same(&other).unwrap());

    alias.set_trace_ref(second_ref);
    assert!(!state.same(&other).unwrap());
    let error = state.source_hash().unwrap_err();
    assert_eq!(error.class, jax::_src::core::SourceErrorClass::TypeError);
    assert_eq!(error.message, "unhashable type: 'OpaqueTraceState'");
    let left = HashableWrapper::from_value(state.clone());
    let right = HashableWrapper::from_value(state.clone());
    assert_eq!(left.source_hash().unwrap(), right.source_hash().unwrap());

    // The explicit constructor is independent from the context query but
    // still uses the same provider-defined weak-reference equality.
    let queried = jax::_src::core::get_opaque_trace_state(&context, None).unwrap();
    assert!(!state.same(&queried).unwrap());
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

#[test]
fn unsafe_trace_stack_preserves_recursive_order_getter_lifetimes_and_attr_errors() {
    let (provider, context, _, _) = context();
    let root = object("root");
    let parent = object("parent");
    let child = object("child");
    provider.set_parent(&child, &parent);
    provider.set_parent(&parent, &root);
    provider.clear_events();

    let stack = jax::_src::core::unsafe_get_trace_stack(&context, &child).unwrap();
    assert_eq!(
        stack.iter().map(value_name).collect::<Vec<_>>(),
        ["root", "parent", "child"]
    );
    assert_eq!(
        provider
            .events()
            .into_iter()
            .filter(|event| event == "parent_lookup")
            .count(),
        5
    );
    // The first hasattr result is gone before the second getter.  The two
    // second-getter values remain alive in the returned stack until it drops.
    assert_eq!(
        provider.probe_order(),
        [
            "lookup", "drop", "lookup", "lookup", "drop", "lookup", "lookup"
        ]
    );
    drop(stack);
    assert_eq!(
        provider.probe_order(),
        [
            "lookup", "drop", "lookup", "lookup", "drop", "lookup", "lookup", "drop", "drop"
        ]
    );

    let missing = jax::macros::_src::core::unsafe_get_trace_stack!(&context, &root).unwrap();
    assert_eq!(missing.iter().map(value_name).collect::<Vec<_>>(), ["root"]);
}

#[test]
fn unsafe_trace_stack_uses_provider_recursion_policy_and_attr_errors() {
    let (provider, context, _, _) = context();
    let trace = object("trace");
    provider.set_introspection_error(Some(SourceErrorClass::RuntimeError));
    let error = jax::_src::core::unsafe_get_trace_stack(&context, &trace).unwrap_err();
    assert!(matches!(
        error,
        TraceContextError::Source(SourceError {
            class: SourceErrorClass::RuntimeError,
            ..
        })
    ));

    provider.set_introspection_error(None);
    provider.set_parent_sequence(vec![
        Some(trace.clone()),
        Some(trace.clone()),
        Some(trace.clone()),
        Some(trace.clone()),
        None,
    ]);
    provider.set_recursion_budget(Some(4));
    provider.clear_events();
    let stack = jax::macros::_src::core::unsafe_get_trace_stack!(&context, &trace).unwrap();
    assert_eq!(
        stack.iter().map(value_name).collect::<Vec<_>>(),
        ["trace", "trace", "trace"]
    );
    assert_eq!(provider.recursion_budget(), Some(4));
    assert!(
        !provider
            .events()
            .iter()
            .any(|event| event == "same_identity")
    );
    assert_eq!(
        provider.recursion_events(),
        [
            "enter:0", "enter:1", "enter:2", "drop:2", "drop:1", "drop:0"
        ]
    );

    provider.set_parent_sequence(vec![Some(trace.clone()), Some(trace.clone())]);
    provider.set_parent_fail_after(Some(2));
    provider.set_recursion_budget(None);
    let error = jax::_src::core::unsafe_get_trace_stack(&context, &trace).unwrap_err();
    assert!(matches!(
        error,
        TraceContextError::Source(SourceError {
            class: SourceErrorClass::RuntimeError,
            ..
        })
    ));
    assert_eq!(
        provider.recursion_events(),
        ["enter:0", "enter:1", "drop:1", "drop:0"]
    );

    provider.set_parent_sequence(vec![
        Some(trace.clone()),
        Some(trace.clone()),
        Some(trace.clone()),
        Some(trace.clone()),
    ]);
    provider.set_parent_fail_after(None);
    provider.set_recursion_budget(Some(2));
    let error = jax::macros::_src::core::unsafe_get_trace_stack!(&context, &trace).unwrap_err();
    assert!(matches!(
        error,
        TraceContextError::Source(SourceError {
            class: SourceErrorClass::RecursionError,
            ..
        })
    ));
    assert_eq!(provider.recursion_budget(), Some(2));
    assert_eq!(
        provider.recursion_events(),
        ["enter:0", "enter:1", "enter:2", "drop:1", "drop:0"]
    );
}

#[test]
fn unsafe_trace_marker_queries_use_provider_str_and_function_macro_parity() {
    let (provider, context, _, _) = context();
    let trace = object("custom-trace");
    context.set_trace(Some(trace)).unwrap();

    provider.set_stack_text("['custom DynamicJaxprTrace text']");
    assert!(jax::_src::core::unsafe_am_i_under_a_jit(&context).unwrap());
    provider.set_stack_text("['BatchTrace']");
    assert!(jax::macros::_src::core::unsafe_am_i_under_a_vmap!(&context).unwrap());
    provider.set_stack_text("['custom trace']");
    assert!(!jax::macros::_src::core::unsafe_am_i_under_a_jit!(&context).unwrap());
}

#[test]
fn axis_queries_preserve_read_order_one_shot_keys_and_opaque_identity() {
    let (provider, context, _, _) = context();
    let first = object("first-axis");
    let second = object("second-axis");
    let frame = object("frame");
    provider.set_axis_query(vec![first.clone(), second.clone()], true);
    provider.set_axis_frame_value(frame.clone());

    provider.clear_events();
    assert!(jax::_src::core::nonempty_axis_env(&context).unwrap());
    assert_eq!(
        provider.events(),
        ["get:2", "axis_sizes", "axis_sizes_truthy"]
    );

    provider.clear_events();
    let names = jax::macros::_src::core::unsafe_get_axis_names!(&context).unwrap();
    assert_eq!(names.len(), 2);
    assert!(provider.same_identity(&names[0], &first).unwrap());
    assert!(provider.same_identity(&names[1], &second).unwrap());
    assert_eq!(
        provider.events(),
        [
            "get:2",
            "axis_sizes",
            "axis_sizes_keys",
            "same_identity",
            "same_identity"
        ]
    );

    provider.clear_events();
    let axis_name = object("requested-axis");
    let result = jax::_src::core::axis_frame(&context, &axis_name).unwrap();
    assert!(provider.same_identity(&result, &frame).unwrap());
    assert!(
        provider
            .last_axis_name()
            .is_some_and(|name| provider.same_identity(&name, &axis_name).unwrap())
    );
    assert_eq!(
        provider.events(),
        ["get:2", "axis_size", "same_identity", "same_identity"]
    );
}

#[test]
fn axis_queries_preserve_truthiness_short_circuit_and_source_errors() {
    let (provider, context, _, _) = context();
    provider.set_axis_query(vec![object("axis")], false);
    provider.clear_events();
    assert!(!jax::macros::_src::core::nonempty_axis_env!(&context).unwrap());
    assert_eq!(
        provider.events(),
        ["get:2", "axis_sizes", "axis_sizes_truthy"]
    );

    provider.set_axis_query_error(Some("attribute"), SourceErrorClass::AttributeError);
    provider.clear_events();
    let error = jax::_src::core::unsafe_get_axis_names(&context).unwrap_err();
    assert!(matches!(
        error,
        TraceContextError::Source(SourceError {
            class: SourceErrorClass::AttributeError,
            ..
        })
    ));
    assert_eq!(provider.events(), ["get:2", "axis_sizes"]);

    provider.set_axis_query(vec![object("axis")], true);
    provider.set_axis_query_error(Some("truthy"), SourceErrorClass::RuntimeError);
    provider.clear_events();
    let error = jax::_src::core::nonempty_axis_env(&context).unwrap_err();
    assert!(matches!(
        error,
        TraceContextError::Source(SourceError {
            class: SourceErrorClass::RuntimeError,
            ..
        })
    ));
    assert_eq!(
        provider.events(),
        ["get:2", "axis_sizes", "axis_sizes_truthy"]
    );

    provider.set_axis_query_error(Some("keys"), SourceErrorClass::TypeError);
    provider.clear_events();
    let error = jax::macros::_src::core::unsafe_get_axis_names!(&context).unwrap_err();
    assert!(matches!(
        error,
        TraceContextError::Source(SourceError {
            class: SourceErrorClass::TypeError,
            ..
        })
    ));
    assert_eq!(
        provider.events(),
        ["get:2", "axis_sizes", "axis_sizes_keys"]
    );

    provider.set_axis_query_error(Some("size"), SourceErrorClass::KeyError);
    provider.clear_events();
    let error = jax::macros::_src::core::axis_frame!(&context, &object("axis")).unwrap_err();
    assert!(matches!(
        error,
        TraceContextError::Source(SourceError {
            class: SourceErrorClass::KeyError,
            ..
        })
    ));
    assert_eq!(provider.events(), ["get:2", "axis_size"]);
}

#[test]
fn axis_env_attribute_scope_releases_old_environment_before_callbacks() {
    let (provider, context, _, _) = context();
    context.set_axis_env(object("current")).unwrap();
    provider.set_axis_query(vec![object("axis")], true);
    provider.set_axis_replacement(object("replacement"));
    provider.clear_axis_lifetime_observations();
    assert!(jax::_src::core::nonempty_axis_env(&context).unwrap());
    assert_eq!(provider.axis_lifetime_observations(), [false]);

    provider.set_axis_replacement(object("replacement-2"));
    provider.clear_axis_lifetime_observations();
    let names = jax::macros::_src::core::unsafe_get_axis_names!(&context).unwrap();
    assert_eq!(names.len(), 1);
    assert_eq!(provider.axis_lifetime_observations(), [false]);
}
