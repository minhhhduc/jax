use std::cell::RefCell;
use std::error::Error;
use std::fmt;
use std::rc::Rc;
use std::sync::{Arc, Mutex, RwLock};

use indexmap::IndexMap;
use jax::_src::config::{Config, ConfigMetadata, NativeConfigProvider, NativeSlot};
use jax::_src::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, Effects, Jaxpr, JaxprConstructionRuntime,
    JaxprParams, Primitive, PrimitiveBindValueProvider, PrimitiveRef, SourceError,
    SourceErrorClass, TraceBase, TraceContextError, TraceDispatchOwner, TraceLeakProvider,
    TraceOwner, TraceRef, TracingContext, trace_stage_value,
};
use jax::_src::linear_util::{DebugInfo, ResultPaths};

fn params() -> JaxprParams {
    Arc::new(RwLock::new(IndexMap::new()))
}

struct DispatchOwner {
    base: TraceBase<Self>,
    events: Rc<RefCell<Vec<String>>>,
    expected_params: Rc<RefCell<Option<JaxprParams>>>,
}

impl TraceOwner for DispatchOwner {
    fn trace_base(&self) -> &TraceBase<Self> {
        &self.base
    }

    fn source_type_repr(&self) -> String {
        "<class 'tests.DispatchTrace'>".to_owned()
    }
}

impl TraceDispatchOwner for DispatchOwner {
    type Value = Rc<String>;

    fn stage_value(&self, value: Self::Value) -> Result<Self::Value, jax::_src::core::SourceError> {
        self.events.borrow_mut().push("stage".to_owned());
        // Re-enter the concrete trace handle while the dispatch is active.
        assert!(self.trace_base().weak().upgrade().is_some());
        Ok(value)
    }

    fn process_primitive(
        &self,
        primitive: &Primitive,
        tracers: &[Self::Value],
        params: JaxprParams,
    ) -> Result<Self::Value, jax::_src::core::SourceError> {
        assert!(
            self.expected_params
                .borrow()
                .as_ref()
                .is_some_and(|expected| Arc::ptr_eq(expected, &params))
        );
        self.events
            .borrow_mut()
            .push(format!("primitive:{}:{}", primitive.repr(), tracers.len()));
        Ok(tracers[0].clone())
    }

    fn process_custom_jvp_call(
        &self,
        primitive: &Primitive,
        fun: Self::Value,
        jvp: Self::Value,
        tracers: &[Self::Value],
        symbolic_zeros: bool,
    ) -> Result<Self::Value, jax::_src::core::SourceError> {
        self.events.borrow_mut().push(format!(
            "jvp:{}:{}:{}:{}:{}",
            primitive.repr(),
            fun.as_str(),
            jvp.as_str(),
            tracers.len(),
            symbolic_zeros
        ));
        Ok(fun)
    }

    fn process_custom_vjp_call(
        &self,
        primitive: &Primitive,
        fun: Self::Value,
        fwd: Self::Value,
        bwd: Self::Value,
        tracers: &[Self::Value],
        out_trees: Self::Value,
        symbolic_zeros: bool,
    ) -> Result<Self::Value, jax::_src::core::SourceError> {
        self.events.borrow_mut().push(format!(
            "vjp:{}:{}:{}:{}:{}:{}:{}",
            primitive.repr(),
            fun.as_str(),
            fwd.as_str(),
            bwd.as_str(),
            tracers.len(),
            out_trees.as_str(),
            symbolic_zeros
        ));
        Ok(bwd)
    }
}

fn value(text: &str) -> Rc<String> {
    Rc::new(text.to_owned())
}

#[test]
fn dispatch_forwards_non_send_values_and_parameter_identity() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let expected_params = Rc::new(RefCell::new(None));
    let trace: TraceRef<DispatchOwner> = TraceRef::new_cyclic(|weak| DispatchOwner {
        base: TraceBase::new(weak),
        events: Rc::clone(&events),
        expected_params: Rc::clone(&expected_params),
    });
    let params = params();
    *expected_params.borrow_mut() = Some(Arc::clone(&params));
    let primitive = Primitive::new("dispatch");
    let tracer = value("tracer");
    let tracers = [Rc::clone(&tracer)];

    let staged = trace.stage_value(Rc::clone(&tracer)).unwrap();
    assert!(Rc::ptr_eq(&staged, &tracer));
    let processed = jax::macros::_src::core::trace_process_primitive!(
        &trace,
        &primitive,
        &tracers,
        Arc::clone(&params)
    )
    .unwrap();
    assert!(Rc::ptr_eq(&processed, &tracer));
    let jvp = jax::macros::_src::core::trace_process_custom_jvp_call!(
        &trace,
        &primitive,
        value("fun"),
        value("jvp"),
        &tracers,
        true
    )
    .unwrap();
    assert_eq!(jvp.as_str(), "fun");
    let vjp = jax::macros::_src::core::trace_process_custom_vjp_call!(
        &trace,
        &primitive,
        value("fun"),
        value("fwd"),
        value("bwd"),
        &tracers,
        value("trees"),
        false
    )
    .unwrap();
    assert_eq!(vjp.as_str(), "bwd");

    assert_eq!(
        events.borrow().as_slice(),
        [
            "stage",
            "primitive:dispatch:1",
            "jvp:dispatch:fun:jvp:1:true",
            "vjp:dispatch:fun:fwd:bwd:1:trees:false",
        ]
    );
}

struct DefaultDispatchOwner {
    base: TraceBase<Self>,
}

impl TraceOwner for DefaultDispatchOwner {
    fn trace_base(&self) -> &TraceBase<Self> {
        &self.base
    }

    fn source_type_repr(&self) -> String {
        "<class 'tests.DefaultDispatchTrace'>".to_owned()
    }
}

impl TraceDispatchOwner for DefaultDispatchOwner {
    type Value = Rc<String>;
}

#[test]
fn default_dispatch_methods_preserve_source_errors() {
    let trace: TraceRef<DefaultDispatchOwner> = TraceRef::new_cyclic(|weak| DefaultDispatchOwner {
        base: TraceBase::new(weak),
    });
    let primitive = Primitive::new("default");
    let tracers = [value("tracer")];
    let params = params();

    let stage = trace.stage_value(value("value")).unwrap_err();
    assert_eq!(stage.class, SourceErrorClass::NotImplementedError);
    assert_eq!(stage.message, "must override");
    let primitive_error = trace
        .process_primitive(&primitive, &tracers, params.clone())
        .unwrap_err();
    assert_eq!(primitive_error.class, SourceErrorClass::NotImplementedError);
    assert_eq!(primitive_error.message, "must override");
    let jvp = trace
        .process_custom_jvp_call(&primitive, value("fun"), value("jvp"), &tracers, true)
        .unwrap_err();
    assert_eq!(
        jvp.message,
        "<class 'tests.DefaultDispatchTrace'> must override process_custom_jvp_call to handle custom_jvp primitives"
    );
    let vjp = trace
        .process_custom_vjp_call(
            &primitive,
            value("fun"),
            value("fwd"),
            value("bwd"),
            &tracers,
            value("trees"),
            false,
        )
        .unwrap_err();
    assert_eq!(
        vjp.message,
        "<class 'tests.DefaultDispatchTrace'> must override process_custom_vjp_call to handle custom_vjp primitives"
    );
}

#[test]
fn dispatch_function_and_bang_forms_share_single_evaluation() {
    let trace: TraceRef<DispatchOwner> = TraceRef::new_cyclic(|weak| DispatchOwner {
        base: TraceBase::new(weak),
        events: Rc::new(RefCell::new(Vec::new())),
        expected_params: Rc::new(RefCell::new(None)),
    });
    let primitive = Primitive::new("once");
    let value_calls = Rc::new(RefCell::new(0_usize));
    let value_calls_for_expr = Rc::clone(&value_calls);
    let value_result = trace_stage_value(&trace, {
        *value_calls_for_expr.borrow_mut() += 1;
        value("one")
    })
    .unwrap();
    assert_eq!(value_result.as_str(), "one");
    assert_eq!(*value_calls.borrow(), 1);

    let macro_calls = Rc::new(RefCell::new(0_usize));
    let macro_calls_for_expr = Rc::clone(&macro_calls);
    let macro_result = jax::macros::_src::core::trace_stage_value!(&trace, {
        *macro_calls_for_expr.borrow_mut() += 1;
        value("macro")
    })
    .unwrap();
    assert_eq!(macro_result.as_str(), "macro");
    assert_eq!(*macro_calls.borrow(), 1);
    let _ = primitive;
}

struct CoreDispatchOwner {
    base: TraceBase<Self>,
    calls: Arc<Mutex<Vec<String>>>,
}

impl TraceOwner for CoreDispatchOwner {
    fn trace_base(&self) -> &TraceBase<Self> {
        &self.base
    }
}

impl TraceDispatchOwner for CoreDispatchOwner {
    type Value = CoreIrValue;

    fn process_primitive(
        &self,
        primitive: &Primitive,
        tracers: &[Self::Value],
        _params: JaxprParams,
    ) -> Result<Self::Value, jax::_src::core::SourceError> {
        self.calls
            .lock()
            .expect("core dispatch lock poisoned")
            .push(format!("{}:{}", primitive.repr(), tracers.len()));
        Ok(Arc::clone(&tracers[0]))
    }
}

#[derive(Debug)]
struct ContextError;

impl fmt::Display for ContextError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("context provider error")
    }
}

impl Error for ContextError {}

#[derive(Default)]
struct ContextProvider {
    values: Mutex<Vec<CoreIrValue>>,
    events: Arc<Mutex<Vec<String>>>,
    fail_set: Mutex<bool>,
    fail_canonicalize: Mutex<bool>,
    fail_source_type: Mutex<bool>,
}

impl ContextProvider {
    fn event(&self, event: impl Into<String>) {
        self.events
            .lock()
            .expect("context events lock poisoned")
            .push(event.into());
    }

    fn snapshot_is_none(&self) -> Vec<bool> {
        self.values
            .lock()
            .expect("context values lock poisoned")
            .iter()
            .map(Self::value_is_none)
            .collect()
    }

    fn value_is_none(value: &CoreIrValue) -> bool {
        value.downcast_ref::<Option<()>>().is_some()
    }
}

impl NativeConfigProvider for ContextProvider {
    type Value = CoreIrValue;
    type Id = usize;
    type Error = ContextError;

    fn register(
        &self,
        name: &str,
        default: Self::Value,
        _metadata: ConfigMetadata,
    ) -> Result<Self::Id, Self::Error> {
        let mut values = self.values.lock().expect("context values lock poisoned");
        let id = values.len();
        values.push(default);
        self.event(format!("register:{name}:{id}"));
        Ok(id)
    }

    fn is_none(&self, value: &Self::Value) -> bool {
        Self::value_is_none(value)
    }

    fn get(&self, id: Self::Id) -> Result<Self::Value, Self::Error> {
        Ok(self.values.lock().expect("context values lock poisoned")[id].clone())
    }

    fn get_global(&self, id: Self::Id) -> Result<Self::Value, Self::Error> {
        self.get(id)
    }

    fn get_local(&self, id: Self::Id) -> Result<NativeSlot<Self::Value>, Self::Error> {
        Ok(NativeSlot::Value(
            self.values.lock().expect("context values lock poisoned")[id].clone(),
        ))
    }

    fn set_global(&self, id: Self::Id, value: Self::Value) -> Result<(), Self::Error> {
        let mut values = self.values.lock().expect("context values lock poisoned");
        values[id] = value;
        Ok(())
    }

    fn set_local(&self, id: Self::Id, value: NativeSlot<Self::Value>) -> Result<(), Self::Error> {
        if *self.fail_set.lock().expect("context failure lock poisoned") {
            return Err(ContextError);
        }
        let value = match value {
            NativeSlot::Unset => Arc::new(None::<()>) as CoreIrValue,
            NativeSlot::Value(value) => value,
        };
        let label = if Self::value_is_none(&value) {
            "none"
        } else {
            "value"
        };
        self.event(format!("set:{id}:{label}"));
        self.set_global(id, value)
    }

    fn swap_local(
        &self,
        id: Self::Id,
        value: NativeSlot<Self::Value>,
    ) -> Result<NativeSlot<Self::Value>, Self::Error> {
        let old = self.get_local(id)?;
        self.set_local(id, value)?;
        Ok(old)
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

impl PrimitiveBindValueProvider for ContextProvider {
    fn canonicalize_value(&self, value: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
        self.event("canonicalize");
        if *self
            .fail_canonicalize
            .lock()
            .expect("canonicalize failure lock poisoned")
        {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "canonicalization provider failed",
            ));
        }
        Ok(Arc::clone(value))
    }

    fn source_type_name(&self, _value: &CoreIrValue) -> Result<String, SourceError> {
        if *self
            .fail_source_type
            .lock()
            .expect("source type failure lock poisoned")
        {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "type diagnostic failed",
            ));
        }
        Ok("i64".to_owned())
    }

    fn apply_mesh_rules(
        &self,
        _primitive: &Primitive,
        value: CoreIrValue,
        aval: AbstractValueRef,
        _skip_canonicalization: bool,
    ) -> Result<(CoreIrValue, AbstractValueRef), SourceError> {
        self.event("mesh");
        Ok((value, aval))
    }

    fn validate_canonical_value(&self, _value: &CoreIrValue) -> Result<(), SourceError> {
        self.event("validate");
        Ok(())
    }
}

impl jax::_src::core::TraceStateProvider for ContextProvider {
    fn weak_ref(&self, value: &Self::Value) -> Result<Self::Value, Self::Error> {
        Ok(Arc::clone(value))
    }

    fn same_identity(&self, left: &Self::Value, right: &Self::Value) -> Result<bool, Self::Error> {
        Ok(Arc::ptr_eq(left, right))
    }

    fn none_value(&self) -> Self::Value {
        Arc::new(None::<()>) as CoreIrValue
    }
}

impl jax::_src::core::TraceWeakRefProvider for ContextProvider {
    fn trace_weak_ref(&self, trace: &Self::Value) -> Result<Self::Value, Self::Error> {
        Ok(Arc::clone(trace))
    }

    fn weak_ref_equal(&self, left: &Self::Value, right: &Self::Value) -> Result<bool, Self::Error> {
        Ok(Arc::ptr_eq(left, right))
    }
}

impl TraceLeakProvider for ContextProvider {
    fn check_tracer_leaks_enabled(&self) -> Result<bool, Self::Error> {
        Ok(false)
    }

    fn invalidate_trace(&self, _trace: &Self::Value) -> Result<(), Self::Error> {
        Ok(())
    }

    fn dereference_weak(&self, weak: &Self::Value) -> Result<Option<Self::Value>, Self::Error> {
        Ok(Some(Arc::clone(weak)))
    }

    fn find_leaked_tracers(&self, _live_trace: &Self::Value) -> Result<Self::Value, Self::Error> {
        Ok(Arc::new(None::<()>) as CoreIrValue)
    }

    fn value_truthy(&self, value: &Self::Value) -> Result<bool, Self::Error> {
        Ok(!Self::value_is_none(value))
    }

    fn leaked_tracer_error(
        &self,
        _live_trace: &Self::Value,
        _leaked_tracers: &Self::Value,
    ) -> Result<String, Self::Error> {
        Ok("leaked tracers".to_owned())
    }
}

struct NoChecks;

impl JaxprConstructionRuntime for NoChecks {
    fn enable_checks(&self) -> bool {
        false
    }
}

#[test]
fn primitive_bind_with_trace_dispatches_canonical_core_values() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CoreIrError>();

    let provider = Arc::new(ContextProvider::default());
    let config = Config::new(Arc::clone(&provider));
    let context_trace: CoreIrValue = Arc::new(None::<()>);
    let context = TracingContext::new(&config, Arc::clone(&context_trace), context_trace).unwrap();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let trace: TraceRef<CoreDispatchOwner> = TraceRef::new_cyclic(|weak| CoreDispatchOwner {
        base: TraceBase::new(weak),
        calls: Arc::clone(&calls),
    });
    let primitive = Primitive::new("trace_add");
    let reference = PrimitiveRef::from(&primitive);
    let lax_reference = jax::_src::lax::lax::add_p().clone();
    let value: CoreIrValue = Arc::new(7_i64);
    let args = [Arc::clone(&value)];
    let avals: Vec<AbstractValueRef> = Vec::new();

    let direct = primitive
        .bind_with_trace(&trace, &context, &args, &avals, params())
        .unwrap();
    let through_ref = reference
        .bind_with_trace(&trace, &context, &args, &avals, params())
        .unwrap();
    let through_lax = lax_reference
        .bind_with_trace(&trace, &context, &args, &avals, params())
        .unwrap();

    assert!(Arc::ptr_eq(&direct, &value));
    assert!(Arc::ptr_eq(&through_ref, &value));
    assert!(Arc::ptr_eq(&through_lax, &value));
    assert_eq!(
        calls
            .lock()
            .expect("core dispatch lock poisoned")
            .as_slice(),
        ["trace_add:1", "trace_add:1", "add:1"]
    );
}

#[test]
fn primitive_bind_discovers_and_canonicalizes_through_current_context() {
    let provider = Arc::new(ContextProvider::default());
    let config = Config::new(Arc::clone(&provider));
    let none: CoreIrValue = Arc::new(None::<()>);
    let context = TracingContext::new(&config, Arc::clone(&none), Arc::clone(&none)).unwrap();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let trace: TraceRef<CoreDispatchOwner> = TraceRef::new_cyclic(|weak| CoreDispatchOwner {
        base: TraceBase::new(weak),
        calls: Arc::clone(&calls),
    });
    context
        .set_trace(Some(Arc::new(trace.clone()) as CoreIrValue))
        .unwrap();

    let primitive = Primitive::new("bind");
    let reference = PrimitiveRef::from(&primitive);
    let value: CoreIrValue = Arc::new(11_i64);
    let args = [Arc::clone(&value)];
    let direct = primitive
        .bind::<ContextProvider, CoreDispatchOwner, ContextProvider>(
            &context,
            provider.as_ref(),
            &args,
            params(),
        )
        .unwrap();
    let through_ref = reference
        .bind::<ContextProvider, CoreDispatchOwner, ContextProvider>(
            &context,
            provider.as_ref(),
            &args,
            params(),
        )
        .unwrap();
    let through_macro: Result<CoreIrValue, TraceContextError<ContextError>> = jax::macros::_src::core::primitive_bind!(
        &primitive,
        &context,
        provider.as_ref(),
        &args,
        params();
        ContextProvider,
        CoreDispatchOwner,
        ContextProvider
    );

    assert!(Arc::ptr_eq(&direct, &value));
    assert!(Arc::ptr_eq(&through_ref, &value));
    assert!(Arc::ptr_eq(&through_macro.unwrap(), &value));
    assert_eq!(
        calls
            .lock()
            .expect("core dispatch lock poisoned")
            .as_slice(),
        ["bind:1", "bind:1", "bind:1"]
    );

    *provider
        .fail_canonicalize
        .lock()
        .expect("canonicalize failure lock poisoned") = true;
    let argument_error = primitive
        .bind::<ContextProvider, CoreDispatchOwner, ContextProvider>(
            &context,
            provider.as_ref(),
            &args,
            params(),
        )
        .unwrap_err();
    let argument_source = match argument_error {
        TraceContextError::Source(source) => source,
        other => panic!("unexpected argument error: {other}"),
    };
    assert!(
        argument_source
            .message
            .contains("Error interpreting argument to bind as a JAX value.")
    );
    assert!(argument_source.message.contains("type i64"));
    assert!(argument_source.message.contains("position 0"));
    assert_eq!(
        argument_source
            .source()
            .expect("contextual source cause missing")
            .to_string(),
        "canonicalization provider failed"
    );
    *provider
        .fail_canonicalize
        .lock()
        .expect("canonicalize failure lock poisoned") = false;

    *provider
        .fail_source_type
        .lock()
        .expect("source type failure lock poisoned") = true;
    let type_error = primitive
        .bind::<ContextProvider, CoreDispatchOwner, ContextProvider>(
            &context,
            provider.as_ref(),
            &[Arc::new(vec![1_i64]) as CoreIrValue],
            params(),
        )
        .unwrap_err();
    match type_error {
        TraceContextError::Source(source) => {
            assert_eq!(source.class, SourceErrorClass::TypeError);
            assert_eq!(source.message, "type diagnostic failed");
        }
        other => panic!("unexpected type diagnostic error: {other}"),
    }
    *provider
        .fail_source_type
        .lock()
        .expect("source type failure lock poisoned") = false;

    context
        .set_trace(Some(Arc::new(7_i64) as CoreIrValue))
        .unwrap();
    let error = primitive
        .bind::<ContextProvider, CoreDispatchOwner, ContextProvider>(
            &context,
            provider.as_ref(),
            &args,
            params(),
        )
        .unwrap_err();
    assert!(matches!(
        error,
        TraceContextError::Source(source) if source.class == SourceErrorClass::TypeError
    ));
    provider
        .events
        .lock()
        .expect("context events lock poisoned")
        .clear();
    context.set_trace(None).unwrap();
    let empty_error = primitive
        .bind::<ContextProvider, CoreDispatchOwner, ContextProvider>(
            &context,
            provider.as_ref(),
            &args,
            params(),
        )
        .unwrap_err();
    match empty_error {
        TraceContextError::Source(source) => {
            assert_eq!(source.class, SourceErrorClass::AttributeError);
            assert_eq!(
                source.message,
                "'NoneType' object has no attribute 'process_primitive'"
            );
        }
        other => panic!("unexpected empty-trace error: {other}"),
    }
    assert_eq!(
        provider
            .events
            .lock()
            .expect("context events lock poisoned")
            .as_slice(),
        [
            "set:1:none",
            "set:0:none",
            "canonicalize",
            "mesh",
            "validate",
            "set:1:none",
            "set:0:none",
            "set:1:none",
            "set:0:none",
        ]
    );

    let high = Jaxpr::new_normal(
        &NoChecks,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Effects::new(),
        Some(DebugInfo::new("test", "test", None, ResultPaths::Unknown)),
        true,
        None,
    )
    .unwrap();
    let mut high_params = IndexMap::new();
    high_params.insert("jaxpr".to_owned(), Arc::new(high) as CoreIrValue);
    let high_params = Arc::new(RwLock::new(high_params));
    provider
        .events
        .lock()
        .expect("context events lock poisoned")
        .clear();
    let high_error = primitive
        .bind::<ContextProvider, CoreDispatchOwner, ContextProvider>(
            &context,
            provider.as_ref(),
            &args,
            high_params,
        )
        .unwrap_err();
    match high_error {
        TraceContextError::Source(source) => {
            assert_eq!(source.class, SourceErrorClass::AttributeError);
            assert_eq!(
                source.message,
                "'NoneType' object has no attribute 'requires_low'"
            );
        }
        other => panic!("unexpected high empty-trace error: {other}"),
    }
    assert_eq!(
        provider
            .events
            .lock()
            .expect("context events lock poisoned")
            .as_slice(),
        [
            "canonicalize",
            "mesh",
            "validate",
            "set:1:none",
            "set:0:none",
            "set:1:none",
            "set:0:none",
        ]
    );
}

#[test]
fn primitive_bind_preserves_source_phase_order_and_restores_trace() {
    let provider = Arc::new(ContextProvider::default());
    let config = Config::new(Arc::clone(&provider));
    let none: CoreIrValue = Arc::new(None::<()>);
    let context = TracingContext::new(&config, Arc::clone(&none), Arc::clone(&none)).unwrap();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let trace: TraceRef<CoreDispatchOwner> = TraceRef::new_cyclic(|weak| CoreDispatchOwner {
        base: TraceBase::new(weak),
        calls,
    });
    let trace_value: CoreIrValue = Arc::new(trace.clone());
    context.set_trace(Some(Arc::clone(&trace_value))).unwrap();
    provider
        .events
        .lock()
        .expect("context events lock poisoned")
        .clear();

    let value: CoreIrValue = Arc::new(13_i64);
    let primitive = Primitive::new("phase");
    primitive
        .bind::<ContextProvider, CoreDispatchOwner, ContextProvider>(
            &context,
            provider.as_ref(),
            &[value],
            params(),
        )
        .unwrap();
    assert_eq!(
        provider
            .events
            .lock()
            .expect("context events lock poisoned")
            .as_slice(),
        [
            "canonicalize",
            "mesh",
            "validate",
            "set:1:none",
            "set:0:none",
            "set:1:value",
            "set:0:value",
        ]
    );
    let restored = context.trace().unwrap();
    assert!(Arc::ptr_eq(&restored, &trace_value));
}

#[test]
fn primitive_bind_restores_trace_when_lowering_fails() {
    let provider = Arc::new(ContextProvider::default());
    let config = Config::new(Arc::clone(&provider));
    let none: CoreIrValue = Arc::new(None::<()>);
    let context = TracingContext::new(&config, Arc::clone(&none), Arc::clone(&none)).unwrap();
    let trace: TraceRef<CoreDispatchOwner> = TraceRef::new_cyclic(|weak| CoreDispatchOwner {
        base: TraceBase::new(weak),
        calls: Arc::new(Mutex::new(Vec::new())),
    });
    let trace_value: CoreIrValue = Arc::new(trace.clone());
    context.set_trace(Some(Arc::clone(&trace_value))).unwrap();
    let high = Jaxpr::new_normal(
        &NoChecks,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Effects::new(),
        Some(DebugInfo::new("test", "test", None, ResultPaths::Unknown)),
        true,
        None,
    )
    .unwrap();
    let mut high_params = IndexMap::new();
    high_params.insert("jaxpr".to_owned(), Arc::new(high) as CoreIrValue);
    let high_params = Arc::new(RwLock::new(high_params));
    let primitive = Primitive::new("high_bind");
    let error = primitive
        .bind::<ContextProvider, CoreDispatchOwner, ContextProvider>(
            &context,
            provider.as_ref(),
            &[Arc::new(17_i64) as CoreIrValue],
            high_params,
        )
        .unwrap_err();
    assert!(matches!(error, TraceContextError::Core(_)));
    let restored = context.trace().unwrap();
    assert!(Arc::ptr_eq(&restored, &trace_value));
}

#[test]
fn high_bind_scopes_and_restores_current_trace_context() {
    let provider = Arc::new(ContextProvider::default());
    let config = Config::new(Arc::clone(&provider));
    let initial_trace: CoreIrValue = Arc::new(None::<()>);
    let context = TracingContext::new(
        &config,
        Arc::clone(&initial_trace),
        Arc::clone(&initial_trace),
    )
    .unwrap();
    let trace: TraceRef<CoreDispatchOwner> = TraceRef::new_cyclic(|weak| CoreDispatchOwner {
        base: TraceBase::new(weak),
        calls: Arc::new(Mutex::new(Vec::new())),
    });
    let primitive = Primitive::new("high");
    let high = Jaxpr::new_normal(
        &NoChecks,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Effects::new(),
        Some(DebugInfo::new("test", "test", None, ResultPaths::Unknown)),
        true,
        None,
    )
    .unwrap();
    let mut high_params = IndexMap::new();
    high_params.insert("jaxpr".to_owned(), Arc::new(high) as CoreIrValue);
    let high_params = Arc::new(RwLock::new(high_params));
    let args = [Arc::new(7_i64) as CoreIrValue];
    let error = primitive
        .bind_with_trace(&trace, &context, &args, &[], Arc::clone(&high_params))
        .unwrap_err();
    assert!(matches!(
        error,
        TraceContextError::Core(CoreIrError::Source(source))
            if source.class == SourceErrorClass::NotImplementedError
    ));
    assert_eq!(provider.snapshot_is_none(), vec![true, true, true]);
    let events = provider
        .events
        .lock()
        .expect("context events lock poisoned")
        .clone();
    assert!(
        events.ends_with(&[
            "set:1:value".to_owned(),
            "set:0:value".to_owned(),
            "set:1:none".to_owned(),
            "set:0:none".to_owned(),
        ]),
        "unexpected context events: {events:?}"
    );

    let before_low = events.len();
    let low = Primitive::new("low");
    low.bind_with_trace(&trace, &context, &args, &[], params())
        .unwrap();
    assert_eq!(
        provider
            .events
            .lock()
            .expect("context events lock poisoned")
            .len(),
        before_low
    );

    *provider
        .fail_set
        .lock()
        .expect("context failure lock poisoned") = true;
    let context_error = primitive
        .bind_with_trace(&trace, &context, &args, &[], Arc::clone(&high_params))
        .unwrap_err();
    assert!(matches!(&context_error, TraceContextError::Config(_)));
    assert!(context_error.source().is_some());
    assert!(context_error.source().and_then(Error::source).is_some());
    assert!(context_error.to_string().contains("context provider error"));
}
