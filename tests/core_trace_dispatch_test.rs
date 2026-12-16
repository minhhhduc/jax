use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, Mutex, RwLock};

use indexmap::IndexMap;
use jax::_src::core::{
    AbstractValueRef, CoreIrValue, JaxprParams, Primitive, PrimitiveRef, SourceErrorClass,
    TraceBase, TraceDispatchOwner, TraceOwner, TraceRef, trace_stage_value,
};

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

#[test]
fn primitive_bind_with_trace_dispatches_canonical_core_values() {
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
        .bind_with_trace(&trace, &args, &avals, params())
        .unwrap();
    let through_ref = reference
        .bind_with_trace(&trace, &args, &avals, params())
        .unwrap();
    let through_lax = lax_reference
        .bind_with_trace(&trace, &args, &avals, params())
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
