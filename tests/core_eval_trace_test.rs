use std::sync::{Arc, Mutex};

use indexmap::IndexMap;
use jax::_src::core::{
    CoreIrValue, EvalTraceProvider, JaxprParams, Primitive, SourceError, SourceErrorClass,
    eval_trace,
};
use jax::_src::linear_util::{DebugInfo, ResultPaths, WrappedFun, wrap_init};

#[derive(Debug)]
struct ArrayMarker;

#[derive(Debug)]
struct CheckFailure;

struct Provider {
    events: Arc<Mutex<Vec<String>>>,
    key_reuse: bool,
}

impl Provider {
    fn new(key_reuse: bool) -> (Arc<Self>, Arc<Mutex<Vec<String>>>) {
        let events = Arc::new(Mutex::new(Vec::new()));
        (
            Arc::new(Self {
                events: Arc::clone(&events),
                key_reuse,
            }),
            events,
        )
    }

    fn record(&self, event: &str) {
        self.events.lock().unwrap().push(event.to_owned());
    }
}

impl EvalTraceProvider for Provider {
    fn is_array(&self, value: &CoreIrValue) -> bool {
        value.downcast_ref::<ArrayMarker>().is_some()
    }

    fn full_lower(&self, value: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
        self.record("lower");
        Ok(Arc::clone(value))
    }

    fn check_eval_args(&self, args: &[CoreIrValue]) -> Result<(), SourceError> {
        self.record("check");
        if args
            .iter()
            .any(|value| value.downcast_ref::<CheckFailure>().is_some())
        {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "invalid evaluation argument",
            ));
        }
        Ok(())
    }

    fn debug_key_reuse(&self) -> bool {
        self.key_reuse
    }

    fn call_impl(
        &self,
        primitive: &Primitive,
        args: &[CoreIrValue],
        _params: &JaxprParams,
    ) -> Result<CoreIrValue, SourceError> {
        self.record(&format!("impl:{}", primitive.repr()));
        args.first().cloned().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::ValueError,
                "primitive received no arguments",
            )
        })
    }

    fn call_impl_with_key_reuse(
        &self,
        primitive: &Primitive,
        args: &[CoreIrValue],
        _params: &JaxprParams,
    ) -> Result<CoreIrValue, SourceError> {
        self.record(&format!("key-reuse:{}", primitive.repr()));
        args.first().cloned().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::ValueError,
                "primitive received no arguments",
            )
        })
    }

    fn call_wrapped(
        &self,
        fun: &CoreIrValue,
        tracers: &[CoreIrValue],
    ) -> Result<CoreIrValue, SourceError> {
        self.record("wrapped");
        let fun = fun
            .downcast_ref::<WrappedFun>()
            .ok_or_else(|| SourceError::new(SourceErrorClass::TypeError, "expected WrappedFun"))?;
        fun.call_wrapped(tracers, &IndexMap::new())
    }

    fn with_current_trace(
        &self,
        _trace: CoreIrValue,
        operation: &mut dyn FnMut() -> Result<CoreIrValue, SourceError>,
    ) -> Result<CoreIrValue, SourceError> {
        self.record("enter");
        let result = operation();
        self.record("exit");
        result
    }
}

fn params() -> JaxprParams {
    Arc::new(std::sync::RwLock::new(IndexMap::new()))
}

fn wrapped_identity() -> WrappedFun {
    wrap_init(
        "identity",
        Arc::new(|args, _kwargs| {
            args.first().cloned().ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::ValueError,
                    "wrapped function needs an arg",
                )
            })
        }),
        None,
        DebugInfo::new("eval", "<test>", None, ResultPaths::Unknown),
    )
}

#[test]
fn stage_value_keeps_arrays_and_dispatches_other_values() {
    let (provider, events) = Provider::new(false);
    let trace = eval_trace(provider);
    let array: CoreIrValue = Arc::new(ArrayMarker);
    let staged = trace.stage_value(Arc::clone(&array)).unwrap();
    assert!(Arc::ptr_eq(&staged, &array));
    assert!(events.lock().unwrap().is_empty());

    let value: CoreIrValue = Arc::new(7_i32);
    let staged = trace.stage_value(Arc::clone(&value)).unwrap();
    assert!(Arc::ptr_eq(&staged, &value));
    assert_eq!(
        events.lock().unwrap().as_slice(),
        ["enter", "lower", "check", "impl:stage", "exit"]
    );
}

#[test]
fn process_primitive_key_reuse_skips_lowering_and_checks() {
    let (provider, events) = Provider::new(true);
    let trace = eval_trace(provider);
    let primitive = Primitive::new("add");
    trace
        .process_primitive(&primitive, &[Arc::new(7_i32)], params())
        .unwrap();
    assert_eq!(
        events.lock().unwrap().as_slice(),
        ["enter", "key-reuse:add", "exit"]
    );
}

#[test]
fn process_primitive_error_still_exits_current_trace() {
    let (provider, events) = Provider::new(false);
    let trace = eval_trace(provider);
    let primitive = Primitive::new("bad");
    let error = trace
        .process_primitive(&primitive, &[Arc::new(CheckFailure)], params())
        .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::TypeError);
    assert_eq!(
        events.lock().unwrap().as_slice(),
        ["enter", "lower", "check", "exit"]
    );
}

#[test]
fn custom_calls_delegate_wrapped_fun_under_current_trace() {
    let (provider, events) = Provider::new(false);
    let trace = eval_trace(provider);
    let primitive = Primitive::new("custom");
    let fun: CoreIrValue = Arc::new(wrapped_identity());
    let arg: CoreIrValue = Arc::new(11_i32);
    let out = trace
        .process_custom_jvp_call(
            &primitive,
            Arc::clone(&fun),
            Arc::new(()),
            std::slice::from_ref(&arg),
            false,
        )
        .unwrap();
    assert!(Arc::ptr_eq(&out, &arg));
    let out = trace
        .process_custom_vjp_call(
            &primitive,
            Arc::clone(&fun),
            Arc::new(()),
            Arc::new(()),
            std::slice::from_ref(&arg),
            Arc::new(()),
            true,
        )
        .unwrap();
    assert!(Arc::ptr_eq(&out, &arg));
    assert_eq!(
        events.lock().unwrap().as_slice(),
        ["enter", "wrapped", "exit", "enter", "wrapped", "exit"]
    );
}

#[test]
fn eval_trace_macro_forwards_provider_once() {
    let (provider, _events) = Provider::new(false);
    let trace = jax::macros::_src::core::eval_trace!(Arc::clone(&provider));
    assert_eq!(trace.source_name(), "EvalTrace");
}
