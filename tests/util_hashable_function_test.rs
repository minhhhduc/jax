use std::cell::Cell;
use std::sync::{Arc, Mutex};

use indexmap::IndexMap;
use jax::_src::core::{CoreIrValue, SourceError, SourceErrorClass};
use jax::_src::util::{
    CallableMetadataProvider, EqProtocol, HashProtocol, HashableFunction,
    HashableFunctionCodeProvider, SourceReprProtocol,
};

struct CodeValue {
    id: u64,
    events: Arc<Mutex<Vec<&'static str>>>,
}

impl HashProtocol for CodeValue {
    fn source_hash(&self) -> Result<u64, SourceError> {
        self.events.lock().unwrap().push("code_hash");
        Ok(self.id)
    }
}

impl EqProtocol for CodeValue {
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        self.events.lock().unwrap().push("code_eq");
        Ok(self.id == other.id)
    }
}

struct ClosureValue {
    id: u64,
    events: Arc<Mutex<Vec<&'static str>>>,
    repr: String,
}

impl HashProtocol for ClosureValue {
    fn source_hash(&self) -> Result<u64, SourceError> {
        self.events.lock().unwrap().push("closure_hash");
        Ok(self.id)
    }
}

impl EqProtocol for ClosureValue {
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        self.events.lock().unwrap().push("closure_eq");
        Ok(self.id == other.id)
    }
}

impl SourceReprProtocol for ClosureValue {
    fn source_repr(&self) -> Result<String, SourceError> {
        self.events.lock().unwrap().push("closure_repr");
        Ok(self.repr.clone())
    }
}

struct FunctionValue {
    code: Arc<CodeValue>,
    name: String,
    events: Arc<Mutex<Vec<&'static str>>>,
    call_error: bool,
    seen_arg: Arc<Mutex<Option<CoreIrValue>>>,
    seen_keys: Arc<Mutex<Vec<String>>>,
}

impl CallableMetadataProvider for FunctionValue {
    fn callable_attribute(&self, _name: &str) -> Result<Option<CoreIrValue>, SourceError> {
        Ok(None)
    }
}

impl HashableFunctionCodeProvider for FunctionValue {
    type Code = CodeValue;

    fn source_code(&self) -> Result<Arc<Self::Code>, SourceError> {
        self.events.lock().unwrap().push("code_get");
        Ok(Arc::clone(&self.code))
    }

    fn source_name(&self) -> Result<String, SourceError> {
        self.events.lock().unwrap().push("name_get");
        Ok(self.name.clone())
    }

    fn source_call(
        &self,
        args: &[CoreIrValue],
        kwargs: &IndexMap<String, CoreIrValue>,
    ) -> Result<CoreIrValue, SourceError> {
        self.events.lock().unwrap().push("call");
        if let Some(first) = args.first() {
            *self.seen_arg.lock().unwrap() = Some(Arc::clone(first));
        }
        self.seen_keys
            .lock()
            .unwrap()
            .extend(kwargs.keys().cloned());
        if self.call_error {
            return Err(SourceError::new(
                SourceErrorClass::ProviderError,
                "call failed",
            ));
        }
        Ok(Arc::new("raw return".to_owned()))
    }
}

fn function(
    code: u64,
    name: &str,
    events: &Arc<Mutex<Vec<&'static str>>>,
    call_error: bool,
) -> Arc<FunctionValue> {
    Arc::new(FunctionValue {
        code: Arc::new(CodeValue {
            id: code,
            events: Arc::clone(events),
        }),
        name: name.to_owned(),
        events: Arc::clone(events),
        call_error,
        seen_arg: Arc::new(Mutex::new(None)),
        seen_keys: Arc::new(Mutex::new(Vec::new())),
    })
}

fn closure(id: u64, events: &Arc<Mutex<Vec<&'static str>>>) -> Arc<ClosureValue> {
    Arc::new(ClosureValue {
        id,
        events: Arc::clone(events),
        repr: format!("closure-{id}"),
    })
}

#[test]
fn equality_short_circuits_after_code_before_reading_closure() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let left = HashableFunction::new(function(1, "left", &events, false), closure(7, &events));
    let right = HashableFunction::new(function(2, "right", &events, false), closure(7, &events));

    assert!(!left.source_eq(&right).unwrap());
    assert_eq!(
        *events.lock().unwrap(),
        vec!["code_get", "code_get", "code_eq"]
    );
}

#[test]
fn hash_and_repr_preserve_source_callback_order() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let value = HashableFunction::new(function(3, "named", &events, false), closure(9, &events));
    let _ = value.source_hash().unwrap();
    assert_eq!(
        *events.lock().unwrap(),
        vec!["code_get", "code_hash", "closure_hash"]
    );
    events.lock().unwrap().clear();
    assert_eq!(
        value.source_repr().unwrap(),
        "<hashable named with closure=closure-9>"
    );
    assert_eq!(*events.lock().unwrap(), vec!["name_get", "closure_repr"]);
}

#[test]
fn call_forwards_raw_result_errors_and_fresh_ordered_kwargs() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let function_value = function(4, "callable", &events, false);
    let seen_arg = Arc::new(99_u64) as CoreIrValue;
    let mut kwargs = IndexMap::new();
    kwargs.insert("first".to_owned(), Arc::clone(&seen_arg));
    kwargs.insert("second".to_owned(), Arc::new(2_u64) as CoreIrValue);
    let value = HashableFunction::new(Arc::clone(&function_value), closure(1, &events));
    let result = value
        .call(std::slice::from_ref(&seen_arg), &kwargs)
        .unwrap();
    assert_eq!(result.downcast_ref::<String>().unwrap(), "raw return");
    assert!(Arc::ptr_eq(
        function_value.seen_arg.lock().unwrap().as_ref().unwrap(),
        &seen_arg
    ));
    assert_eq!(
        *function_value.seen_keys.lock().unwrap(),
        vec!["first", "second"]
    );

    let failing =
        HashableFunction::new(function(4, "callable", &events, true), closure(1, &events));
    let error = failing.call(&[], &IndexMap::new()).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert_eq!(error.message, "call failed");
}

#[test]
fn clone_aliases_observe_closure_replacement_and_macro_evaluates_once() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let value = HashableFunction::new(function(5, "alias", &events, false), closure(1, &events));
    let alias = value.clone();
    alias.set_closure(closure(2, &events));
    assert!(value.source_repr().unwrap().ends_with("closure=closure-2>"));

    let calls = Cell::new(0);
    let _macro_value = jax::macros::_src::util::hashable_function!(
        {
            calls.set(calls.get() + 1);
            function(6, "macro", &events, false)
        },
        {
            calls.set(calls.get() + 1);
            closure(3, &events)
        },
    );
    assert_eq!(calls.get(), 2);
}
