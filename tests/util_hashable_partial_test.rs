use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use indexmap::IndexMap;
use jax::_src::core::{CoreIrValue, SourceError, SourceErrorClass};
use jax::_src::util::{
    CallableMetadataProvider, EqProtocol, HashProtocol, HashableFunctionCodeProvider,
    HashablePartial, HashableWrapper, Unhashable,
};

struct Code {
    id: u64,
    events: Arc<Mutex<Vec<String>>>,
    args_target: ArgsTarget,
}

type ArgsTarget = Arc<Mutex<Option<Arc<RwLock<Vec<Arc<Value>>>>>>>;

impl HashProtocol for Code {
    fn source_hash(&self) -> Result<u64, SourceError> {
        self.events.lock().unwrap().push("code_hash".to_owned());
        if let Some(args) = self.args_target.lock().unwrap().as_ref().cloned() {
            args.write().unwrap().clear();
            args.write().unwrap().push(Arc::new(Value {
                id: 99,
                events: Arc::clone(&self.events),
                nonreflexive: false,
            }));
        }
        Ok(self.id)
    }
}

impl EqProtocol for Code {
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        self.events.lock().unwrap().push("code_eq".to_owned());
        Ok(self.id == other.id)
    }
}

struct Value {
    id: u64,
    events: Arc<Mutex<Vec<String>>>,
    nonreflexive: bool,
}

impl HashProtocol for Value {
    fn source_hash(&self) -> Result<u64, SourceError> {
        self.events
            .lock()
            .unwrap()
            .push(format!("value_hash_{}", self.id));
        Ok(self.id)
    }
}

impl EqProtocol for Value {
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        self.events
            .lock()
            .unwrap()
            .push(format!("value_eq_{}", self.id));
        Ok(!self.nonreflexive && !other.nonreflexive && self.id == other.id)
    }
}

struct PartialFunction {
    code: Arc<Code>,
    name: String,
    events: Arc<Mutex<Vec<String>>>,
    calls: AtomicUsize,
}

impl CallableMetadataProvider for PartialFunction {
    fn callable_attribute(&self, _name: &str) -> Result<Option<CoreIrValue>, SourceError> {
        Ok(None)
    }
}

impl HashableFunctionCodeProvider for PartialFunction {
    type Code = Code;
    type Value = Value;
    type CallError = SourceError;

    fn source_code(&self) -> Result<Arc<Self::Code>, SourceError> {
        self.events.lock().unwrap().push("code_get".to_owned());
        Ok(Arc::clone(&self.code))
    }

    fn source_name(&self) -> Result<String, SourceError> {
        Ok(self.name.clone())
    }

    fn source_call(
        &self,
        args: &[Arc<Self::Value>],
        kwargs: Arc<RwLock<IndexMap<String, Arc<Self::Value>>>>,
    ) -> Result<Arc<Self::Value>, SourceError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.events.lock().unwrap().push(format!(
            "call:{}:{}",
            args.len(),
            kwargs.read().unwrap().len()
        ));
        Ok(Arc::new(Value {
            id: 99,
            events: Arc::clone(&self.events),
            nonreflexive: false,
        }))
    }

    fn duplicate_keyword_error(&self, name: &str) -> SourceError {
        SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "{}() got multiple values for keyword argument '{name}'",
                self.name
            ),
        )
    }
}

struct NestedCode {
    id: u64,
}

impl HashProtocol for NestedCode {
    fn source_hash(&self) -> Result<u64, SourceError> {
        Ok(self.id)
    }
}

impl EqProtocol for NestedCode {
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        Ok(self.id == other.id)
    }
}

type NestedValue = HashableWrapper<Unhashable<Value>>;

struct NestedPartialFunction {
    code: Arc<NestedCode>,
    events: Arc<Mutex<Vec<String>>>,
}

impl CallableMetadataProvider for NestedPartialFunction {
    fn callable_attribute(&self, _name: &str) -> Result<Option<CoreIrValue>, SourceError> {
        Ok(None)
    }
}

impl HashableFunctionCodeProvider for NestedPartialFunction {
    type Code = NestedCode;
    type Value = NestedValue;
    type CallError = SourceError;

    fn source_code(&self) -> Result<Arc<Self::Code>, SourceError> {
        Ok(Arc::clone(&self.code))
    }

    fn source_name(&self) -> Result<String, SourceError> {
        Ok("nested_partial".to_owned())
    }

    fn source_call(
        &self,
        _args: &[Arc<Self::Value>],
        _kwargs: Arc<RwLock<IndexMap<String, Arc<Self::Value>>>>,
    ) -> Result<Arc<Self::Value>, Self::CallError> {
        Ok(Arc::new(HashableWrapper::from_value(
            Unhashable::from_value(Value {
                id: 0,
                events: Arc::clone(&self.events),
                nonreflexive: false,
            }),
        )))
    }

    fn duplicate_keyword_error(&self, name: &str) -> Self::CallError {
        SourceError::new(
            SourceErrorClass::TypeError,
            format!("nested_partial() got duplicate keyword '{name}'"),
        )
    }
}

fn nested_function(events: &Arc<Mutex<Vec<String>>>) -> Arc<NestedPartialFunction> {
    Arc::new(NestedPartialFunction {
        code: Arc::new(NestedCode { id: 17 }),
        events: Arc::clone(events),
    })
}

fn function(code: u64, events: &Arc<Mutex<Vec<String>>>) -> Arc<PartialFunction> {
    Arc::new(PartialFunction {
        code: Arc::new(Code {
            id: code,
            events: Arc::clone(events),
            args_target: Arc::new(Mutex::new(None)),
        }),
        name: "partial_fn".to_owned(),
        events: Arc::clone(events),
        calls: AtomicUsize::new(0),
    })
}

fn value(id: u64, events: &Arc<Mutex<Vec<String>>>) -> Arc<Value> {
    Arc::new(Value {
        id,
        events: Arc::clone(events),
        nonreflexive: false,
    })
}

fn nonreflexive_value(id: u64, events: &Arc<Mutex<Vec<String>>>) -> Arc<Value> {
    Arc::new(Value {
        id,
        events: Arc::clone(events),
        nonreflexive: true,
    })
}

#[test]
fn hash_sorts_live_kwargs_before_code_and_hash_callbacks() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut kwargs = IndexMap::new();
    kwargs.insert("b".to_owned(), value(2, &events));
    kwargs.insert("a".to_owned(), value(1, &events));
    let partial = HashablePartial::new(function(7, &events), vec![value(3, &events)], kwargs);

    let _ = partial.source_hash().unwrap();
    assert_eq!(
        *events.lock().unwrap(),
        vec![
            "code_get",
            "code_hash",
            "value_hash_3",
            "value_hash_1",
            "value_hash_2",
        ]
    );
}

#[test]
fn equality_short_circuits_on_code_before_partial_values() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut left_kwargs = IndexMap::new();
    left_kwargs.insert("x".to_owned(), value(1, &events));
    let mut right_kwargs = IndexMap::new();
    right_kwargs.insert("x".to_owned(), value(1, &events));
    let left = HashablePartial::new(function(1, &events), vec![value(4, &events)], left_kwargs);
    let right = HashablePartial::new(function(2, &events), vec![value(4, &events)], right_kwargs);

    assert!(!left.source_eq(&right).unwrap());
    assert_eq!(
        *events.lock().unwrap(),
        vec!["code_get", "code_get", "code_eq"]
    );
}

#[test]
fn equality_uses_identity_for_values_and_ignores_keyword_insertion_order() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let shared = nonreflexive_value(7, &events);
    let mut left_kwargs = IndexMap::new();
    left_kwargs.insert("a".to_owned(), Arc::clone(&shared));
    left_kwargs.insert("b".to_owned(), value(2, &events));
    let mut right_kwargs = IndexMap::new();
    right_kwargs.insert("b".to_owned(), value(2, &events));
    right_kwargs.insert("a".to_owned(), Arc::clone(&shared));
    let left = HashablePartial::new(function(8, &events), vec![Arc::clone(&shared)], left_kwargs);
    let right = HashablePartial::new(
        function(8, &events),
        vec![Arc::clone(&shared)],
        right_kwargs,
    );

    assert!(left.source_eq(&right).unwrap());
}

#[test]
fn equality_uses_nested_source_identity_for_args_and_kwargs() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let shared = Arc::new(Unhashable::from_value(Value {
        id: 18,
        events: Arc::clone(&events),
        nonreflexive: true,
    }));
    let left_value = Arc::new(HashableWrapper::from_value((*shared).clone()));
    let right_value = Arc::new(HashableWrapper::from_value((*shared).clone()));

    let mut left_kwargs = IndexMap::new();
    left_kwargs.insert("x".to_owned(), Arc::clone(&left_value));
    let mut right_kwargs = IndexMap::new();
    right_kwargs.insert("x".to_owned(), Arc::clone(&right_value));
    let left = HashablePartial::new(
        nested_function(&events),
        vec![Arc::clone(&left_value)],
        left_kwargs,
    );
    let right = HashablePartial::new(
        nested_function(&events),
        vec![Arc::clone(&right_value)],
        right_kwargs,
    );

    assert!(left.source_eq(&right).unwrap());
}

#[test]
fn hash_captures_args_before_code_hash_can_mutate_live_storage() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let provider = function(9, &events);
    let partial = HashablePartial::new(
        Arc::clone(&provider),
        vec![value(1, &events)],
        IndexMap::new(),
    );
    *provider.code.args_target.lock().unwrap() = Some(partial.args());
    events.lock().unwrap().clear();
    let _ = partial.source_hash().unwrap();
    assert_eq!(
        *events.lock().unwrap(),
        vec!["code_get", "code_hash", "value_hash_1"]
    );
}

#[test]
fn call_rejects_duplicate_keywords_before_callee_and_preserves_order() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let provider = function(3, &events);
    let mut stored_kwargs = IndexMap::new();
    stored_kwargs.insert("x".to_owned(), value(1, &events));
    let partial = HashablePartial::new(
        Arc::clone(&provider),
        vec![value(2, &events)],
        stored_kwargs,
    );
    let mut duplicate = IndexMap::new();
    duplicate.insert("x".to_owned(), value(3, &events));
    let error = match partial.call(&[], &duplicate) {
        Ok(_) => panic!("expected duplicate keyword failure"),
        Err(error) => error,
    };
    assert_eq!(error.class, SourceErrorClass::TypeError);
    assert_eq!(
        error.message,
        "partial_fn() got multiple values for keyword argument 'x'"
    );
    assert_eq!(provider.calls.load(Ordering::SeqCst), 0);

    let mut fresh = IndexMap::new();
    fresh.insert("y".to_owned(), value(4, &events));
    let result = partial.call(&[value(5, &events)], &fresh).unwrap();
    assert_eq!(result.id, 99);
    assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
    assert_eq!(*events.lock().unwrap().last().unwrap(), "call:2:2");
}

#[test]
fn kwargs_are_live_through_clone_aliases_and_macros_evaluate_once() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let partial = HashablePartial::new(function(5, &events), Vec::new(), IndexMap::new());
    let alias = partial.clone();
    alias
        .kwargs()
        .write()
        .unwrap()
        .insert("live".to_owned(), value(8, &events));
    assert_eq!(partial.kwargs().read().unwrap().len(), 1);

    let calls = AtomicUsize::new(0);
    let _macro_partial = jax::macros::_src::util::hashable_partial!(
        {
            calls.fetch_add(1, Ordering::SeqCst);
            function(6, &events)
        },
        Vec::new(),
        IndexMap::new(),
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}
