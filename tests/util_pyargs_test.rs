use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use indexmap::IndexMap;

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::util::{
    EqProtocol, HashProtocol, PyArgs, PyArgsDictProvider, PyArgsMaskIter, PyArgsMaskProvider,
};

fn kwargs(entries: &[(&str, i32)]) -> IndexMap<String, i32> {
    entries
        .iter()
        .map(|(key, value)| ((*key).to_owned(), *value))
        .collect()
}

#[test]
fn aliases_are_live_and_outputs_are_fresh() {
    let values = PyArgs::new([1, 2], kwargs(&[("a", 3)]));
    let (args, shared_kwargs) = values.args_kwargs();
    let (again_args, again_kwargs) = values.args_kwargs();
    assert!(Arc::ptr_eq(&args, &again_args));
    assert!(Arc::ptr_eq(&shared_kwargs, &again_kwargs));

    shared_kwargs
        .write()
        .unwrap()
        .insert(Arc::new("b".to_owned()), Arc::new(4));
    assert_eq!(values.len().unwrap(), 4);
    let mapped = values.map(|value| Ok(Arc::new(*value + 1))).unwrap();
    assert!(!Arc::ptr_eq(&values.args(), &mapped.args()));
    let mapped_kwargs = mapped.kwargs();
    let mapped_guard = mapped_kwargs.read().unwrap();
    let mapped_keys: Vec<_> = mapped_guard.keys().map(|key| key.as_str()).collect();
    assert_eq!(mapped_keys, ["a", "b"]);
}

#[test]
fn validated_constructor_checks_tuple_before_dict_and_preserves_handles() {
    let dict_called = Rc::new(Cell::new(false));
    let dict_called_in_provider = dict_called.clone();
    let error = PyArgs::<String, i32>::try_from_shared_providers(
        || Err(SourceError::new(SourceErrorClass::AssertionError, "args")),
        move || {
            dict_called_in_provider.set(true);
            Err(SourceError::new(SourceErrorClass::AssertionError, "kwargs"))
        },
    )
    .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::AssertionError);
    assert_eq!(error.message, "args");
    assert!(!dict_called.get());

    let original_args: jax::_src::util::PyArgsTuple<i32> =
        Arc::from(vec![Arc::new(1)].into_boxed_slice());
    let original_kwargs = Arc::new(std::sync::RwLock::new(IndexMap::new()));
    let values: PyArgs<String, i32> = PyArgs::try_from_shared_providers(
        || Ok(original_args.clone()),
        || Ok(original_kwargs.clone()),
    )
    .unwrap();
    let (args, kwargs) = values.args_kwargs();
    assert!(Arc::ptr_eq(&args, &original_args));
    assert!(Arc::ptr_eq(&kwargs, &original_kwargs));
}

#[test]
fn function_and_macro_forms_share_the_pyargs_core() {
    let values = PyArgs::new([1], kwargs(&[]));
    let direct = jax::_src::util::py_args_map(&values, |value| Ok(Arc::new(*value + 1))).unwrap();
    let via_macro = jax::py_args_map!(&values, |value| Ok(Arc::new(*value + 1))).unwrap();
    assert_eq!(*direct.args()[0], 2);
    assert_eq!(*via_macro.args()[0], 2);
}

struct LoggedYs {
    values: Vec<i32>,
    index: usize,
    log: Rc<RefCell<Vec<String>>>,
}

impl Iterator for LoggedYs {
    type Item = i32;

    fn next(&mut self) -> Option<Self::Item> {
        let value = self.values.get(self.index).copied()?;
        self.index += 1;
        self.log.borrow_mut().push("ys_next".to_owned());
        Some(value)
    }
}

fn logged_map2_args(log: Rc<RefCell<Vec<String>>>) -> PyArgs<String, i32> {
    log.borrow_mut().push("args_expr".to_owned());
    PyArgs::new([1, 2], kwargs(&[("a", 3)]))
}

fn logged_map2_ys(log: Rc<RefCell<Vec<String>>>) -> LoggedYs {
    log.borrow_mut().push("ys_expr".to_owned());
    LoggedYs {
        values: vec![10, 20, 30],
        index: 0,
        log,
    }
}

fn logged_map2_callback(
    log: Rc<RefCell<Vec<String>>>,
) -> impl FnMut(Arc<i32>, i32) -> Result<Arc<i32>, SourceError> {
    log.borrow_mut().push("callback_expr".to_owned());
    move |value, next| {
        log.borrow_mut().push(format!("callback:{}:{next}", *value));
        Ok(Arc::new(*value + next))
    }
}

fn assert_map2_public_result(result: &PyArgs<String, i32>) {
    assert_eq!(
        result
            .args()
            .iter()
            .map(|value| **value)
            .collect::<Vec<_>>(),
        [11, 22]
    );
    let keyword_values = result
        .kwargs()
        .read()
        .unwrap()
        .values()
        .map(|value| **value)
        .collect::<Vec<_>>();
    assert_eq!(keyword_values, [33]);
}

fn assert_map2_public_log(log: &Rc<RefCell<Vec<String>>>) {
    assert_eq!(
        *log.borrow(),
        [
            "args_expr",
            "ys_expr",
            "callback_expr",
            "ys_next",
            "callback:1:10",
            "ys_next",
            "callback:2:20",
            "ys_next",
            "callback:3:30",
        ]
    );
}

#[test]
fn map2_public_forms_evaluate_once_in_source_order() {
    let direct_log = Rc::new(RefCell::new(Vec::new()));
    let direct = jax::_src::util::py_args_map2(
        &logged_map2_args(direct_log.clone()),
        logged_map2_ys(direct_log.clone()),
        logged_map2_callback(direct_log.clone()),
    )
    .unwrap();
    assert_map2_public_result(&direct);
    assert_map2_public_log(&direct_log);

    let root_log = Rc::new(RefCell::new(Vec::new()));
    let root = jax::py_args_map2!(
        &logged_map2_args(root_log.clone()),
        logged_map2_ys(root_log.clone()),
        logged_map2_callback(root_log.clone()),
    )
    .unwrap();
    assert_map2_public_result(&root);
    assert_map2_public_log(&root_log);

    let facade_log = Rc::new(RefCell::new(Vec::new()));
    let facade = jax::macros::_src::util::py_args_map2!(
        &logged_map2_args(facade_log.clone()),
        logged_map2_ys(facade_log.clone()),
        logged_map2_callback(facade_log.clone()),
    )
    .unwrap();
    assert_map2_public_result(&facade);
    assert_map2_public_log(&facade_log);

    let values = PyArgs::new([1], IndexMap::<String, i32>::new());
    let direct_error =
        jax::_src::util::py_args_map2(&values, [9], |_, _| Err(stop_error("map2 macro stop")))
            .unwrap_err();
    assert_pep479_cause(direct_error, "map2 macro stop");
    let macro_error =
        jax::py_args_map2!(&values, [9], |_, _| { Err(stop_error("map2 macro stop")) })
            .unwrap_err();
    assert_pep479_cause(macro_error, "map2 macro stop");
}

struct LoggedMask {
    values: Vec<bool>,
    log: Rc<RefCell<Vec<String>>>,
}

impl PyArgsMaskProvider<bool> for LoggedMask {
    fn len(&self) -> Result<usize, SourceError> {
        self.log.borrow_mut().push("mask_len".to_owned());
        Ok(self.values.len())
    }

    fn iter(&self) -> Result<PyArgsMaskIter<'_, bool>, SourceError> {
        self.log.borrow_mut().push("mask_iter".to_owned());
        let log = self.log.clone();
        Ok(Box::new(self.values.as_slice().iter().copied().map(
            move |value| {
                log.borrow_mut().push("mask_next".to_owned());
                Ok(value)
            },
        )))
    }
}

fn logged_filter_args(log: Rc<RefCell<Vec<String>>>) -> PyArgs<String, i32> {
    log.borrow_mut().push("args_expr".to_owned());
    PyArgs::new([1, 2], kwargs(&[("a", 3)]))
}

fn logged_filter_mask(log: Rc<RefCell<Vec<String>>>) -> LoggedMask {
    log.borrow_mut().push("mask_expr".to_owned());
    LoggedMask {
        values: vec![true, false, true],
        log,
    }
}

struct StopMask;

impl PyArgsMaskProvider<bool> for StopMask {
    fn len(&self) -> Result<usize, SourceError> {
        Ok(3)
    }

    fn iter(&self) -> Result<PyArgsMaskIter<'_, bool>, SourceError> {
        Ok(Box::new(std::iter::once(Err(stop_error(
            "mask macro stop",
        )))))
    }
}

fn assert_filter_public_result(result: &PyArgs<String, i32>) {
    assert_eq!(
        result
            .args()
            .iter()
            .map(|value| **value)
            .collect::<Vec<_>>(),
        [1]
    );
    let keyword_values = result
        .kwargs()
        .read()
        .unwrap()
        .values()
        .map(|value| **value)
        .collect::<Vec<_>>();
    assert_eq!(keyword_values, [3]);
}

fn assert_filter_public_log(log: &Rc<RefCell<Vec<String>>>) {
    assert_eq!(
        *log.borrow(),
        [
            "args_expr",
            "mask_expr",
            "mask_len",
            "mask_iter",
            "mask_next",
            "mask_next",
            "mask_next",
        ]
    );
}

fn assert_pep479_cause(error: SourceError, expected_cause: &str) {
    assert_eq!(error.class, SourceErrorClass::RuntimeError);
    assert_eq!(error.message, "generator raised StopIteration");
    let cause = error
        .cause()
        .unwrap()
        .downcast_ref::<SourceError>()
        .unwrap();
    assert_eq!(cause.class, SourceErrorClass::StopIteration);
    assert_eq!(cause.message, expected_cause);
}

#[test]
fn filter_with_mask_public_forms_evaluate_once_and_preserve_failure_cause() {
    let direct_log = Rc::new(RefCell::new(Vec::new()));
    let direct = jax::_src::util::py_args_filter_with_mask(
        &logged_filter_args(direct_log.clone()),
        &logged_filter_mask(direct_log.clone()),
    )
    .unwrap();
    assert_filter_public_result(&direct);
    assert_filter_public_log(&direct_log);

    let root_log = Rc::new(RefCell::new(Vec::new()));
    let root = jax::py_args_filter_with_mask!(
        &logged_filter_args(root_log.clone()),
        &logged_filter_mask(root_log.clone()),
    )
    .unwrap();
    assert_filter_public_result(&root);
    assert_filter_public_log(&root_log);

    let facade_log = Rc::new(RefCell::new(Vec::new()));
    let facade = jax::macros::_src::util::py_args_filter_with_mask!(
        &logged_filter_args(facade_log.clone()),
        &logged_filter_mask(facade_log.clone()),
    )
    .unwrap();
    assert_filter_public_result(&facade);
    assert_filter_public_log(&facade_log);

    let values = PyArgs::new([1, 2, 3], IndexMap::<String, i32>::new());
    let direct_error = jax::_src::util::py_args_filter_with_mask(&values, &StopMask).unwrap_err();
    assert_pep479_cause(direct_error, "mask macro stop");
    let macro_error = jax::py_args_filter_with_mask!(&values, &StopMask).unwrap_err();
    assert_pep479_cause(macro_error, "mask macro stop");
}

#[test]
fn map_order_and_callback_failure_are_source_ordered() {
    let values = PyArgs::new([1, 2], kwargs(&[("a", 3), ("b", 4)]));
    let calls = Rc::new(RefCell::new(Vec::new()));
    let seen = calls.clone();
    let error = values
        .map(move |value| {
            seen.borrow_mut().push(*value);
            if *value == 3 {
                Err(SourceError::new(SourceErrorClass::ProviderError, "stop"))
            } else {
                Ok(value)
            }
        })
        .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert_eq!(*calls.borrow(), [1, 2, 3]);
}

#[test]
fn typed_output_inserts_each_key_before_later_callbacks() {
    #[derive(Debug, Eq, PartialEq)]
    struct OrderingKey {
        name: &'static str,
        events: Rc<RefCell<Vec<&'static str>>>,
    }
    impl std::hash::Hash for OrderingKey {
        fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
            self.events.borrow_mut().push(self.name);
            self.name.hash(state);
        }
    }
    let events = Rc::new(RefCell::new(Vec::new()));
    let mut input = IndexMap::new();
    input.insert(
        OrderingKey {
            name: "hash-a",
            events: events.clone(),
        },
        1,
    );
    input.insert(
        OrderingKey {
            name: "hash-b",
            events: events.clone(),
        },
        2,
    );
    let values = PyArgs::new([], input);
    events.borrow_mut().clear();
    let callback_events = events.clone();
    values
        .map(move |value| {
            callback_events.borrow_mut().push(if *value == 1 {
                "callback-a"
            } else {
                "callback-b"
            });
            Ok(value)
        })
        .unwrap();
    assert_eq!(
        *events.borrow(),
        ["callback-a", "hash-a", "callback-b", "hash-b"]
    );
}

struct FailingDictProvider {
    len_result: Result<usize, String>,
    items_error: Option<String>,
}

impl PyArgsDictProvider<String, i32> for FailingDictProvider {
    fn len(&self) -> Result<usize, SourceError> {
        self.len_result
            .as_ref()
            .copied()
            .map_err(|message| SourceError::new(SourceErrorClass::ProviderError, message.clone()))
    }

    fn items(&self) -> Result<jax::_src::util::PyArgsDictIter<'_, String, i32>, SourceError> {
        if let Some(message) = &self.items_error {
            return Err(SourceError::new(
                SourceErrorClass::ProviderError,
                message.clone(),
            ));
        }
        Ok(Box::new(std::iter::empty()) as jax::_src::util::PyArgsDictIter<'_, String, i32>)
    }
}

#[test]
fn provider_length_and_items_errors_remain_fallible() {
    let values = PyArgs::new([1], kwargs(&[]));
    let provider = FailingDictProvider {
        len_result: Err("length failed".to_owned()),
        items_error: None,
    };
    assert_eq!(
        values
            .len_with_dict_provider(&provider)
            .unwrap_err()
            .message,
        "length failed"
    );

    let provider = FailingDictProvider {
        len_result: Ok(0),
        items_error: Some("items failed".to_owned()),
    };
    assert_eq!(
        values
            .map_with_dict_provider(&provider, Ok)
            .unwrap_err()
            .message,
        "items failed"
    );
}

#[test]
fn map2_wraps_positional_exhaustion_but_not_keyword_exhaustion() {
    let positional = PyArgs::new([1, 2], IndexMap::<String, i32>::new());
    let error = positional
        .map2([9], |value, next| Ok(Arc::new(*value + next)))
        .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::RuntimeError);
    assert_eq!(error.message, "generator raised StopIteration");
    assert_eq!(
        error
            .cause()
            .unwrap()
            .downcast_ref::<SourceError>()
            .unwrap()
            .class,
        SourceErrorClass::StopIteration
    );

    let keyword = PyArgs::new([1], kwargs(&[("a", 2)]));
    let error = keyword
        .map2([9], |value, next| Ok(Arc::new(*value + next)))
        .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::StopIteration);
}

fn stop_error(message: &str) -> SourceError {
    SourceError::new(SourceErrorClass::StopIteration, message)
}

#[test]
fn positional_stopiteration_from_callbacks_and_masks_gets_pep479_cause() {
    let positional = PyArgs::new([1], kwargs(&[("a", 2)]));
    let error = positional
        .map(|_| Err(stop_error("map callback")))
        .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::RuntimeError);
    assert_eq!(error.message, "generator raised StopIteration");
    assert_eq!(error.cause().unwrap().to_string(), "map callback");

    let error = positional
        .map2([9, 10], |_, _| Err(stop_error("map2 callback")))
        .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::RuntimeError);
    assert_eq!(error.cause().unwrap().to_string(), "map2 callback");

    struct ErrorMask;
    impl PyArgsMaskProvider<bool> for ErrorMask {
        fn len(&self) -> Result<usize, SourceError> {
            Ok(2)
        }

        fn iter(&self) -> Result<jax::_src::util::PyArgsMaskIter<'_, bool>, SourceError> {
            Ok(Box::new(std::iter::once(Err(stop_error("mask item")))))
        }
    }
    let error = positional
        .filter_with_mask_provider(&ErrorMask, Ok)
        .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::RuntimeError);
    assert_eq!(error.cause().unwrap().to_string(), "mask item");

    let error = positional
        .filter_with_mask_provider(&[true, true], |_| Err(stop_error("truthy")))
        .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::RuntimeError);
    assert_eq!(error.cause().unwrap().to_string(), "truthy");

    let keyword = PyArgs::new([], kwargs(&[("a", 2)]));
    let error = keyword
        .filter_with_mask_provider(&[true], |_| Err(stop_error("keyword truthy")))
        .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::StopIteration);
    assert_eq!(error.message, "keyword truthy");
}

#[test]
fn map2_consumes_exactly_one_item_and_preserves_callback_order() {
    struct Counting {
        next_calls: Rc<Cell<usize>>,
        next_value: i32,
    }
    impl Iterator for Counting {
        type Item = i32;
        fn next(&mut self) -> Option<Self::Item> {
            self.next_calls.set(self.next_calls.get() + 1);
            Some(self.next_value)
        }
    }

    let values = PyArgs::new([1], kwargs(&[("a", 2)]));
    let calls = Rc::new(Cell::new(0));
    let ys = Counting {
        next_calls: calls.clone(),
        next_value: 7,
    };
    let seen = Rc::new(RefCell::new(Vec::new()));
    let seen_callback = seen.clone();
    let _ = values
        .map2(ys, move |value, next| {
            seen_callback.borrow_mut().push((*value, next));
            Ok(Arc::new(*value + next))
        })
        .unwrap();
    assert_eq!(calls.get(), 2);
    assert_eq!(*seen.borrow(), [(1, 7), (2, 7)]);
}

struct TrackingMask {
    values: Vec<bool>,
    len_called: Rc<Cell<bool>>,
    iter_called: Rc<Cell<bool>>,
}

impl PyArgsMaskProvider<bool> for TrackingMask {
    fn len(&self) -> Result<usize, SourceError> {
        self.len_called.set(true);
        Ok(self.values.len())
    }

    fn iter(
        &self,
    ) -> Result<Box<dyn Iterator<Item = Result<bool, SourceError>> + '_>, SourceError> {
        self.iter_called.set(true);
        Ok(Box::new(self.values.as_slice().iter().copied().map(Ok)))
    }
}

#[test]
fn mask_length_is_checked_before_iterator_and_truthiness() {
    let values = PyArgs::new([1, 2], kwargs(&[("a", 3)]));
    let len_called = Rc::new(Cell::new(false));
    let iter_called = Rc::new(Cell::new(false));
    let mask = TrackingMask {
        values: vec![true],
        len_called: len_called.clone(),
        iter_called: iter_called.clone(),
    };
    assert_eq!(
        values.filter_with_mask(&mask).unwrap_err().class,
        SourceErrorClass::AssertionError
    );
    assert!(len_called.get());
    assert!(!iter_called.get());
}

#[test]
fn callback_can_mutate_kwargs_between_short_guards() {
    let values = PyArgs::new([1], kwargs(&[("a", 2), ("b", 3)]));
    let kwargs = values.kwargs();
    let calls = Rc::new(Cell::new(0));
    let callback_calls = calls.clone();
    let error = values
        .map(move |value| {
            if callback_calls.get() == 1 {
                kwargs
                    .write()
                    .unwrap()
                    .insert(Arc::new("c".to_owned()), Arc::new(4));
            }
            callback_calls.set(callback_calls.get() + 1);
            Ok(value)
        })
        .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::RuntimeError);
    assert_eq!(error.message, "dictionary changed size during iteration");
}

#[derive(Clone, Debug)]
struct ProtocolKey {
    id: i32,
    fail_hash: bool,
}

impl std::hash::Hash for ProtocolKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}
impl PartialEq for ProtocolKey {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}
impl Eq for ProtocolKey {}
impl HashProtocol for ProtocolKey {
    fn source_hash(&self) -> Result<u64, SourceError> {
        if self.fail_hash {
            Err(SourceError::new(
                SourceErrorClass::ProviderError,
                "hash failed",
            ))
        } else {
            Ok(self.id as u64)
        }
    }
}
impl EqProtocol for ProtocolKey {
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        Ok(self.id == other.id)
    }
}

#[derive(Debug)]
struct CountingKey {
    id: i32,
    calls: Arc<AtomicUsize>,
}

impl std::hash::Hash for CountingKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        0_i32.hash(state);
    }
}
impl PartialEq for CountingKey {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}
impl Eq for CountingKey {}
impl HashProtocol for CountingKey {
    fn source_hash(&self) -> Result<u64, SourceError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(0)
    }
}
impl EqProtocol for CountingKey {
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        Ok(self.id == other.id)
    }
}

struct SourceRelationProvider {
    entries: Vec<(Arc<CountingKey>, Arc<i32>)>,
}

impl PyArgsDictProvider<CountingKey, i32> for SourceRelationProvider {
    fn len(&self) -> Result<usize, SourceError> {
        Ok(self.entries.len())
    }

    fn items(&self) -> Result<jax::_src::util::PyArgsDictIter<'_, CountingKey, i32>, SourceError> {
        Ok(Box::new(self.entries.iter().cloned().map(Ok)))
    }
}

#[test]
fn protocol_output_failure_stops_before_later_callbacks() {
    let mut input = IndexMap::new();
    input.insert(
        ProtocolKey {
            id: 1,
            fail_hash: true,
        },
        1,
    );
    input.insert(
        ProtocolKey {
            id: 2,
            fail_hash: false,
        },
        2,
    );
    let values = PyArgs::new([0], input);
    let calls = Rc::new(Cell::new(0));
    let seen = calls.clone();
    let error = values
        .map_protocol(move |value| {
            seen.set(seen.get() + 1);
            Ok(value)
        })
        .unwrap_err();
    assert_eq!(error.message, "hash failed");
    assert_eq!(calls.get(), 2); // positional plus first keyword only
}

#[test]
fn protocol_filter_output_failure_stops_before_later_mask_items() {
    let mut input = IndexMap::new();
    input.insert(
        ProtocolKey {
            id: 1,
            fail_hash: true,
        },
        1,
    );
    input.insert(
        ProtocolKey {
            id: 2,
            fail_hash: false,
        },
        2,
    );
    let values = PyArgs::new([], input);
    let mask_items = Rc::new(Cell::new(0));
    struct CountingMask {
        calls: Rc<Cell<usize>>,
    }
    impl PyArgsMaskProvider<bool> for CountingMask {
        fn len(&self) -> Result<usize, SourceError> {
            Ok(2)
        }

        fn iter(&self) -> Result<jax::_src::util::PyArgsMaskIter<'_, bool>, SourceError> {
            let calls = self.calls.clone();
            Ok(Box::new((0..2).map(move |_| {
                calls.set(calls.get() + 1);
                Ok(true)
            })))
        }
    }
    let mask = CountingMask {
        calls: mask_items.clone(),
    };
    let error = values.filter_with_mask_protocol(&mask).unwrap_err();
    assert_eq!(error.message, "hash failed");
    // The first truthiness item is consumed before the first output insertion;
    // the second item is never reached after the protocol failure.
    assert_eq!(mask_items.get(), 1);
}

#[test]
fn protocol_output_caches_hashes_and_uses_source_equality() {
    let first_calls = Arc::new(AtomicUsize::new(0));
    let second_calls = Arc::new(AtomicUsize::new(0));
    let provider = SourceRelationProvider {
        entries: vec![
            (
                Arc::new(CountingKey {
                    id: 1,
                    calls: first_calls.clone(),
                }),
                Arc::new(1),
            ),
            (
                Arc::new(CountingKey {
                    id: 2,
                    calls: second_calls.clone(),
                }),
                Arc::new(2),
            ),
        ],
    };
    let values = PyArgs::<CountingKey, i32>::new([], IndexMap::new());
    let output = values.map_with_dict_provider(&provider, Ok).unwrap();
    assert_eq!(first_calls.load(Ordering::SeqCst), 1);
    assert_eq!(second_calls.load(Ordering::SeqCst), 1);
    let items = output.items().unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(*items[0].1, 1);
    assert_eq!(*items[1].1, 2);
}
