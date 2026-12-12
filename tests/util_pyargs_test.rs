use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use indexmap::IndexMap;

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::util::{EqProtocol, HashProtocol, PyArgs, PyArgsDictProvider, PyArgsMaskProvider};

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
fn function_and_macro_forms_share_the_pyargs_core() {
    let values = PyArgs::new([1], kwargs(&[]));
    let direct = jax::_src::util::py_args_map(&values, |value| Ok(Arc::new(*value + 1))).unwrap();
    let via_macro = jax::py_args_map!(&values, |value| Ok(Arc::new(*value + 1))).unwrap();
    assert_eq!(*direct.args()[0], 2);
    assert_eq!(*via_macro.args()[0], 2);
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
