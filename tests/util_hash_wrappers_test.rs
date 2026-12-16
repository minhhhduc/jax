use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::util::{
    EqProtocol, HashProtocol, Hashable, HashableWrapper, Unhashable, stable_unique_protocol,
};

struct Probe {
    id: u64,
    hash: AtomicU64,
    hash_calls: AtomicUsize,
    equality_calls: AtomicUsize,
    fail_hash: bool,
}

impl Probe {
    fn new(id: u64, hash: u64) -> Self {
        Self {
            id,
            hash: AtomicU64::new(hash),
            hash_calls: AtomicUsize::new(0),
            equality_calls: AtomicUsize::new(0),
            fail_hash: false,
        }
    }

    fn failing_hash(id: u64) -> Self {
        Self {
            id,
            hash: AtomicU64::new(0),
            hash_calls: AtomicUsize::new(0),
            equality_calls: AtomicUsize::new(0),
            fail_hash: true,
        }
    }
}

impl HashProtocol for Probe {
    fn source_hash(&self) -> Result<u64, SourceError> {
        self.hash_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_hash {
            Err(SourceError::new(
                SourceErrorClass::ProviderError,
                "hash callback failed",
            ))
        } else {
            Ok(self.hash.load(Ordering::SeqCst))
        }
    }
}

impl EqProtocol for Probe {
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        self.equality_calls.fetch_add(1, Ordering::SeqCst);
        Ok(self.id == other.id)
    }
}

#[test]
fn hashable_delegates_hash_and_equality_without_caching() {
    let value = Arc::new(Probe::new(7, 11));
    let other = Arc::new(Probe::new(7, 99));
    let hashable = Hashable::new(Arc::clone(&value));
    let other_hashable = Hashable::new(Arc::clone(&other));

    assert_eq!(hashable.source_hash().unwrap(), 11);
    value.hash.store(13, Ordering::SeqCst);
    assert_eq!(hashable.source_hash().unwrap(), 13);
    assert_eq!(value.hash_calls.load(Ordering::SeqCst), 2);
    assert!(hashable.source_eq(&other_hashable).unwrap());
    assert_eq!(value.equality_calls.load(Ordering::SeqCst), 1);
    assert!(hashable.source_identity(&hashable.clone()));
}

#[test]
fn unhashable_preserves_equality_and_cross_wrapper_value_relation() {
    let left_value = Arc::new(Probe::new(3, 5));
    let right_value = Arc::new(Probe::new(3, 8));
    let unhashable = Unhashable::new(Arc::clone(&left_value));
    let hashable = Hashable::new(Arc::clone(&right_value));

    assert!(
        unhashable
            .source_eq(&Unhashable::new(Arc::clone(&right_value)))
            .unwrap()
    );
    assert!(unhashable.source_eq_hashable(&hashable).unwrap());
    assert!(hashable.source_eq_unhashable(&unhashable).unwrap());
}

#[test]
fn wrappers_keep_mutable_identity_handles() {
    let first = Arc::new(Probe::new(1, 10));
    let second = Arc::new(Probe::new(2, 20));
    let hashable = Hashable::new(Arc::clone(&first));
    hashable.set_val(Arc::clone(&second));
    let hashable_alias = hashable.clone();
    hashable_alias.set_val(Arc::clone(&second));
    assert!(Arc::ptr_eq(&hashable.val(), &second));

    let unhashable = Unhashable::new(Arc::clone(&first));
    unhashable.set_val(Arc::clone(&second));
    let unhashable_alias = unhashable.clone();
    unhashable_alias.set_val(Arc::clone(&second));
    assert!(Arc::ptr_eq(&unhashable.val(), &second));

    let wrapper = HashableWrapper::new(Arc::clone(&first));
    assert_eq!(wrapper.cached_hash(), Some(10));
    let wrapper_alias = wrapper.clone();
    wrapper_alias.set_x(Arc::clone(&second));
    assert!(Arc::ptr_eq(&wrapper.x(), &second));
    assert_eq!(wrapper.cached_hash(), Some(10));
    wrapper_alias.set_cached_hash(Some(44));
    assert_eq!(wrapper.cached_hash(), Some(44));
}

#[test]
fn hashable_wrapper_caches_success_and_catches_constructor_failure() {
    let good_value = Arc::new(Probe::new(4, 17));
    let good = HashableWrapper::new(Arc::clone(&good_value));
    assert_eq!(good.cached_hash(), Some(17));
    assert_eq!(good.source_hash().unwrap(), 17);
    assert_eq!(good_value.hash_calls.load(Ordering::SeqCst), 1);

    let failing_value = Arc::new(Probe::failing_hash(4));
    let failing = HashableWrapper::new(Arc::clone(&failing_value));
    assert_eq!(failing.cached_hash(), None);
    assert!(failing.source_hash().is_ok());
    assert_eq!(failing_value.hash_calls.load(Ordering::SeqCst), 1);
}

#[test]
fn hashable_wrapper_left_cached_state_controls_asymmetric_equality() {
    let cached_value = Arc::new(Probe::new(9, 1));
    let uncached_value = Arc::new(Probe::failing_hash(9));
    let cached = HashableWrapper::new(Arc::clone(&cached_value));
    let uncached = HashableWrapper::new(Arc::clone(&uncached_value));

    assert!(cached.source_eq(&uncached).unwrap());
    assert_eq!(cached_value.equality_calls.load(Ordering::SeqCst), 1);
    assert!(!uncached.source_eq(&cached).unwrap());
    assert_eq!(uncached_value.equality_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn distinct_wrappers_with_same_payload_are_not_wrapper_identity() {
    let value = Arc::new(Probe::new(12, 41));
    let left = HashableWrapper::new(Arc::clone(&value));
    let right = HashableWrapper::new(Arc::clone(&value));

    assert!(!left.source_identity(&right));
    assert!(left.source_eq(&right).unwrap());
    assert_eq!(value.equality_calls.load(Ordering::SeqCst), 1);
}

#[test]
fn wrapping_unhashable_reports_source_type_error_and_uses_raw_identity_hash() {
    let value = Arc::new(Unhashable::from_value(Probe::new(13, 47)));
    let wrapper = HashableWrapper::new(Arc::clone(&value));
    let alias_wrapper = HashableWrapper::from_value((*value).clone());

    assert_eq!(wrapper.cached_hash(), None);
    assert_eq!(
        wrapper.source_hash().unwrap(),
        alias_wrapper.source_hash().unwrap()
    );
    assert!(wrapper.source_eq(&alias_wrapper).unwrap());
    let error = value.source_hash().unwrap_err();
    assert_eq!(error.class, SourceErrorClass::TypeError);
    assert_eq!(error.message, "unhashable type: 'Unhashable'");
}

#[test]
fn nested_unhashable_aliases_deduplicate_in_fallible_container() {
    let value = Arc::new(Unhashable::from_value(Probe::new(14, 48)));
    let first = HashableWrapper::from_value((*value).clone());
    let second = HashableWrapper::from_value((*value).clone());

    let unique = stable_unique_protocol(vec![first, second]).unwrap();
    assert_eq!(unique.len(), 1);
}

#[test]
fn nested_hashable_aliases_keep_shared_fallback_identity() {
    let inner = Hashable::from_value(Unhashable::from_value(Probe::new(16, 49)));
    let first = HashableWrapper::from_value(inner.clone());
    let second = HashableWrapper::from_value(inner.clone());

    assert_eq!(first.cached_hash(), None);
    assert_eq!(first.source_hash().unwrap(), second.source_hash().unwrap());
    assert!(first.source_eq(&second).unwrap());
}

#[test]
fn distinct_failed_hash_payloads_keep_distinct_fallback_identity() {
    let first_value = Arc::new(Probe::failing_hash(15));
    let second_value = Arc::new(Probe::failing_hash(15));
    let first = HashableWrapper::new(first_value);
    let second = HashableWrapper::new(second_value);

    assert_ne!(first.source_hash().unwrap(), second.source_hash().unwrap());
    assert!(!first.source_eq(&second).unwrap());
}

#[test]
fn constructor_helpers_and_macros_evaluate_once() {
    let value = Arc::new(Probe::new(6, 23));
    let mut calls = 0;
    let hashable = jax::macros::_src::util::hashable!({
        calls += 1;
        (*value).clone_probe()
    });
    assert_eq!(calls, 1);
    assert_eq!(hashable.source_hash().unwrap(), 23);

    let value = Arc::new(Probe::new(7, 29));
    let wrapper = jax::macros::_src::util::hashable_wrapper!((*value).clone_probe());
    assert_eq!(wrapper.cached_hash(), Some(29));
    let unhashable = jax::macros::_src::util::unhashable!(Probe::new(8, 31));
    assert_eq!(unhashable.val().id, 8);
}

trait ProbeClone {
    fn clone_probe(&self) -> Probe;
}

impl ProbeClone for Probe {
    fn clone_probe(&self) -> Probe {
        Probe::new(self.id, self.hash.load(Ordering::SeqCst))
    }
}
