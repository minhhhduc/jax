use std::error::Error;
use std::sync::Arc;

use indexmap::IndexMap;
use jax::_src::core::{
    Atom, CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqn, JaxprParams,
    JaxprTraversalProvider, JaxprTuple, JaxprValueIterator, PrimitiveProvider, SourceError,
    SourceErrorClass, jaxprs_in_params, subjaxprs,
};
use jax::_src::effects::Effects;
use jax::_src::linear_util::{DebugInfo, ResultPaths};

struct Primitive;

impl PrimitiveProvider for Primitive {
    fn name(&self) -> Result<String, SourceError> {
        Ok("test".to_owned())
    }
}

struct Runtime;

impl JaxprConstructionRuntime for Runtime {
    fn enable_checks(&self) -> bool {
        false
    }
}

fn jaxpr(eqns: Vec<JaxprEqn>) -> Jaxpr {
    Jaxpr::new_normal(
        &Runtime,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        eqns,
        Effects::new(),
        Some(DebugInfo::new("test", "test", None, ResultPaths::Unknown)),
        false,
        None,
    )
    .unwrap()
}

fn eqn(params: JaxprParams) -> JaxprEqn {
    JaxprEqn::new(
        Vec::<Atom>::new(),
        Vec::new(),
        jax::_src::core::PrimitiveRef::new(Primitive),
        params,
        Effects::new(),
        Arc::new("source"),
        Arc::new("ctx"),
    )
}

fn direct(value: &Jaxpr) -> CoreIrValue {
    Arc::new(value.clone())
}

fn params(entries: impl IntoIterator<Item = (&'static str, CoreIrValue)>) -> JaxprParams {
    Arc::new(std::sync::RwLock::new(
        entries
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect(),
    ))
}

#[test]
fn params_are_lazy_one_level_ordered_and_identity_preserving() {
    let first = jaxpr(Vec::new());
    let second = jaxpr(Vec::new());
    let nested = JaxprTuple::new(vec![
        Arc::new(JaxprTuple::new(vec![direct(&second)])) as CoreIrValue
    ]);
    let list = vec![direct(&second)];
    let shared = params([
        ("first", direct(&first)),
        (
            "tuple",
            Arc::new(JaxprTuple::new(vec![direct(&second), Arc::new(1_i32)])) as CoreIrValue,
        ),
        ("nested", Arc::new(nested) as CoreIrValue),
        ("list", Arc::new(list) as CoreIrValue),
    ]);

    let mut iter = jaxprs_in_params(&shared);
    assert!(Arc::strong_count(&shared) >= 2);
    assert!(iter.next().unwrap().unwrap() == first);
    assert!(iter.next().unwrap().unwrap() == second);
    assert!(iter.next().is_none());
    assert!(jaxprs_in_params(&shared).next().unwrap().unwrap() == first);
}

#[test]
fn value_replacements_are_live_and_structural_changes_fail_and_fuse() {
    let first = jaxpr(Vec::new());
    let second = jaxpr(Vec::new());
    let shared = params([("value", direct(&first)), ("later", Arc::new(0_i32))]);
    let mut iter = jaxprs_in_params(&shared);
    assert!(iter.next().unwrap().unwrap() == first);
    shared
        .write()
        .unwrap()
        .insert("later".to_owned(), direct(&second));
    assert!(iter.next().unwrap().unwrap() == second);

    shared
        .write()
        .unwrap()
        .insert("new".to_owned(), direct(&first));
    let error = iter.next().unwrap().unwrap_err();
    assert_eq!(error.class, SourceErrorClass::RuntimeError);
    assert_eq!(
        error.to_string(),
        "dictionary changed size during iteration"
    );
    assert!(iter.next().is_none());
}

#[test]
fn replacement_before_first_advance_is_observed() {
    let first = jaxpr(Vec::new());
    let second = jaxpr(Vec::new());
    let shared = params([("value", direct(&first))]);
    let mut iter = jaxprs_in_params(&shared);
    shared
        .write()
        .unwrap()
        .insert("value".to_owned(), direct(&second));
    assert!(iter.next().unwrap().unwrap() == second);
}

#[test]
fn subjaxprs_uses_live_equation_cursor_and_pending_tuple() {
    let first = jaxpr(Vec::new());
    let second = jaxpr(Vec::new());
    let first_params = params([(
        "tuple",
        Arc::new(JaxprTuple::new(vec![direct(&first), direct(&second)])) as CoreIrValue,
    )]);
    let root = jaxpr(vec![eqn(first_params)]);
    let mut iter = subjaxprs(&root);
    assert!(iter.next().unwrap().unwrap() == first);
    root.eqns()
        .write()
        .unwrap()
        .push(eqn(params([("j", direct(&second))])));
    assert!(iter.next().unwrap().unwrap() == second);
    assert!(iter.next().unwrap().unwrap() == second);
    assert!(iter.next().is_none());
}

#[test]
fn subjaxprs_removal_uses_the_live_index_cursor() {
    let first = jaxpr(Vec::new());
    let second = jaxpr(Vec::new());
    let root = jaxpr(vec![
        eqn(params([("first", direct(&first))])),
        eqn(params([("second", direct(&second))])),
    ]);
    let mut iter = subjaxprs(&root);
    assert!(iter.next().unwrap().unwrap() == first);
    root.eqns().write().unwrap().remove(0);
    assert!(iter.next().is_none());
}

struct FailingValues;

impl Iterator for FailingValues {
    type Item = Result<CoreIrValue, SourceError>;

    fn next(&mut self) -> Option<Self::Item> {
        Some(Err(SourceError::with_cause(
            SourceErrorClass::ProviderError,
            "values failed",
            std::io::Error::other("cause"),
        )))
    }
}

struct FailingProvider;

impl JaxprTraversalProvider for FailingProvider {
    fn values_iter(&self) -> Result<JaxprValueIterator, SourceError> {
        Ok(Box::new(FailingValues))
    }

    fn tuple_iter(&self, _value: &CoreIrValue) -> Result<Option<JaxprValueIterator>, SourceError> {
        Ok(None)
    }

    fn as_jaxpr(&self, _value: &CoreIrValue) -> Result<Option<Jaxpr>, SourceError> {
        Ok(None)
    }
}

struct StandardProvider {
    value: CoreIrValue,
}

impl JaxprTraversalProvider for StandardProvider {
    fn values_iter(&self) -> Result<JaxprValueIterator, SourceError> {
        Ok(Box::new(std::iter::once(Ok(self.value.clone()))))
    }

    fn tuple_iter(&self, _value: &CoreIrValue) -> Result<Option<JaxprValueIterator>, SourceError> {
        Ok(None)
    }

    fn as_jaxpr(&self, value: &CoreIrValue) -> Result<Option<Jaxpr>, SourceError> {
        Ok(value.downcast_ref::<Jaxpr>().cloned())
    }
}

#[test]
fn provider_accepts_standard_iterator_adapters() {
    let value = jaxpr(Vec::new());
    let mut iter = jax::_src::core::jaxprs_in_params_from_provider(StandardProvider {
        value: direct(&value),
    });
    assert!(iter.next().unwrap().unwrap() == value);
    assert!(iter.next().is_none());
}

#[derive(Clone, Copy)]
enum FailureStage {
    ValuesFactory,
    ValuesNext,
    TupleClassification,
    TupleNext,
    JaxprClassification,
}

struct StageProvider {
    stage: FailureStage,
    value: CoreIrValue,
}

struct StageValues {
    stage: FailureStage,
    value: CoreIrValue,
    yielded: bool,
}

impl Iterator for StageValues {
    type Item = Result<CoreIrValue, SourceError>;

    fn next(&mut self) -> Option<Self::Item> {
        if matches!(self.stage, FailureStage::ValuesNext) {
            return Some(Err(SourceError::new(
                SourceErrorClass::ProviderError,
                "values next failed",
            )));
        }
        if self.yielded {
            None
        } else {
            self.yielded = true;
            Some(Ok(self.value.clone()))
        }
    }
}

struct StageItems;

impl Iterator for StageItems {
    type Item = Result<CoreIrValue, SourceError>;

    fn next(&mut self) -> Option<Self::Item> {
        Some(Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "tuple next failed",
        )))
    }
}

impl JaxprTraversalProvider for StageProvider {
    fn values_iter(&self) -> Result<JaxprValueIterator, SourceError> {
        if matches!(self.stage, FailureStage::ValuesFactory) {
            return Err(SourceError::new(
                SourceErrorClass::ProviderError,
                "values factory failed",
            ));
        }
        Ok(Box::new(StageValues {
            stage: self.stage,
            value: self.value.clone(),
            yielded: false,
        }))
    }

    fn tuple_iter(&self, _value: &CoreIrValue) -> Result<Option<JaxprValueIterator>, SourceError> {
        match self.stage {
            FailureStage::TupleClassification => Err(SourceError::new(
                SourceErrorClass::ProviderError,
                "tuple classification failed",
            )),
            FailureStage::TupleNext => Ok(Some(Box::new(StageItems))),
            _ => Ok(None),
        }
    }

    fn as_jaxpr(&self, _value: &CoreIrValue) -> Result<Option<Jaxpr>, SourceError> {
        if matches!(self.stage, FailureStage::JaxprClassification) {
            return Err(SourceError::new(
                SourceErrorClass::ProviderError,
                "Jaxpr classification failed",
            ));
        }
        Ok(None)
    }
}

#[test]
fn every_provider_failure_stage_is_fused() {
    let value = Arc::new(0_i32) as CoreIrValue;
    let stages = [
        (FailureStage::ValuesFactory, "values factory failed"),
        (FailureStage::ValuesNext, "values next failed"),
        (
            FailureStage::TupleClassification,
            "tuple classification failed",
        ),
        (FailureStage::TupleNext, "tuple next failed"),
        (
            FailureStage::JaxprClassification,
            "Jaxpr classification failed",
        ),
    ];
    for (stage, message) in stages {
        let mut iter = jax::_src::core::jaxprs_in_params_from_provider(StageProvider {
            stage,
            value: value.clone(),
        });
        let error = iter.next().unwrap().unwrap_err();
        assert_eq!(error.class, SourceErrorClass::ProviderError);
        assert_eq!(error.to_string(), message);
        assert!(iter.next().is_none());
    }
}

#[test]
fn provider_failure_preserves_class_cause_and_is_fused() {
    let provider = Arc::new(FailingProvider);
    let mut iter = jax::_src::core::jaxprs_in_params_with_provider(provider);
    let error = iter.next().unwrap().unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert_eq!(error.to_string(), "values failed");
    assert!(error.source().is_some());
    assert!(iter.next().is_none());
}

#[test]
fn function_and_macro_forms_share_the_same_iterator() {
    let value = jaxpr(Vec::new());
    let shared = params([("j", direct(&value))]);
    assert_eq!(jax::jaxprs_in_params!(&shared).count(), 1);
    assert_eq!(jax::subjaxprs!(&jaxpr(vec![eqn(shared)])).count(), 1);
}

#[test]
fn typed_provider_does_not_classify_plain_vec_as_tuple() {
    let value = jaxpr(Vec::new());
    let mut map = IndexMap::new();
    map.insert(
        "list".to_owned(),
        Arc::new(vec![direct(&value)]) as CoreIrValue,
    );
    assert!(
        jaxprs_in_params(&Arc::new(std::sync::RwLock::new(map)))
            .next()
            .is_none()
    );
}
