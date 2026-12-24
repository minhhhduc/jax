use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use jax::_src::core::{
    ConcreteValueProvider, CoreIrValue, SourceError, SourceErrorClass, concrete_or_error,
    is_concrete, to_concrete_value,
};
use jax::_src::errors::TracerErrorInfo;

struct Info;

impl TracerErrorInfo for Info {
    fn error_repr(&self) -> Result<String, SourceError> {
        Ok("traced value".to_owned())
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        Ok("traced value".to_owned())
    }
}

struct Provider {
    tracer: bool,
    concrete: Option<CoreIrValue>,
    is_tracer_calls: Arc<AtomicUsize>,
    to_concrete_calls: Arc<AtomicUsize>,
    info_calls: Arc<AtomicUsize>,
}

impl ConcreteValueProvider for Provider {
    fn is_tracer(&self, _value: &CoreIrValue) -> Result<bool, SourceError> {
        self.is_tracer_calls.fetch_add(1, Ordering::SeqCst);
        Ok(self.tracer)
    }

    fn to_concrete_value(&self, _value: &CoreIrValue) -> Result<Option<CoreIrValue>, SourceError> {
        self.to_concrete_calls.fetch_add(1, Ordering::SeqCst);
        Ok(self.concrete.clone())
    }

    fn tracer_error_info(
        &self,
        _value: &CoreIrValue,
    ) -> Result<Arc<dyn TracerErrorInfo>, SourceError> {
        self.info_calls.fetch_add(1, Ordering::SeqCst);
        Ok(Arc::new(Info))
    }
}

fn provider(tracer: bool, concrete: Option<CoreIrValue>) -> Provider {
    Provider {
        tracer,
        concrete,
        is_tracer_calls: Arc::new(AtomicUsize::new(0)),
        to_concrete_calls: Arc::new(AtomicUsize::new(0)),
        info_calls: Arc::new(AtomicUsize::new(0)),
    }
}

#[test]
fn concrete_branches_preserve_none_identity_and_force_order() {
    let plain = Arc::new(7_i64) as CoreIrValue;
    let plain_provider = provider(false, None);
    let converted = to_concrete_value(&plain, &plain_provider).unwrap().unwrap();
    assert!(Arc::ptr_eq(&plain, &converted));
    assert!(is_concrete(&plain, &plain_provider).unwrap());
    assert_eq!(plain_provider.to_concrete_calls.load(Ordering::SeqCst), 0);
    assert_eq!(plain_provider.info_calls.load(Ordering::SeqCst), 0);

    let none = jax::_src::tree_util::rusttree_none();
    let none_provider = provider(false, None);
    assert!(!is_concrete(&none, &none_provider).unwrap());
    let retained = concrete_or_error(
        None::<fn(&CoreIrValue) -> Result<CoreIrValue, SourceError>>,
        &none,
        "static index",
        &none_provider,
    )
    .unwrap();
    assert!(Arc::ptr_eq(&none, &retained));
    assert_eq!(none_provider.to_concrete_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn tracer_conversion_rejects_or_forces_once_with_original_error() {
    let tracer = Arc::new(()) as CoreIrValue;
    let rejected_provider = provider(true, None);
    let force_calls = Arc::new(AtomicUsize::new(0));
    let calls = Arc::clone(&force_calls);
    let error = concrete_or_error(
        Some(move |_value: &CoreIrValue| {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::new(1_i64) as CoreIrValue)
        }),
        &tracer,
        "expected a static index",
        &rejected_provider,
    )
    .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ConcretizationTypeError);
    assert!(error.message.contains("expected a static index"));
    assert_eq!(force_calls.load(Ordering::SeqCst), 0);
    assert_eq!(
        rejected_provider.to_concrete_calls.load(Ordering::SeqCst),
        1
    );
    assert_eq!(rejected_provider.info_calls.load(Ordering::SeqCst), 1);

    let concrete = Arc::new(4_i64) as CoreIrValue;
    let accepted_provider = provider(true, Some(Arc::clone(&concrete)));
    let force_calls = Arc::new(AtomicUsize::new(0));
    let calls = Arc::clone(&force_calls);
    let forced = jax::macros::_src::core::concrete_or_error!(
        Some(move |value: &CoreIrValue| {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::clone(value))
        }),
        &tracer,
        "force",
        &accepted_provider,
    )
    .unwrap();
    assert!(Arc::ptr_eq(&forced, &concrete));
    assert_eq!(force_calls.load(Ordering::SeqCst), 1);
    assert_eq!(accepted_provider.info_calls.load(Ordering::SeqCst), 0);
    assert!(Arc::ptr_eq(
        &jax::macros::_src::core::concrete_or_error!(
            None::<fn(&CoreIrValue) -> Result<CoreIrValue, SourceError>>,
            &tracer,
            &accepted_provider,
        )
        .unwrap(),
        &concrete,
    ));
}
