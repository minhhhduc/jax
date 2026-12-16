use std::collections::HashMap;
use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use jax::_src::config::{
    ConfigError, ConfigMetadata, NativeConfigProvider, NativeSlot, UserConfig, make_user_context,
};
use jax::_src::core::SourceErrorClass;
use jax::_src::util::_original_func;
use jax::macros::_src::config::make_user_context;

#[derive(Clone, Debug, Eq, PartialEq)]
struct Value(Arc<String>);

impl Value {
    fn new(value: &str) -> Self {
        Self(Arc::new(value.to_owned()))
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ProviderError(&'static str);

impl fmt::Display for ProviderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}
impl Error for ProviderError {}

#[derive(Default)]
struct Inner {
    next: u64,
    global: HashMap<u64, Value>,
    local: HashMap<u64, NativeSlot<Value>>,
    registrations: Vec<(String, ConfigMetadata)>,
}

#[derive(Default)]
struct Provider {
    inner: Mutex<Inner>,
    fail_swap: AtomicBool,
    fail_set_local: AtomicBool,
    swap_callback: Mutex<Option<Box<dyn Fn() + Send + Sync>>>,
}

impl Provider {
    fn set_swap_callback(&self, callback: Option<Box<dyn Fn() + Send + Sync>>) {
        *self.swap_callback.lock().unwrap() = callback;
    }
}

impl NativeConfigProvider for Provider {
    type Value = Value;
    type Id = u64;
    type Error = ProviderError;

    fn register(
        &self,
        name: &str,
        default: Value,
        metadata: ConfigMetadata,
    ) -> Result<u64, ProviderError> {
        let mut inner = self.inner.lock().unwrap();
        let id = inner.next;
        inner.next += 1;
        inner.global.insert(id, default);
        inner.registrations.push((name.to_owned(), metadata));
        Ok(id)
    }

    fn is_none(&self, _value: &Value) -> bool {
        false
    }

    fn get(&self, id: u64) -> Result<Value, ProviderError> {
        let inner = self.inner.lock().unwrap();
        if let Some(NativeSlot::Value(value)) = inner.local.get(&id) {
            return Ok(value.clone());
        }
        inner
            .global
            .get(&id)
            .cloned()
            .ok_or(ProviderError("unknown id"))
    }

    fn get_global(&self, id: u64) -> Result<Value, ProviderError> {
        self.inner
            .lock()
            .unwrap()
            .global
            .get(&id)
            .cloned()
            .ok_or(ProviderError("unknown id"))
    }

    fn get_local(&self, id: u64) -> Result<NativeSlot<Value>, ProviderError> {
        Ok(self
            .inner
            .lock()
            .unwrap()
            .local
            .get(&id)
            .cloned()
            .unwrap_or(NativeSlot::Unset))
    }

    fn set_global(&self, id: u64, value: Value) -> Result<(), ProviderError> {
        let mut inner = self.inner.lock().unwrap();
        if !inner.global.contains_key(&id) {
            return Err(ProviderError("unknown id"));
        }
        inner.global.insert(id, value);
        Ok(())
    }

    fn set_local(&self, id: u64, value: NativeSlot<Value>) -> Result<(), ProviderError> {
        if self.fail_set_local.load(Ordering::SeqCst) {
            return Err(ProviderError("set_local failed"));
        }
        let mut inner = self.inner.lock().unwrap();
        match value {
            NativeSlot::Unset => {
                inner.local.remove(&id);
            }
            NativeSlot::Value(value) => {
                inner.local.insert(id, NativeSlot::Value(value));
            }
        }
        Ok(())
    }

    fn swap_local(
        &self,
        id: u64,
        value: NativeSlot<Value>,
    ) -> Result<NativeSlot<Value>, ProviderError> {
        if self.fail_swap.load(Ordering::SeqCst) {
            return Err(ProviderError("swap_local failed"));
        }
        let previous = {
            let mut inner = self.inner.lock().unwrap();
            let previous = inner.local.remove(&id).unwrap_or(NativeSlot::Unset);
            inner.local.insert(id, value);
            previous
        };
        let callback = self.swap_callback.lock().unwrap().take();
        if let Some(callback) = callback {
            callback();
        }
        Ok(previous)
    }

    fn jit_configs(&self) -> Result<Vec<Value>, ProviderError> {
        Ok(Vec::new())
    }
    fn jit_config_names(&self) -> Result<Vec<String>, ProviderError> {
        Ok(Vec::new())
    }
    fn trace_context(&self) -> Result<Vec<Value>, ProviderError> {
        Ok(Vec::new())
    }
    fn trace_context_names(&self) -> Result<Vec<String>, ProviderError> {
        Ok(Vec::new())
    }
    fn jaxpr_eqn_ctx_vals(&self) -> Result<Vec<Value>, ProviderError> {
        Ok(Vec::new())
    }
    fn jaxpr_eqn_ctx_names(&self) -> Result<Vec<String>, ProviderError> {
        Ok(Vec::new())
    }
    fn swap_local_jaxpr_eqn_ctx(
        &self,
        _values: &[NativeSlot<Value>],
    ) -> Result<Vec<NativeSlot<Value>>, ProviderError> {
        Ok(Vec::new())
    }
    fn set_local_jaxpr_eqn_ctx(&self, _values: &[NativeSlot<Value>]) -> Result<(), ProviderError> {
        Ok(())
    }
}

fn provider() -> Arc<Provider> {
    Arc::new(Provider::default())
}

#[test]
fn user_config_registers_directly_delegates_and_aliases() {
    let provider = provider();
    let calls = AtomicUsize::new(0);
    let config = make_user_context!(
        {
            calls.fetch_add(1, Ordering::SeqCst);
            Arc::clone(&provider)
        },
        Value::new("default")
    )
    .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(config.value().unwrap(), Value::new("default"));
    assert_eq!(config.get_global().unwrap(), Value::new("default"));
    assert_eq!(
        provider.inner.lock().unwrap().registrations,
        vec![(
            "user_context".to_owned(),
            ConfigMetadata {
                include_in_jit_key: true,
                include_in_trace_context: true,
                include_in_jaxpr_eqn_ctx: false,
            }
        )]
    );
    let second = make_user_context(Arc::clone(&provider), Value::new("second")).unwrap();
    assert_eq!(second.value().unwrap(), Value::new("second"));
    assert_eq!(provider.inner.lock().unwrap().registrations.len(), 2);

    let alias = config.clone();
    alias.set_global(Value::new("global")).unwrap();
    assert_eq!(config.value().unwrap(), Value::new("global"));

    let descriptor = UserConfig::<Provider>::__jax_property_value();
    let getter = _original_func(descriptor.as_callable()).unwrap();
    assert_eq!(getter(&config).unwrap(), Value::new("global"));
}

#[test]
fn user_context_reenters_overwrites_previous_and_does_not_drop_restore() {
    let provider = provider();
    let config = make_user_context!(Arc::clone(&provider), Value::new("default")).unwrap();
    let first = config.call(Value::new("first"));
    let second = config.call(Value::new("second"));

    let before_enter = first.exit().unwrap_err();
    assert!(matches!(before_enter, ConfigError::UserContextNotEntered));
    assert_eq!(
        before_enter.source_class(),
        Some(SourceErrorClass::AttributeError)
    );
    assert!(std::error::Error::source(&before_enter).is_none());

    first.enter().unwrap();
    second.enter().unwrap();
    first.enter().unwrap();
    assert_eq!(config.value().unwrap(), Value::new("first"));
    first.exit().unwrap();
    assert_eq!(config.value().unwrap(), Value::new("second"));
    first.exit().unwrap();
    assert_eq!(config.value().unwrap(), Value::new("second"));

    let dropped = config.call(Value::new("retained"));
    dropped.enter().unwrap();
    drop(dropped);
    assert_eq!(config.value().unwrap(), Value::new("retained"));
}

#[test]
fn context_aliases_share_previous_and_swap_callback_can_reenter() {
    let provider = provider();
    let config = make_user_context!(Arc::clone(&provider), Value::new("default")).unwrap();
    let context = config.call(Value::new("outer"));
    let alias = context.clone();

    context.enter().unwrap();
    alias.enter().unwrap();
    alias.exit().unwrap();
    assert_eq!(config.value().unwrap(), Value::new("outer"));
    context.exit().unwrap();
    assert_eq!(config.value().unwrap(), Value::new("outer"));

    let reentrant = config.call(Value::new("reentrant"));
    let callback_context = reentrant.clone();
    let callback_calls = Arc::new(AtomicUsize::new(0));
    let callback_calls_in_callback = Arc::clone(&callback_calls);
    provider.set_swap_callback(Some(Box::new(move || {
        callback_calls_in_callback.fetch_add(1, Ordering::SeqCst);
        callback_context.enter().unwrap();
    })));
    reentrant.enter().unwrap();
    assert_eq!(callback_calls.load(Ordering::SeqCst), 1);
    reentrant.exit().unwrap();
    assert_eq!(config.value().unwrap(), Value::new("outer"));
}

#[test]
fn user_context_preserves_provider_errors_without_classifying_them() {
    let provider = provider();
    let config = make_user_context(Arc::clone(&provider), Value::new("default")).unwrap();
    let context = config.call(Value::new("new"));
    provider.fail_swap.store(true, Ordering::SeqCst);
    let error = context.enter().unwrap_err();
    assert!(matches!(
        error,
        ConfigError::Provider(ProviderError("swap_local failed"))
    ));
    assert!(
        std::error::Error::source(&error)
            .and_then(|source| source.downcast_ref::<ProviderError>())
            .is_some()
    );
    assert_eq!(error.source_class(), None);
}
