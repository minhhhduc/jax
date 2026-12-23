use std::collections::HashMap;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::ThreadId;

use num_bigint::BigInt;

use jax::_src::config::{
    BoolStateOptions, Config, ConfigError, ConfigHookError, ConfigMetadata, ConfigParseError,
    ExplicitX64Mode, NativeConfigProvider, NativeSlot, NumpyDtypePromotion, SourceEnumInput,
    SourceEnumValue, SourceErrorClass, SourceNumericDiagnostic, SourceNumericInput,
    SourceNumericValue, SourceOptionalBoolValue, SourceOptionalStringStateValue, SourceStringInput,
    SourceStringStateValue, SourceStringValue, SourceTruthiness, SourceValueDiagnostic,
    StateOptions, StringStateOptions, bool_env_from, bool_state, enum_state_parser_with_validator,
    float_state_parser, int_env_from, int_state_parser_with_validator, optional_string_state,
    optional_string_state_parser, parse_bool_value, register_check_states_from,
    register_debug_states_from, register_export_states_from, register_initial_states_from,
    string_state, string_state_parser,
};

#[derive(Clone, Debug, Eq, PartialEq)]
enum Value {
    Bool(bool),
    Int(i64),
    Explicit(ExplicitX64Mode),
    Promotion(NumpyDtypePromotion),
    String(String),
    Float(String),
    Custom { repr: String, display: String },
    None,
}

static NUMERIC_DIAGNOSTIC_CALLS: AtomicUsize = AtomicUsize::new(0);
static STRING_DIAGNOSTIC_CALLS: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Debug, Eq, PartialEq)]
struct CodecError(&'static str);
impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for CodecError {}

impl From<bool> for Value {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}
impl From<BigInt> for Value {
    fn from(value: BigInt) -> Self {
        Self::Int(
            value
                .to_string()
                .parse()
                .expect("focused config test uses i64 values"),
        )
    }
}
impl From<String> for Value {
    fn from(value: String) -> Self {
        Self::String(value)
    }
}
impl From<ExplicitX64Mode> for Value {
    fn from(value: ExplicitX64Mode) -> Self {
        Self::Explicit(value)
    }
}
impl From<NumpyDtypePromotion> for Value {
    fn from(value: NumpyDtypePromotion) -> Self {
        Self::Promotion(value)
    }
}

impl TryFrom<Value> for bool {
    type Error = CodecError;
    fn try_from(value: Value) -> Result<Self, CodecError> {
        match value {
            Value::Bool(value) => Ok(value),
            _ => Err(CodecError("not bool")),
        }
    }
}
impl TryFrom<Value> for ExplicitX64Mode {
    type Error = CodecError;
    fn try_from(value: Value) -> Result<Self, CodecError> {
        match value {
            Value::Explicit(value) => Ok(value),
            Value::String(value) => match value.as_str() {
                "warn" => Ok(Self::Warn),
                "error" => Ok(Self::Error),
                "allow" => Ok(Self::Allow),
                _ => Err(CodecError("invalid explicit enum")),
            },
            _ => Err(CodecError("not explicit enum")),
        }
    }
}
impl TryFrom<Value> for NumpyDtypePromotion {
    type Error = CodecError;
    fn try_from(value: Value) -> Result<Self, CodecError> {
        match value {
            Value::Promotion(value) => Ok(value),
            Value::String(value) => match value.as_str() {
                "standard" => Ok(Self::Standard),
                "strict" => Ok(Self::Strict),
                _ => Err(CodecError("invalid promotion enum")),
            },
            _ => Err(CodecError("not promotion enum")),
        }
    }
}
impl SourceTruthiness for Value {
    fn source_truthy(&self) -> Result<bool, ConfigParseError> {
        match self {
            Value::Bool(value) => Ok(*value),
            Value::String(value) => Ok(!value.is_empty()),
            Value::None => Ok(false),
            Value::Explicit(_)
            | Value::Promotion(_)
            | Value::Int(_)
            | Value::Float(_)
            | Value::Custom { .. } => Err(ConfigParseError::new("invalid truthiness")),
        }
    }
}

impl SourceOptionalBoolValue for Value {
    fn source_optional_truthy(&self) -> Result<Option<bool>, ConfigParseError> {
        match self {
            Value::None => Ok(None),
            value => value.source_truthy().map(Some),
        }
    }

    fn source_none() -> Self {
        Value::None
    }
}

impl SourceNumericValue for Value {
    fn source_numeric_input(&self) -> SourceNumericInput {
        match self {
            Value::None => SourceNumericInput::None,
            Value::Bool(_) | Value::Int(_) => SourceNumericInput::Integer,
            Value::Float(_) => SourceNumericInput::Float,
            Value::String(_) | Value::Explicit(_) | Value::Promotion(_) | Value::Custom { .. } => {
                SourceNumericInput::Other
            }
        }
    }

    fn source_numeric_diagnostic(&self) -> Result<SourceNumericDiagnostic, ConfigParseError> {
        NUMERIC_DIAGNOSTIC_CALLS.fetch_add(1, Ordering::SeqCst);
        if matches!(
            self,
            Value::Custom { display, .. } if display == "diagnostic-failure"
        ) {
            return Err(ConfigParseError::with_source(
                "numeric diagnostic failed",
                CodecError("diagnostic callback failure"),
            ));
        }
        Ok(match self {
            Value::Bool(value) => SourceNumericDiagnostic {
                repr: if *value { "True" } else { "False" }.into(),
                type_name: "<class 'bool'>".into(),
            },
            Value::Int(value) => SourceNumericDiagnostic {
                repr: value.to_string(),
                type_name: "<class 'int'>".into(),
            },
            Value::Float(value) | Value::String(value) => SourceNumericDiagnostic {
                repr: value.clone(),
                type_name: if matches!(self, Value::Float(_)) {
                    "<class 'float'>"
                } else {
                    "<class 'str'>"
                }
                .into(),
            },
            Value::None => SourceNumericDiagnostic {
                repr: "None".into(),
                type_name: "<class 'NoneType'>".into(),
            },
            Value::Explicit(_) | Value::Promotion(_) => SourceNumericDiagnostic {
                repr: "<enum>".into(),
                type_name: "<enum 'ConfigEnum'>".into(),
            },
            Value::Custom { display, .. } => SourceNumericDiagnostic {
                repr: display.clone(),
                type_name: "<class 'CustomValue'>".into(),
            },
        })
    }
}

impl SourceStringValue for Value {
    fn source_string_input(&self) -> SourceStringInput<'_> {
        match self {
            Value::None => SourceStringInput::None,
            Value::String(value) => SourceStringInput::ExactString(value),
            Value::Promotion(value) => SourceStringInput::StringSubclass(match value {
                NumpyDtypePromotion::Standard => "standard",
                NumpyDtypePromotion::Strict => "strict",
            }),
            Value::Bool(_)
            | Value::Int(_)
            | Value::Float(_)
            | Value::Explicit(_)
            | Value::Custom { .. } => SourceStringInput::Other,
        }
    }

    fn source_string_diagnostic(&self) -> Result<SourceValueDiagnostic, ConfigParseError> {
        STRING_DIAGNOSTIC_CALLS.fetch_add(1, Ordering::SeqCst);
        if matches!(
            self,
            Value::Custom { display, .. } if display == "string-diagnostic-failure"
        ) {
            return Err(ConfigParseError::with_source(
                "string diagnostic failed",
                CodecError("string diagnostic callback failure"),
            ));
        }
        Ok(match self {
            Value::None => SourceValueDiagnostic {
                repr: "None".into(),
                type_name: "<class 'NoneType'>".into(),
            },
            Value::Bool(value) => SourceValueDiagnostic {
                repr: if *value { "True" } else { "False" }.into(),
                type_name: "<class 'bool'>".into(),
            },
            Value::Int(value) => SourceValueDiagnostic {
                repr: value.to_string(),
                type_name: "<class 'int'>".into(),
            },
            Value::Float(value) => SourceValueDiagnostic {
                repr: value.clone(),
                type_name: "<class 'float'>".into(),
            },
            Value::String(value) => SourceValueDiagnostic {
                repr: value.clone(),
                type_name: "<class 'str'>".into(),
            },
            Value::Explicit(_) | Value::Promotion(_) => SourceValueDiagnostic {
                repr: "<enum>".into(),
                type_name: "<enum 'ConfigEnum'>".into(),
            },
            Value::Custom { display, .. } => SourceValueDiagnostic {
                repr: display.clone(),
                type_name: "<class 'CustomValue'>".into(),
            },
        })
    }
}

impl SourceStringStateValue for Value {
    fn from_source_string(value: String) -> Self {
        Value::String(value)
    }
}

impl SourceOptionalStringStateValue for Value {
    fn source_none() -> Self {
        Value::None
    }
}

impl SourceEnumValue<ExplicitX64Mode> for Value {
    fn source_enum_input(&self) -> Result<SourceEnumInput<ExplicitX64Mode>, ConfigParseError> {
        Ok(match self {
            Value::String(value) => SourceEnumInput::String(value.clone()),
            Value::Explicit(value) => SourceEnumInput::Enum(*value),
            Value::Bool(value) => SourceEnumInput::Other {
                repr: if *value {
                    "True".into()
                } else {
                    "False".into()
                },
                type_name: "<class 'bool'>".into(),
            },
            Value::Int(value) => SourceEnumInput::Other {
                repr: value.to_string(),
                type_name: "<class 'int'>".into(),
            },
            Value::None => SourceEnumInput::Other {
                repr: "None".into(),
                type_name: "<class 'NoneType'>".into(),
            },
            Value::Promotion(_) => SourceEnumInput::Other {
                repr: "<promotion>".into(),
                type_name: "<enum 'NumpyDtypePromotion'>".into(),
            },
            Value::Float(value) => SourceEnumInput::Other {
                repr: value.clone(),
                type_name: "<class 'float'>".into(),
            },
            Value::Custom { repr: _, display } => SourceEnumInput::Other {
                repr: display.clone(),
                type_name: "<class 'CustomValue'>".into(),
            },
        })
    }
}

impl SourceEnumValue<NumpyDtypePromotion> for Value {
    fn source_enum_input(&self) -> Result<SourceEnumInput<NumpyDtypePromotion>, ConfigParseError> {
        Ok(match self {
            Value::String(value) => SourceEnumInput::String(value.clone()),
            Value::Promotion(value) => SourceEnumInput::Enum(*value),
            Value::Bool(value) => SourceEnumInput::Other {
                repr: if *value {
                    "True".into()
                } else {
                    "False".into()
                },
                type_name: "<class 'bool'>".into(),
            },
            Value::Int(value) => SourceEnumInput::Other {
                repr: value.to_string(),
                type_name: "<class 'int'>".into(),
            },
            Value::None => SourceEnumInput::Other {
                repr: "None".into(),
                type_name: "<class 'NoneType'>".into(),
            },
            Value::Explicit(_) => SourceEnumInput::Other {
                repr: "<explicit>".into(),
                type_name: "<enum 'ExplicitX64Mode'>".into(),
            },
            Value::Float(value) => SourceEnumInput::Other {
                repr: value.clone(),
                type_name: "<class 'float'>".into(),
            },
            Value::Custom { repr: _, display } => SourceEnumInput::Other {
                repr: display.clone(),
                type_name: "<class 'CustomValue'>".into(),
            },
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum Call {
    Register(String),
    Get(u64),
    GetGlobal(u64),
    GetLocal(u64),
    SetGlobal(u64),
    SetLocal(u64),
    SwapLocal(u64),
    Jit,
    JitNames,
    Trace,
    TraceNames,
    Jaxpr,
    JaxprNames,
    SwapJaxpr,
    SetJaxpr,
}

#[derive(Default)]
struct Inner {
    next: u64,
    names: Vec<String>,
    metadata: Vec<ConfigMetadata>,
    global: HashMap<u64, Value>,
    local: HashMap<(ThreadId, u64), Value>,
    calls: Vec<Call>,
}
#[derive(Default)]
struct Provider {
    inner: Mutex<Inner>,
    fail_set_local: AtomicBool,
}
#[derive(Clone, Debug, Eq, PartialEq)]
struct ProviderError(&'static str);
impl fmt::Display for ProviderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for ProviderError {}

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
        inner.names.push(name.into());
        inner.metadata.push(metadata);
        inner.global.insert(id, default);
        inner.calls.push(Call::Register(name.into()));
        Ok(id)
    }
    fn is_none(&self, value: &Value) -> bool {
        matches!(value, Value::None)
    }
    fn get(&self, id: u64) -> Result<Value, ProviderError> {
        let mut inner = self.inner.lock().unwrap();
        inner.calls.push(Call::Get(id));
        inner
            .local
            .get(&(std::thread::current().id(), id))
            .or_else(|| inner.global.get(&id))
            .cloned()
            .ok_or(ProviderError("unknown id"))
    }
    fn get_global(&self, id: u64) -> Result<Value, ProviderError> {
        let mut inner = self.inner.lock().unwrap();
        inner.calls.push(Call::GetGlobal(id));
        inner
            .global
            .get(&id)
            .cloned()
            .ok_or(ProviderError("unknown id"))
    }
    fn get_local(&self, id: u64) -> Result<NativeSlot<Value>, ProviderError> {
        let mut inner = self.inner.lock().unwrap();
        inner.calls.push(Call::GetLocal(id));
        Ok(inner
            .local
            .get(&(std::thread::current().id(), id))
            .cloned()
            .map_or(NativeSlot::Unset, NativeSlot::Value))
    }
    fn set_global(&self, id: u64, value: Value) -> Result<(), ProviderError> {
        let mut inner = self.inner.lock().unwrap();
        inner.calls.push(Call::SetGlobal(id));
        inner.global.insert(id, value);
        Ok(())
    }
    fn set_local(&self, id: u64, value: NativeSlot<Value>) -> Result<(), ProviderError> {
        if self.fail_set_local.load(Ordering::SeqCst) {
            return Err(ProviderError("set_local failed"));
        }
        let mut inner = self.inner.lock().unwrap();
        inner.calls.push(Call::SetLocal(id));
        let key = (std::thread::current().id(), id);
        match value {
            NativeSlot::Unset => {
                inner.local.remove(&key);
            }
            NativeSlot::Value(value) => {
                inner.local.insert(key, value);
            }
        }
        Ok(())
    }
    fn swap_local(
        &self,
        id: u64,
        value: NativeSlot<Value>,
    ) -> Result<NativeSlot<Value>, ProviderError> {
        let mut inner = self.inner.lock().unwrap();
        inner.calls.push(Call::SwapLocal(id));
        let key = (std::thread::current().id(), id);
        let previous = inner
            .local
            .remove(&key)
            .map_or(NativeSlot::Unset, NativeSlot::Value);
        if let NativeSlot::Value(value) = value {
            inner.local.insert(key, value);
        }
        Ok(previous)
    }
    fn jit_configs(&self) -> Result<Vec<Value>, ProviderError> {
        self.inner.lock().unwrap().calls.push(Call::Jit);
        Ok(Vec::new())
    }
    fn jit_config_names(&self) -> Result<Vec<String>, ProviderError> {
        self.inner.lock().unwrap().calls.push(Call::JitNames);
        Ok(Vec::new())
    }
    fn trace_context(&self) -> Result<Vec<Value>, ProviderError> {
        self.inner.lock().unwrap().calls.push(Call::Trace);
        Ok(Vec::new())
    }
    fn trace_context_names(&self) -> Result<Vec<String>, ProviderError> {
        self.inner.lock().unwrap().calls.push(Call::TraceNames);
        Ok(Vec::new())
    }
    fn jaxpr_eqn_ctx_vals(&self) -> Result<Vec<Value>, ProviderError> {
        self.inner.lock().unwrap().calls.push(Call::Jaxpr);
        Ok(Vec::new())
    }
    fn jaxpr_eqn_ctx_names(&self) -> Result<Vec<String>, ProviderError> {
        self.inner.lock().unwrap().calls.push(Call::JaxprNames);
        Ok(Vec::new())
    }
    fn swap_local_jaxpr_eqn_ctx(
        &self,
        values: &[NativeSlot<Value>],
    ) -> Result<Vec<NativeSlot<Value>>, ProviderError> {
        self.inner.lock().unwrap().calls.push(Call::SwapJaxpr);
        Ok(values.iter().map(|_| NativeSlot::Unset).collect())
    }
    fn set_local_jaxpr_eqn_ctx(&self, _values: &[NativeSlot<Value>]) -> Result<(), ProviderError> {
        self.inner.lock().unwrap().calls.push(Call::SetJaxpr);
        Ok(())
    }
}

fn config() -> (Arc<Provider>, Config<Provider>) {
    let provider = Arc::new(Provider::default());
    let config = Config::new(Arc::clone(&provider));
    (provider, config)
}

#[test]
fn bool_environment_and_custom_truthiness_preserve_source_errors() {
    let values = HashMap::from([(String::from("FLAG"), String::from("YeS"))]);
    assert!(bool_env_from("FLAG", false, |name| values.get(name).cloned()).unwrap());
    assert_eq!(
        bool_env_from("FLAG", false, |_| Some("é".into()))
            .unwrap_err()
            .to_string(),
        "invalid truth value 'é' for environment 'FLAG'"
    );
    assert!(parse_bool_value(&Value::String("x".into())).unwrap());
}

#[test]
fn bool_state_factory_preserves_source_order_metadata_and_lazy_validation() {
    let (provider, config) = config();
    let validator_calls = Arc::new(AtomicUsize::new(0));
    let lookup_calls = Arc::new(AtomicUsize::new(0));
    let validator_calls_for_option = Arc::clone(&validator_calls);
    let lookup_calls_for_factory = Arc::clone(&lookup_calls);
    let state = bool_state(
        &config,
        "JAX_DEMO_FLAG",
        false,
        "demo help",
        move |name| {
            lookup_calls_for_factory.fetch_add(1, Ordering::SeqCst);
            assert_eq!(name, "JAX_DEMO_FLAG");
            Some("yes".into())
        },
        BoolStateOptions {
            upgrade: true,
            extra_description: " extra".into(),
            include_in_jit_key: true,
            include_in_trace_context: true,
            validator: Some(Arc::new(move |value| {
                validator_calls_for_option.fetch_add(1, Ordering::SeqCst);
                assert!(matches!(value, Value::Bool(_) | Value::String(_)));
                Ok(())
            })),
            ..Default::default()
        },
    )
    .unwrap();

    assert_eq!(lookup_calls.load(Ordering::SeqCst), 1);
    assert_eq!(validator_calls.load(Ordering::SeqCst), 0);
    assert_eq!(state.name(), "jax_demo_flag");
    assert_eq!(state.value().unwrap(), Value::Bool(true));
    assert_eq!(config.option_type("jax_demo_flag").unwrap(), "bool");
    assert_eq!(
        config.metadata("jax_demo_flag").unwrap(),
        ConfigMetadata {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        }
    );
    assert_eq!(
        config.option_help("jax_demo_flag").unwrap(),
        "demo help  This will be enabled by default in future versions of JAX, at which point all uses of the flag will be considered deprecated (following the `API compatibility policy <https://docs.jax.dev/en/latest/api_compatibility.html>`_)."
    );
    assert_eq!(
        config.option_extra_description("jax_demo_flag").unwrap(),
        " extra (transient)"
    );

    state.set(Value::String(String::new())).unwrap();
    assert_eq!(validator_calls.load(Ordering::SeqCst), 1);
    assert_eq!(state.value().unwrap(), Value::Bool(false));
    let mut context = state.with_default().unwrap();
    context.enter().unwrap();
    assert_eq!(validator_calls.load(Ordering::SeqCst), 2);
    assert_eq!(state.value().unwrap(), Value::Bool(true));
    context.finish().unwrap();
    assert_eq!(state.value().unwrap(), Value::Bool(false));
    assert_eq!(provider.inner.lock().unwrap().names, vec!["jax_demo_flag"]);
}

#[test]
fn optional_bool_state_preserves_none_and_uses_shared_factory_metadata() {
    let (_provider, config) = config();
    let state = jax::_src::config::optional_bool_state(
        &config,
        "JAX_OPTIONAL_BOOL",
        None,
        "optional help",
        |_name| None,
        BoolStateOptions::default(),
    )
    .unwrap();
    assert_eq!(state.value().unwrap(), Value::None);
    assert_eq!(config.option_type("jax_optional_bool").unwrap(), "bool");
    state.set(Value::None).unwrap();
    assert_eq!(state.value().unwrap(), Value::None);
    state.set(Value::String("yes".into())).unwrap();
    assert_eq!(state.value().unwrap(), Value::Bool(true));
}

#[test]
fn bool_state_duplicate_checks_after_native_registration_and_initial_hook() {
    let (provider, config) = config();
    config
        .register_state("jax_duplicate", Value::Bool(false), StateOptions::default())
        .unwrap();
    let hook_calls = Arc::new(AtomicUsize::new(0));
    let hook_calls_for_option = Arc::clone(&hook_calls);
    let error = match bool_state(
        &config,
        "jax_duplicate",
        true,
        "duplicate",
        |_| None,
        BoolStateOptions {
            update_global_hook: Some(Arc::new(move |_value| {
                hook_calls_for_option.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })),
            ..Default::default()
        },
    ) {
        Ok(_) => panic!("duplicate bool state must be rejected"),
        Err(error) => error,
    };
    assert!(matches!(error, ConfigError::DuplicateOption(name) if name == "jax_duplicate"));
    assert_eq!(hook_calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        provider.inner.lock().unwrap().names,
        vec!["jax_duplicate", "jax_duplicate"]
    );
}

#[test]
fn string_state_factories_preserve_source_identity_environment_and_hooks() {
    let (_provider, config) = config();
    let hook_calls = Arc::new(AtomicUsize::new(0));
    let hook_calls_for_option = Arc::clone(&hook_calls);
    let state = string_state(
        &config,
        "JAX_STRING_FLAG",
        "default".to_owned(),
        "string help",
        |name| {
            assert_eq!(name, "JAX_STRING_FLAG");
            Some("from-env".into())
        },
        StringStateOptions {
            update_global_hook: Some(Arc::new(move |_value| {
                hook_calls_for_option.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(state.name(), "jax_string_flag");
    assert_eq!(state.value().unwrap(), Value::String("from-env".into()));
    assert_eq!(hook_calls.load(Ordering::SeqCst), 1);
    assert_eq!(config.option_type("jax_string_flag").unwrap(), "str");
    assert!(matches!(
        state.with_default(),
        Err(ConfigError::MissingContextValue(_))
    ));

    state
        .set(Value::Promotion(NumpyDtypePromotion::Strict))
        .unwrap();
    assert_eq!(
        state.value().unwrap(),
        Value::Promotion(NumpyDtypePromotion::Strict)
    );
    assert_eq!(hook_calls.load(Ordering::SeqCst), 2);
}

#[test]
fn optional_string_state_preserves_none_and_rejects_invalid_updates() {
    let (_provider, config) = config();
    let state = optional_string_state(
        &config,
        "JAX_OPTIONAL_STRING",
        None,
        "optional string help",
        |_name| None,
        StringStateOptions::default(),
    )
    .unwrap();
    assert_eq!(state.value().unwrap(), Value::None);
    state.set(Value::None).unwrap();
    state.set(Value::String("ok".into())).unwrap();
    let error = state.set(Value::Int(7)).unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::ValueError));
    assert_eq!(state.value().unwrap(), Value::String("ok".into()));
}

#[test]
fn initial_states_use_source_order_and_context_read_rules() {
    let (provider, config) = config();
    let initial = register_initial_states_from(&config, |name| {
        Some(
            match name {
                "JAX_ENABLE_X64" => "true",
                "JAX_EXPLICIT_X64_DTYPES" => "allow",
                "JAX_NUMPY_DTYPE_PROMOTION" => "strict",
                _ => unreachable!(),
            }
            .into(),
        )
    })
    .unwrap();
    assert!(initial.enable_x64.typed_value::<bool>().unwrap());
    assert_eq!(
        initial
            .explicit_x64_dtypes
            .typed_value::<ExplicitX64Mode>()
            .unwrap(),
        ExplicitX64Mode::Allow
    );
    assert_eq!(
        initial
            .numpy_dtype_promotion
            .typed_value::<NumpyDtypePromotion>()
            .unwrap(),
        NumpyDtypePromotion::Strict
    );
    assert!(config.read("jax_enable_x64").is_ok());
    assert!(config.read("jax_explicit_x64_dtypes").is_err());
    assert!(config.read("jax_numpy_dtype_promotion").is_err());
    config
        .update("jax_numpy_dtype_promotion", Value::String("strict".into()))
        .unwrap();
    assert_eq!(
        initial
            .numpy_dtype_promotion
            .typed_value::<NumpyDtypePromotion>()
            .unwrap(),
        NumpyDtypePromotion::Strict
    );
    assert_eq!(
        provider.inner.lock().unwrap().names,
        vec![
            "jax_explicit_x64_dtypes",
            "jax_numpy_dtype_promotion",
            "jax_enable_x64"
        ]
    );
}

#[test]
fn check_state_registrar_matches_source_order_environment_and_alias() {
    let (provider, config) = config();
    let lookups = Arc::new(Mutex::new(Vec::new()));
    let lookups_in_factory = Arc::clone(&lookups);
    let states = register_check_states_from(&config, move |name| {
        lookups_in_factory.lock().unwrap().push(name.to_owned());
        Some(match name {
            "JAX_ENABLE_CHECKS" => "true".to_owned(),
            "JAX_DEBUG_KEY_REUSE" => "true".to_owned(),
            "JAX_CHECK_TRACER_LEAKS" => "true".to_owned(),
            "JAX_CHECK_STATIC_INDICES" => "true".to_owned(),
            _ => panic!("unexpected environment lookup: {name}"),
        })
    })
    .unwrap();

    assert_eq!(
        *lookups.lock().unwrap(),
        vec![
            "JAX_ENABLE_CHECKS",
            "JAX_DEBUG_KEY_REUSE",
            "JAX_CHECK_TRACER_LEAKS",
            "JAX_CHECK_STATIC_INDICES",
        ]
    );
    assert!(states.enable_checks.typed_value::<bool>().unwrap());
    assert!(states.debug_key_reuse.typed_value::<bool>().unwrap());
    assert!(states.check_tracer_leaks.typed_value::<bool>().unwrap());
    assert!(states.check_static_indices.typed_value::<bool>().unwrap());
    assert_eq!(
        states.use_hlo_logistic_lowering.value().unwrap(),
        Value::None
    );
    assert_eq!(
        provider.inner.lock().unwrap().names,
        vec![
            "jax_enable_checks",
            "jax_debug_key_reuse",
            "jax_use_hlo_logistic_lowering",
            "jax_check_tracer_leaks",
            "jax_check_static_indices",
        ]
    );
    for name in [
        "jax_enable_checks",
        "jax_debug_key_reuse",
        "jax_use_hlo_logistic_lowering",
        "jax_check_tracer_leaks",
        "jax_check_static_indices",
    ] {
        assert!(config.read(name).is_err());
    }
    assert_eq!(
        config.metadata("jax_enable_checks").unwrap(),
        ConfigMetadata::default()
    );
    assert_eq!(
        config.metadata("jax_debug_key_reuse").unwrap(),
        ConfigMetadata {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        }
    );
    assert_eq!(
        config.metadata("jax_use_hlo_logistic_lowering").unwrap(),
        ConfigMetadata {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        }
    );
    assert_eq!(
        config.metadata("jax_check_static_indices").unwrap(),
        ConfigMetadata {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        }
    );

    let mut checking_leaks = states.checking_leaks().unwrap();
    checking_leaks.enter().unwrap();
    assert_eq!(
        states.check_tracer_leaks.typed_local::<bool>().unwrap(),
        Some(true)
    );
    checking_leaks.finish().unwrap();
    assert_eq!(
        states.check_tracer_leaks.typed_local::<bool>().unwrap(),
        None
    );
}

#[test]
fn raw_set_bypasses_parser_while_update_preserves_original_input() {
    let (provider, config) = config();
    let hooks = Arc::new(Mutex::new(Vec::new()));
    let state = config
        .register_state(
            "jax_bool",
            Value::Bool(true),
            StateOptions {
                parser: Some(Arc::new(|value| {
                    let value = value.source_truthy()?;
                    Ok(Value::Bool(value))
                })),
                global_hook: Some({
                    let hooks = Arc::clone(&hooks);
                    Arc::new(move |value| {
                        hooks.lock().unwrap().push(value);
                        Ok(())
                    })
                }),
                ..StateOptions::default()
            },
        )
        .unwrap();
    hooks.lock().unwrap().clear();
    state.set_global(Value::String(String::new())).unwrap();
    assert_eq!(state.value().unwrap(), Value::String(String::new()));
    state.set(Value::String("truthy".into())).unwrap();
    assert_eq!(state.value().unwrap(), Value::Bool(true));
    assert_eq!(*hooks.lock().unwrap(), vec![Value::Bool(true)]);
    config
        .update("jax_bool", Value::String(String::new()))
        .unwrap();
    assert_eq!(state.value().unwrap(), Value::Bool(false));
    assert!(
        config
            .update("jax_bool", Value::Explicit(ExplicitX64Mode::Warn))
            .is_err()
    );
    assert_eq!(state.value().unwrap(), Value::Bool(false));
    assert!(
        provider
            .inner
            .lock()
            .unwrap()
            .calls
            .contains(&Call::SetGlobal(0))
    );
}

#[test]
fn context_restoration_collapses_none_and_unset_for_source_hook() {
    let (_provider, config) = config();
    let hooks = Arc::new(Mutex::new(Vec::new()));
    let state = config
        .register_state(
            "jax_context",
            Value::Bool(false),
            StateOptions {
                default_context_manager_value: Some(Value::Bool(true)),
                thread_local_hook: Some({
                    let hooks = Arc::clone(&hooks);
                    Arc::new(move |value| {
                        hooks.lock().unwrap().push(value);
                        Ok(())
                    })
                }),
                ..StateOptions::default()
            },
        )
        .unwrap();
    let mut outer = state.with_default().unwrap();
    outer.enter().unwrap();
    let mut inner = state.with(NativeSlot::Value(Value::Bool(false))).unwrap();
    inner.enter().unwrap();
    inner.finish().unwrap();
    outer.finish().unwrap();
    assert_eq!(state.get_local().unwrap(), NativeSlot::Unset);
    assert_eq!(
        *hooks.lock().unwrap(),
        vec![
            Some(Value::Bool(true)),
            Some(Value::Bool(false)),
            Some(Value::Bool(true)),
            None
        ]
    );
    let mut none = state.with(NativeSlot::Value(Value::None)).unwrap();
    none.enter().unwrap();
    none.finish().unwrap();
    assert_eq!(hooks.lock().unwrap().last(), Some(&None));
}

#[test]
fn failed_enter_keeps_swap_without_drop_restore_but_manual_finish_works() {
    let (_provider, config) = config();
    let fail_once = Arc::new(AtomicBool::new(true));
    let events = Arc::new(Mutex::new(Vec::new()));
    let state = config
        .register_state(
            "jax_failed_enter",
            Value::Bool(false),
            StateOptions {
                thread_local_hook: Some({
                    let fail_once = Arc::clone(&fail_once);
                    let events = Arc::clone(&events);
                    Arc::new(move |value| {
                        events.lock().unwrap().push(value.clone());
                        if value == Some(Value::Bool(true))
                            && fail_once.swap(false, Ordering::SeqCst)
                        {
                            return Err(ConfigHookError::new("enter hook failed"));
                        }
                        Ok(())
                    })
                }),
                ..StateOptions::default()
            },
        )
        .unwrap();
    let mut manager = state.with(NativeSlot::Value(Value::Bool(true))).unwrap();
    assert!(manager.enter().is_err());
    assert_eq!(
        state.get_local().unwrap(),
        NativeSlot::Value(Value::Bool(true))
    );
    manager.finish().unwrap();
    assert_eq!(state.get_local().unwrap(), NativeSlot::Unset);
    assert_eq!(*events.lock().unwrap(), vec![Some(Value::Bool(true)), None]);
}

#[test]
fn panicking_enter_hook_is_not_retried_by_drop() {
    let (_provider, config) = config();
    let calls = Arc::new(AtomicUsize::new(0));
    let state = config
        .register_state(
            "jax_panicking_enter",
            Value::Bool(false),
            StateOptions {
                thread_local_hook: Some({
                    let calls = Arc::clone(&calls);
                    Arc::new(move |value| {
                        if value == Some(Value::Bool(true)) {
                            calls.fetch_add(1, Ordering::SeqCst);
                            panic!("enter hook panic");
                        }
                        Ok(())
                    })
                }),
                ..StateOptions::default()
            },
        )
        .unwrap();
    let mut manager = state.with(NativeSlot::Value(Value::Bool(true))).unwrap();
    assert!(catch_unwind(AssertUnwindSafe(|| manager.enter())).is_err());
    assert_eq!(
        state.get_local().unwrap(),
        NativeSlot::Value(Value::Bool(true))
    );
    drop(manager);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        state.get_local().unwrap(),
        NativeSlot::Value(Value::Bool(true))
    );
}

#[test]
fn finish_disables_drop_retry_when_provider_restore_fails() {
    let (provider, config) = config();
    let state = config
        .register_state(
            "jax_finish_error",
            Value::Bool(false),
            StateOptions {
                default_context_manager_value: Some(Value::Bool(true)),
                ..StateOptions::default()
            },
        )
        .unwrap();
    let mut manager = state.with_default().unwrap();
    manager.enter().unwrap();
    provider.fail_set_local.store(true, Ordering::SeqCst);
    let error = manager.finish().unwrap_err();
    assert!(error.to_string().contains("set_local failed"));
    assert_eq!(
        std::error::Error::source(&error)
            .expect("provider error source")
            .to_string(),
        "set_local failed"
    );
    drop(manager);
    assert_eq!(
        state.get_local().unwrap(),
        NativeSlot::Value(Value::Bool(true))
    );
}

#[test]
fn enum_parser_reports_source_family_and_received_value() {
    let (_provider, config) = config();
    let initial = register_initial_states_from(&config, |_| None).unwrap();
    let error = config
        .update("jax_numpy_dtype_promotion", Value::String("bogus".into()))
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("'bogus' is not a valid NumpyDtypePromotion")
    );
    let wrong_type = config
        .update("jax_numpy_dtype_promotion", Value::Bool(true))
        .unwrap_err();
    assert!(
        wrong_type
            .to_string()
            .contains("new enum value must be an instance of <enum 'NumpyDtypePromotion'>")
    );
    assert!(
        wrong_type
            .to_string()
            .contains("got True of type <class 'bool'>.")
    );
    let wrong_int =
        enum_state_parser_with_validator::<Provider, NumpyDtypePromotion, _>(Value::Int(7), |_| {
            Ok(())
        })
        .unwrap_err();
    assert!(
        wrong_int
            .to_string()
            .contains("got 7 of type <class 'int'>.")
    );
    assert_eq!(wrong_int.source_class(), Some(SourceErrorClass::TypeError));
    let wrong_none =
        enum_state_parser_with_validator::<Provider, NumpyDtypePromotion, _>(Value::None, |_| {
            Ok(())
        })
        .unwrap_err();
    assert!(
        wrong_none
            .to_string()
            .contains("got None of type <class 'NoneType'>.")
    );
    let custom = enum_state_parser_with_validator::<Provider, NumpyDtypePromotion, _>(
        Value::Custom {
            repr: "debug-repr".into(),
            display: "source-str".into(),
        },
        |_| Ok(()),
    )
    .unwrap_err();
    assert!(
        custom
            .to_string()
            .contains("got source-str of type <class 'CustomValue'>.")
    );
    assert!(!custom.to_string().contains("debug-repr"));
    assert_eq!(
        initial
            .numpy_dtype_promotion
            .typed_value::<NumpyDtypePromotion>()
            .unwrap(),
        NumpyDtypePromotion::Standard
    );
}

#[test]
fn enum_string_branch_skips_extra_validator_like_source() {
    let string = enum_state_parser_with_validator::<Provider, NumpyDtypePromotion, _>(
        Value::String("strict".into()),
        |_| {
            Err(ConfigParseError::new(
                "validator should be skipped for strings",
            ))
        },
    )
    .unwrap();
    assert_eq!(string, Value::Promotion(NumpyDtypePromotion::Strict));
    let exact = enum_state_parser_with_validator::<Provider, NumpyDtypePromotion, _>(
        Value::Promotion(NumpyDtypePromotion::Standard),
        |_| Err(ConfigParseError::new("validator rejected exact enum")),
    );
    assert!(exact.is_err());
}

#[test]
fn numeric_state_parsers_preserve_classification_order_and_original_value() {
    NUMERIC_DIAGNOSTIC_CALLS.store(0, Ordering::SeqCst);
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_in_validator = Arc::clone(&calls);
    let integer = Value::Int(7);
    let expected_integer = integer.clone();
    assert_eq!(
        int_state_parser_with_validator::<Provider, _>(integer.clone(), move |value| {
            assert_eq!(value, &expected_integer);
            calls_in_validator.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })
        .unwrap(),
        integer
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    assert_eq!(
        int_state_parser_with_validator::<Provider, _>(Value::Bool(true), |_| Ok(())).unwrap(),
        Value::Bool(true)
    );
    assert_eq!(
        float_state_parser::<Provider>(Value::Bool(false)).unwrap(),
        Value::Bool(false)
    );
    assert_eq!(
        float_state_parser::<Provider>(Value::Int(3)).unwrap(),
        Value::Int(3)
    );
    assert_eq!(
        float_state_parser::<Provider>(Value::Float("1.5".into())).unwrap(),
        Value::Float("1.5".into())
    );
    assert_eq!(NUMERIC_DIAGNOSTIC_CALLS.load(Ordering::SeqCst), 0);

    let none_calls = Arc::new(AtomicUsize::new(0));
    let none_calls_in_validator = Arc::clone(&none_calls);
    assert_eq!(
        int_state_parser_with_validator::<Provider, _>(Value::None, move |_| {
            none_calls_in_validator.fetch_add(1, Ordering::SeqCst);
            Err(ConfigParseError::new("None validator must not run"))
        })
        .unwrap(),
        Value::None
    );
    assert_eq!(none_calls.load(Ordering::SeqCst), 0);
    assert_eq!(NUMERIC_DIAGNOSTIC_CALLS.load(Ordering::SeqCst), 0);

    let invalid_calls = Arc::new(AtomicUsize::new(0));
    let invalid_calls_in_validator = Arc::clone(&invalid_calls);
    let invalid =
        int_state_parser_with_validator::<Provider, _>(Value::Float("1.5".into()), move |_| {
            invalid_calls_in_validator.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })
        .unwrap_err();
    assert_eq!(invalid_calls.load(Ordering::SeqCst), 0);
    assert_eq!(
        invalid.to_string(),
        "new int config value must be None or of type int, got 1.5 of type <class 'float'>"
    );
    assert_eq!(invalid.source_class(), Some(SourceErrorClass::ValueError));
    assert_eq!(NUMERIC_DIAGNOSTIC_CALLS.load(Ordering::SeqCst), 1);
    let diagnostic_failure = int_state_parser_with_validator::<Provider, _>(
        Value::Custom {
            repr: "debug".into(),
            display: "diagnostic-failure".into(),
        },
        |_| Ok(()),
    )
    .unwrap_err();
    assert_eq!(diagnostic_failure.to_string(), "numeric diagnostic failed");
    assert!(
        std::error::Error::source(&diagnostic_failure)
            .and_then(|source| source.downcast_ref::<CodecError>())
            .is_some()
    );
    assert_eq!(NUMERIC_DIAGNOSTIC_CALLS.load(Ordering::SeqCst), 2);
    let float_error = float_state_parser::<Provider>(Value::String("x".into())).unwrap_err();
    assert_eq!(
        float_error.to_string(),
        "new float config value must be None or of type float, got x of type <class 'str'>"
    );
    assert_eq!(
        float_error.source_class(),
        Some(SourceErrorClass::ValueError)
    );
}

#[test]
fn string_state_parsers_preserve_identity_and_lazy_error_classes() {
    STRING_DIAGNOSTIC_CALLS.store(0, Ordering::SeqCst);
    let string = Value::String("same".into());
    assert_eq!(
        string_state_parser::<Provider>(string.clone()).unwrap(),
        string
    );
    assert_eq!(
        optional_string_state_parser::<Provider>(Value::None).unwrap(),
        Value::None
    );
    assert_eq!(STRING_DIAGNOSTIC_CALLS.load(Ordering::SeqCst), 0);

    let regular_none = string_state_parser::<Provider>(Value::None).unwrap_err();
    assert_eq!(
        regular_none.to_string(),
        "new string config value must be of type str, got None of type <class 'NoneType'>."
    );
    assert_eq!(
        regular_none.source_class(),
        Some(SourceErrorClass::TypeError)
    );
    assert_eq!(STRING_DIAGNOSTIC_CALLS.load(Ordering::SeqCst), 1);

    let regular_int = string_state_parser::<Provider>(Value::Int(7)).unwrap_err();
    assert_eq!(
        regular_int.to_string(),
        "new string config value must be of type str, got 7 of type <class 'int'>."
    );
    assert_eq!(
        regular_int.source_class(),
        Some(SourceErrorClass::TypeError)
    );
    let optional_int = optional_string_state_parser::<Provider>(Value::Int(7)).unwrap_err();
    assert_eq!(
        optional_int.to_string(),
        "new string config value must be None or of type str, got 7 of type <class 'int'>."
    );
    assert_eq!(
        optional_int.source_class(),
        Some(SourceErrorClass::ValueError)
    );
    assert_eq!(STRING_DIAGNOSTIC_CALLS.load(Ordering::SeqCst), 3);

    let diagnostic_failure = optional_string_state_parser::<Provider>(Value::Custom {
        repr: "debug".into(),
        display: "string-diagnostic-failure".into(),
    })
    .unwrap_err();
    assert_eq!(diagnostic_failure.to_string(), "string diagnostic failed");
    assert!(
        std::error::Error::source(&diagnostic_failure)
            .and_then(|source| source.downcast_ref::<CodecError>())
            .is_some()
    );
    assert_eq!(STRING_DIAGNOSTIC_CALLS.load(Ordering::SeqCst), 4);
}

#[test]
fn hook_error_preserves_source_and_mutation_order() {
    let (_provider, config) = config();
    let state = config
        .register_state(
            "jax_hook_error",
            Value::Bool(false),
            StateOptions::default(),
        )
        .unwrap();
    let error = state
        .add_hooks(
            Some(Arc::new(|_| {
                Err(ConfigHookError::with_source(
                    "hook failed",
                    CodecError("callback cause"),
                ))
            })),
            None,
        )
        .unwrap_err();
    assert!(error.to_string().contains("hook failed"));
    let mut source = &error as &dyn std::error::Error;
    while let Some(next) = source.source() {
        source = next;
    }
    assert_eq!(source.to_string(), "callback cause");
    assert!(state.set(Value::Bool(true)).is_err());
    assert_eq!(state.value().unwrap(), Value::Bool(true));
}

#[test]
fn snapshot_getters_and_jaxpr_operations_delegate() {
    let (provider, config) = config();
    let state = config
        .register_state("jax_delegate", Value::Bool(false), StateOptions::default())
        .unwrap();
    state.value().unwrap();
    state.get_global().unwrap();
    state.get_local().unwrap();
    state
        .set_local(NativeSlot::Value(Value::Bool(true)))
        .unwrap();
    state.swap_local(NativeSlot::Unset).unwrap();
    state.set_global(Value::Bool(false)).unwrap();
    config.jit_configs().unwrap();
    config.jit_config_names().unwrap();
    config.trace_context().unwrap();
    config.trace_context_names().unwrap();
    config.jaxpr_eqn_ctx_vals().unwrap();
    config.jaxpr_eqn_ctx_names().unwrap();
    config.swap_local_jaxpr_eqn_ctx(&[]).unwrap();
    config.set_local_jaxpr_eqn_ctx(&[]).unwrap();
    let calls = provider.inner.lock().unwrap().calls.clone();
    for call in [
        Call::Jit,
        Call::JitNames,
        Call::Trace,
        Call::TraceNames,
        Call::Jaxpr,
        Call::JaxprNames,
        Call::SwapJaxpr,
        Call::SetJaxpr,
        Call::Get(0),
        Call::GetGlobal(0),
        Call::GetLocal(0),
        Call::SetLocal(0),
        Call::SwapLocal(0),
        Call::SetGlobal(0),
    ] {
        assert!(calls.contains(&call), "missing delegation: {call:?}");
    }
}

#[test]
fn export_state_group_preserves_source_order_env_double_lookup_and_partial_failure() {
    let provider = Arc::new(Provider::default());
    let config = Config::new(Arc::clone(&provider));
    let values = Arc::new(Mutex::new(HashMap::from([
        (
            "JAX2TF_DEFAULT_NATIVE_SERIALIZATION".to_owned(),
            "false".to_owned(),
        ),
        ("JAX_SERIALIZATION_VERSION".to_owned(), "7".to_owned()),
        (
            "JAX_EXPORT_CALLING_CONVENTION_VERSION".to_owned(),
            "11".to_owned(),
        ),
        (
            "JAX_EXPORT_IGNORE_FORWARD_COMPATIBILIY".to_owned(),
            "true".to_owned(),
        ),
        (
            "JAX_EXPORT_DESERIALIZE_EXPIRED_VERSIONS".to_owned(),
            "true".to_owned(),
        ),
    ])));
    let lookups = Arc::new(Mutex::new(Vec::<String>::new()));
    let states = register_export_states_from(&config, {
        let values = Arc::clone(&values);
        let lookups = Arc::clone(&lookups);
        move |name| {
            lookups.lock().unwrap().push(name.to_owned());
            values.lock().unwrap().get(name).cloned()
        }
    })
    .unwrap();
    assert_eq!(
        config
            .values()
            .unwrap()
            .into_iter()
            .map(|(name, _)| name)
            .collect::<Vec<_>>(),
        vec![
            "jax2tf_associative_scan_reductions",
            "jax2tf_default_native_serialization",
            "jax_serialization_version",
            "jax_export_calling_convention_version",
            "jax_export_ignore_forward_compatibility",
            "jax_export_deserialize_expired_versions",
        ]
    );
    assert_eq!(
        states.jax_serialization_version.value().unwrap(),
        Value::Int(7)
    );
    assert_eq!(
        states
            .jax_export_calling_convention_version
            .value()
            .unwrap(),
        Value::Int(11)
    );
    assert_eq!(
        config
            .option_help("jax_export_deserialize_expired_versions")
            .unwrap(),
        "Whether to allow deserialization of expired versions of JAX exports. If you turn this on, you may see obscure downstream errors in JAX or the compiler and runtime. Furthermore, you accept the fact that the behavior of the deserialized model may change at any time. Read carefully https://docs.jax.dev/en/latest/501/export.html#compatibility-guarantees."
    );
    assert_eq!(
        lookups.lock().unwrap().as_slice(),
        [
            "JAX2TF_ASSOCIATIVE_SCAN_REDUCTIONS",
            "JAX2TF_DEFAULT_NATIVE_SERIALIZATION",
            "JAX2TF_DEFAULT_NATIVE_SERIALIZATION",
            "JAX_SERIALIZATION_VERSION",
            "JAX_SERIALIZATION_VERSION",
            "JAX_EXPORT_CALLING_CONVENTION_VERSION",
            "JAX_EXPORT_CALLING_CONVENTION_VERSION",
            "JAX_EXPORT_IGNORE_FORWARD_COMPATIBILIY",
            "JAX_EXPORT_IGNORE_FORWARD_COMPATIBILITY",
            "JAX_EXPORT_DESERIALIZE_EXPIRED_VERSIONS",
            "JAX_EXPORT_DESERIALIZE_EXPIRED_VERSIONS",
        ]
    );

    let default_lookup_calls = Arc::new(AtomicUsize::new(0));
    let huge_default = BigInt::from(10_u8).pow(4300);
    let default_error = int_env_from("JAX_SERIALIZATION_VERSION", huge_default, {
        let default_lookup_calls = Arc::clone(&default_lookup_calls);
        move |_| {
            default_lookup_calls.fetch_add(1, Ordering::SeqCst);
            Some("1".to_owned())
        }
    })
    .unwrap_err();
    assert_eq!(
        default_error.to_string(),
        "Exceeds the limit (4300 digits) for integer string conversion; use sys.set_int_max_str_digits() to increase the limit"
    );
    assert_eq!(default_lookup_calls.load(Ordering::SeqCst), 0);

    let digit_error = int_env_from("JAX_SERIALIZATION_VERSION", BigInt::from(0), |_| {
        Some("0".repeat(4301))
    })
    .unwrap_err();
    assert_eq!(
        digit_error.to_string(),
        "Exceeds the limit (4300 digits) for integer string conversion: value has 4301 digits; use sys.set_int_max_str_digits() to increase the limit"
    );
    assert_eq!(
        digit_error.source_class(),
        Some(SourceErrorClass::ValueError)
    );
    assert_eq!(
        int_env_from("JAX_SERIALIZATION_VERSION", BigInt::from(0), |_| {
            Some(" +١٢٣_٤٥٦ ".to_owned())
        })
        .unwrap(),
        BigInt::from(123_456_u32)
    );
    let invalid_error = int_env_from("JAX_SERIALIZATION_VERSION", BigInt::from(0), |_| {
        Some("1__2".to_owned())
    })
    .unwrap_err();
    assert_eq!(
        invalid_error.to_string(),
        "invalid literal for int() with base 10: '1__2'"
    );
    let macro_config = Config::new(Arc::new(Provider::default()));
    let macro_states =
        jax::macros::_src::config::register_export_states_from!(&macro_config, |_| None).unwrap();
    assert_eq!(
        macro_states.jax_serialization_version.value().unwrap(),
        Value::Int(0)
    );

    let partial_provider = Arc::new(Provider::default());
    let partial_config = Config::new(Arc::clone(&partial_provider));
    let error = match register_export_states_from(&partial_config, |name| {
        (name == "JAX_SERIALIZATION_VERSION").then(|| "not-an-int".to_owned())
    }) {
        Ok(_) => panic!("invalid integer environment value was accepted"),
        Err(error) => error,
    };
    assert!(matches!(error, ConfigError::Parse(_)));
    assert_eq!(
        partial_config
            .values()
            .unwrap()
            .into_iter()
            .map(|(name, _)| name)
            .collect::<Vec<_>>(),
        vec![
            "jax2tf_associative_scan_reductions",
            "jax2tf_default_native_serialization",
        ]
    );
}

#[test]
fn debug_state_group_preserves_order_upgrades_metadata_and_partial_registration() {
    let provider = Arc::new(Provider::default());
    let config = Config::new(Arc::clone(&provider));
    let values = HashMap::from([
        ("JAX_CAPTURED_CONSTANTS_WARN_BYTES", "123"),
        ("JAX_SCAN3", "true"),
        ("JAX_RANDOM_SEED_OFFSET", "-9"),
    ]);
    let states = register_debug_states_from(&config, |name| {
        values.get(name).map(|value| (*value).to_owned())
    })
    .unwrap();
    let names = config
        .values()
        .unwrap()
        .into_iter()
        .map(|(name, _)| name)
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        vec![
            "jax_captured_constants_warn_bytes",
            "jax_captured_constants_report_frames",
            "jax_raise_on_ppermute_sort_diff",
            "jax_debug_leaked_clients_on_clear_backends",
            "jax_debug_nans",
            "jax_debug_infs",
            "jax_log_compiles",
            "jax_explain_cache_misses",
            "jax_log_checkpoint_residuals",
            "jax_scan3",
            "jax_remat3",
            "jax_custom_vjp3",
            "jax_custom_jvp3",
            "jax_remat_barrier_no_cotangents",
            "jax_distributed_debug",
            "jax_random_seed_offset",
        ]
    );
    assert_eq!(
        states.captured_constants_warn_bytes.value().unwrap(),
        Value::Int(123)
    );
    assert_eq!(states.random_seed_offset.value().unwrap(), Value::Int(-9));
    assert_eq!(
        config.metadata("jax_scan3").unwrap(),
        ConfigMetadata {
            include_in_jit_key: true,
            include_in_trace_context: true,
            include_in_jaxpr_eqn_ctx: false,
        }
    );
    assert_eq!(
        config.option_extra_description("jax_scan3").unwrap(),
        " (transient)"
    );
    assert!(
        config
            .option_help("jax_scan3")
            .unwrap()
            .contains("This will be enabled by default")
    );

    let macro_config = Config::new(Arc::new(Provider::default()));
    let macro_states =
        jax::macros::_src::config::register_debug_states_from!(&macro_config, |_| None).unwrap();
    assert_eq!(
        macro_states.random_seed_offset.value().unwrap(),
        Value::Int(0)
    );

    let partial_config = Config::new(Arc::new(Provider::default()));
    let error = match register_debug_states_from(&partial_config, |name| {
        (name == "JAX_DISTRIBUTED_DEBUG").then(|| "invalid".to_owned())
    }) {
        Ok(_) => panic!("invalid distributed debug value was accepted"),
        Err(error) => error,
    };
    assert!(matches!(error, ConfigError::Parse(_)));
    assert_eq!(
        partial_config
            .values()
            .unwrap()
            .into_iter()
            .map(|(name, _)| name)
            .collect::<Vec<_>>(),
        vec![
            "jax_captured_constants_warn_bytes",
            "jax_captured_constants_report_frames",
            "jax_raise_on_ppermute_sort_diff",
            "jax_debug_leaked_clients_on_clear_backends",
            "jax_debug_nans",
            "jax_debug_infs",
            "jax_log_compiles",
            "jax_explain_cache_misses",
            "jax_log_checkpoint_residuals",
            "jax_scan3",
            "jax_remat3",
            "jax_custom_vjp3",
            "jax_custom_jvp3",
            "jax_remat_barrier_no_cotangents",
        ]
    );
}
