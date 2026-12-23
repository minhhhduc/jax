use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use jax::_src::config::{
    BoolStateOptions, Config, ConfigMetadata, ConfigParseError, ExplicitX64Mode,
    NativeConfigProvider, NativeSlot, NumpyDtypePromotion, SourceEnumInput, SourceEnumOptions,
    SourceEnumValue, SourceNumericDiagnostic, SourceNumericInput, SourceNumericValue,
    SourceOptionalBoolValue, SourceOptionalStringStateValue, SourceStringInput,
    SourceStringStateValue, SourceStringValue, SourceTruthiness, SourceValueDiagnostic,
    StringStateOptions, bool_env, bool_env_from, bool_state, bool_state_parser, enum_state_parser,
    enum_state_parser_with_validator, enum_string_state_parser,
    enum_string_state_parser_with_validator, float_state_parser, int_state_parser,
    int_state_parser_with_validator, optional_bool_state, optional_enum_string_state_parser,
    optional_string_state, optional_string_state_parser, parse_bool_value, parse_enum_class,
    register_initial_states, register_initial_states_from, string_state, string_state_parser,
};

#[derive(Clone, Debug, Eq, PartialEq)]
enum Value {
    Bool(bool),
    Int(i64),
    Float(String),
    None,
    String(String),
    Explicit(ExplicitX64Mode),
    Promotion(NumpyDtypePromotion),
    Custom {
        debug_repr: String,
        source_str: String,
    },
}

struct StringEnumOptions {
    allowed: Vec<String>,
    display: String,
    contains_calls: Arc<AtomicUsize>,
    display_calls: Arc<AtomicUsize>,
    fail_contains: bool,
    fail_display: bool,
    drop_counter: Option<Arc<AtomicUsize>>,
}

impl Drop for StringEnumOptions {
    fn drop(&mut self) {
        if let Some(counter) = &self.drop_counter {
            counter.fetch_add(1, Ordering::SeqCst);
        }
    }
}

impl SourceEnumOptions<Value> for StringEnumOptions {
    fn contains(&self, value: &Value) -> Result<bool, ConfigParseError> {
        self.contains_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_contains {
            return Err(ConfigParseError::new("options contains failed"));
        }
        let Value::String(value) = value else {
            return Ok(false);
        };
        Ok(self.allowed.iter().any(|candidate| candidate == value))
    }

    fn source_display(&self) -> Result<String, ConfigParseError> {
        self.display_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_display {
            return Err(ConfigParseError::new("options display failed"));
        }
        Ok(self.display.clone())
    }
}

impl From<bool> for Value {
    fn from(value: bool) -> Self {
        Self::Bool(value)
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
impl TryFrom<Value> for ExplicitX64Mode {
    type Error = CodecError;

    fn try_from(value: Value) -> Result<Self, CodecError> {
        match value {
            Value::Explicit(value) => Ok(value),
            _ => Err(CodecError("not explicit enum")),
        }
    }
}
impl TryFrom<Value> for NumpyDtypePromotion {
    type Error = CodecError;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        match value {
            Value::Promotion(value) => Ok(value),
            _ => Err(CodecError("not promotion enum")),
        }
    }
}
impl TryFrom<Value> for bool {
    type Error = CodecError;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        match value {
            Value::Bool(value) => Ok(value),
            _ => Err(CodecError("not bool")),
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
            Value::Custom { source_str, .. } => SourceNumericDiagnostic {
                repr: source_str.clone(),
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
            Value::Float(value) | Value::String(value) => SourceValueDiagnostic {
                repr: value.clone(),
                type_name: if matches!(self, Value::Float(_)) {
                    "<class 'float'>"
                } else {
                    "<class 'str'>"
                }
                .into(),
            },
            Value::Explicit(_) | Value::Promotion(_) => SourceValueDiagnostic {
                repr: "<enum>".into(),
                type_name: "<enum 'ConfigEnum'>".into(),
            },
            Value::Custom { source_str, .. } => SourceValueDiagnostic {
                repr: source_str.clone(),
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
impl SourceEnumValue<NumpyDtypePromotion> for Value {
    fn source_enum_input(&self) -> Result<SourceEnumInput<NumpyDtypePromotion>, ConfigParseError> {
        if let Value::Custom { source_str, .. } = self
            && source_str == "enum-input-error"
        {
            return Err(ConfigParseError::new("original enum input failure"));
        }
        Ok(match self {
            Value::String(value) => SourceEnumInput::String(value.clone()),
            Value::Promotion(value) => SourceEnumInput::Enum(*value),
            Value::Bool(value) => SourceEnumInput::Other {
                repr: if *value { "True" } else { "False" }.into(),
                type_name: "<class 'bool'>".into(),
            },
            Value::Explicit(_) => SourceEnumInput::Other {
                repr: "<explicit>".into(),
                type_name: "<enum 'ExplicitX64Mode'>".into(),
            },
            Value::Int(value) => SourceEnumInput::Other {
                repr: value.to_string(),
                type_name: "<class 'int'>".into(),
            },
            Value::Float(value) => SourceEnumInput::Other {
                repr: value.clone(),
                type_name: "<class 'float'>".into(),
            },
            Value::None => SourceEnumInput::Other {
                repr: "None".into(),
                type_name: "<class 'NoneType'>".into(),
            },
            Value::Custom { source_str, .. } => SourceEnumInput::Other {
                repr: source_str.clone(),
                type_name: "<class 'CustomValue'>".into(),
            },
        })
    }
}
impl SourceEnumValue<ExplicitX64Mode> for Value {
    fn source_enum_input(&self) -> Result<SourceEnumInput<ExplicitX64Mode>, ConfigParseError> {
        Ok(match self {
            Value::String(value) => SourceEnumInput::String(value.clone()),
            Value::Explicit(value) => SourceEnumInput::Enum(*value),
            Value::Bool(value) => SourceEnumInput::Other {
                repr: if *value { "True" } else { "False" }.into(),
                type_name: "<class 'bool'>".into(),
            },
            Value::Promotion(_) => SourceEnumInput::Other {
                repr: "<promotion>".into(),
                type_name: "<enum 'NumpyDtypePromotion'>".into(),
            },
            Value::Int(value) => SourceEnumInput::Other {
                repr: value.to_string(),
                type_name: "<class 'int'>".into(),
            },
            Value::Float(value) => SourceEnumInput::Other {
                repr: value.clone(),
                type_name: "<class 'float'>".into(),
            },
            Value::None => SourceEnumInput::Other {
                repr: "None".into(),
                type_name: "<class 'NoneType'>".into(),
            },
            Value::Custom { source_str, .. } => SourceEnumInput::Other {
                repr: source_str.clone(),
                type_name: "<class 'CustomValue'>".into(),
            },
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct CodecError(&'static str);
impl fmt::Display for CodecError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}
impl std::error::Error for CodecError {}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ProviderError(&'static str);
impl fmt::Display for ProviderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}
impl std::error::Error for ProviderError {}

#[derive(Default)]
struct Provider {
    inner: Mutex<(u64, Vec<String>, HashMap<u64, Value>)>,
}

impl NativeConfigProvider for Provider {
    type Value = Value;
    type Id = u64;
    type Error = ProviderError;

    fn register(
        &self,
        name: &str,
        default: Value,
        _metadata: ConfigMetadata,
    ) -> Result<u64, ProviderError> {
        let mut inner = self.inner.lock().unwrap();
        let id = inner.0;
        inner.0 += 1;
        inner.1.push(name.into());
        inner.2.insert(id, default);
        Ok(id)
    }
    fn is_none(&self, _value: &Value) -> bool {
        false
    }
    fn get(&self, id: u64) -> Result<Value, ProviderError> {
        self.get_global(id)
    }
    fn get_global(&self, id: u64) -> Result<Value, ProviderError> {
        self.inner
            .lock()
            .unwrap()
            .2
            .get(&id)
            .cloned()
            .ok_or(ProviderError("unknown id"))
    }
    fn get_local(&self, _id: u64) -> Result<NativeSlot<Value>, ProviderError> {
        Ok(NativeSlot::Unset)
    }
    fn set_global(&self, id: u64, value: Value) -> Result<(), ProviderError> {
        self.inner.lock().unwrap().2.insert(id, value);
        Ok(())
    }
    fn set_local(&self, _id: u64, _value: NativeSlot<Value>) -> Result<(), ProviderError> {
        Ok(())
    }
    fn swap_local(
        &self,
        _id: u64,
        _value: NativeSlot<Value>,
    ) -> Result<NativeSlot<Value>, ProviderError> {
        Ok(NativeSlot::Unset)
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
        values: &[NativeSlot<Value>],
    ) -> Result<Vec<NativeSlot<Value>>, ProviderError> {
        Ok(values.iter().map(|_| NativeSlot::Unset).collect())
    }
    fn set_local_jaxpr_eqn_ctx(&self, _values: &[NativeSlot<Value>]) -> Result<(), ProviderError> {
        Ok(())
    }
}

#[test]
fn parser_macros_match_direct_calls_and_errors() {
    let source = Value::String("yes".into());
    assert_eq!(
        parse_bool_value(&source).unwrap(),
        jax::macros::_src::config::parse_bool_value!(&source).unwrap()
    );
    assert_eq!(
        bool_state_parser::<Provider>(source.clone()).unwrap(),
        jax::macros::_src::config::bool_state_parser!(Provider; source.clone()).unwrap()
    );
    assert_eq!(
        enum_state_parser::<Provider, NumpyDtypePromotion>(Value::String("strict".into())).unwrap(),
        jax::macros::_src::config::enum_state_parser!(
            Provider,
            NumpyDtypePromotion;
            Value::String("strict".into())
        )
        .unwrap()
    );

    let direct = enum_state_parser::<Provider, NumpyDtypePromotion>(Value::String("bad".into()))
        .unwrap_err()
        .to_string();
    let bang = jax::macros::_src::config::enum_state_parser!(
        Provider,
        NumpyDtypePromotion;
        Value::String("bad".into())
    )
    .unwrap_err()
    .to_string();
    assert_eq!(direct, bang);

    let direct_validator_calls = Arc::new(AtomicUsize::new(0));
    let direct_contains_calls = Arc::new(AtomicUsize::new(0));
    let direct_display_calls = Arc::new(AtomicUsize::new(0));
    let direct_drop_counter = Arc::new(AtomicUsize::new(0));
    let direct_options = StringEnumOptions {
        allowed: vec!["yes".into()],
        display: "['yes']".into(),
        contains_calls: Arc::clone(&direct_contains_calls),
        display_calls: Arc::clone(&direct_display_calls),
        fail_contains: false,
        fail_display: false,
        drop_counter: Some(Arc::clone(&direct_drop_counter)),
    };
    let direct_result = enum_string_state_parser_with_validator::<Provider, _, _>(
        Value::String("yes".into()),
        &direct_options,
        {
            let calls = Arc::clone(&direct_validator_calls);
            move |_| {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
        },
    )
    .unwrap();
    let macro_validator_calls = Arc::new(AtomicUsize::new(0));
    let macro_contains_calls = Arc::new(AtomicUsize::new(0));
    let macro_display_calls = Arc::new(AtomicUsize::new(0));
    let macro_options = StringEnumOptions {
        allowed: vec!["yes".into()],
        display: "['yes']".into(),
        contains_calls: Arc::clone(&macro_contains_calls),
        display_calls: Arc::clone(&macro_display_calls),
        fail_contains: false,
        fail_display: false,
        drop_counter: None,
    };
    let macro_result = jax::macros::_src::config::enum_string_state_parser_with_validator!(
        Provider;
        Value::String("yes".into()),
        &macro_options,
        {
            let calls = Arc::clone(&macro_validator_calls);
            move |_| {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
        }
    )
    .unwrap();
    assert_eq!(direct_result, macro_result);
    assert_eq!(direct_validator_calls.load(Ordering::SeqCst), 1);
    assert_eq!(macro_validator_calls.load(Ordering::SeqCst), 1);
    assert_eq!(direct_contains_calls.load(Ordering::SeqCst), 1);
    assert_eq!(direct_display_calls.load(Ordering::SeqCst), 0);
    assert_eq!(direct_drop_counter.load(Ordering::SeqCst), 0);
    assert_eq!(
        enum_string_state_parser::<Provider, _>(Value::String("yes".into()), &direct_options)
            .unwrap(),
        Value::String("yes".into())
    );
    assert_eq!(direct_drop_counter.load(Ordering::SeqCst), 0);
    drop(direct_options);
    assert_eq!(direct_drop_counter.load(Ordering::SeqCst), 1);

    let membership_contains_calls = Arc::new(AtomicUsize::new(0));
    let membership_display_calls = Arc::new(AtomicUsize::new(0));
    let membership_options = StringEnumOptions {
        allowed: vec!["yes".into()],
        display: "['yes']".into(),
        contains_calls: Arc::clone(&membership_contains_calls),
        display_calls: Arc::clone(&membership_display_calls),
        fail_contains: false,
        fail_display: false,
        drop_counter: None,
    };
    let membership_error =
        enum_string_state_parser::<Provider, _>(Value::String("no".into()), &membership_options)
            .unwrap_err();
    assert_eq!(
        membership_error.to_string(),
        "new enum value must be in ['yes'], got no of type <class 'str'>."
    );
    assert_eq!(membership_contains_calls.load(Ordering::SeqCst), 1);
    assert_eq!(membership_display_calls.load(Ordering::SeqCst), 1);

    let type_contains_calls = Arc::new(AtomicUsize::new(0));
    let type_display_calls = Arc::new(AtomicUsize::new(0));
    let type_options = StringEnumOptions {
        allowed: vec!["strict".into()],
        display: "['strict']".into(),
        contains_calls: Arc::clone(&type_contains_calls),
        display_calls: Arc::clone(&type_display_calls),
        fail_contains: false,
        fail_display: false,
        drop_counter: None,
    };
    let type_error = enum_string_state_parser::<Provider, _>(
        Value::Promotion(NumpyDtypePromotion::Strict),
        &type_options,
    )
    .unwrap_err();
    assert_eq!(
        type_error.to_string(),
        "new enum value must be in ['strict'], got <enum> of type <enum 'ConfigEnum'>."
    );
    assert_eq!(type_contains_calls.load(Ordering::SeqCst), 0);
    assert_eq!(type_display_calls.load(Ordering::SeqCst), 1);

    let none_contains_calls = Arc::new(AtomicUsize::new(0));
    let none_display_calls = Arc::new(AtomicUsize::new(0));
    let none_options = StringEnumOptions {
        allowed: vec![],
        display: "display-failure-is-skipped".into(),
        contains_calls: Arc::clone(&none_contains_calls),
        display_calls: Arc::clone(&none_display_calls),
        fail_contains: true,
        fail_display: true,
        drop_counter: None,
    };
    assert_eq!(
        optional_enum_string_state_parser::<Provider, _>(Value::None, &none_options,).unwrap(),
        Value::None
    );
    assert_eq!(none_contains_calls.load(Ordering::SeqCst), 0);
    assert_eq!(none_display_calls.load(Ordering::SeqCst), 0);

    let failed_options = StringEnumOptions {
        allowed: vec!["yes".into()],
        display: "display-skipped".into(),
        contains_calls: Arc::new(AtomicUsize::new(0)),
        display_calls: Arc::new(AtomicUsize::new(0)),
        fail_contains: true,
        fail_display: true,
        drop_counter: None,
    };
    let failed_contains =
        enum_string_state_parser::<Provider, _>(Value::String("yes".into()), &failed_options)
            .unwrap_err();
    assert_eq!(failed_contains.to_string(), "options contains failed");

    let validator_calls = Arc::new(AtomicUsize::new(0));
    let direct_validator_calls = Arc::clone(&validator_calls);
    let direct = enum_state_parser_with_validator::<Provider, NumpyDtypePromotion, _>(
        Value::Custom {
            debug_repr: "debug".into(),
            source_str: "enum-input-error".into(),
        },
        move |_| {
            direct_validator_calls.fetch_add(1, Ordering::SeqCst);
            Ok(())
        },
    )
    .expect_err("fallible enum classification should propagate");
    assert_eq!(direct.to_string(), "original enum input failure");
    assert_eq!(validator_calls.load(Ordering::SeqCst), 0);

    let macro_validator_calls = Arc::new(AtomicUsize::new(0));
    let macro_validator_calls_in_validator = Arc::clone(&macro_validator_calls);
    let bang = jax::macros::_src::config::enum_state_parser_with_validator!(
        Provider,
        NumpyDtypePromotion;
        Value::Custom {
            debug_repr: "debug".into(),
            source_str: "enum-input-error".into(),
        },
        move |_| {
            macro_validator_calls_in_validator.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    )
    .expect_err("macro should propagate fallible enum classification");
    assert_eq!(bang.to_string(), "original enum input failure");
    assert_eq!(macro_validator_calls.load(Ordering::SeqCst), 0);

    assert_eq!(
        int_state_parser::<Provider>(Value::Bool(true)).unwrap(),
        jax::macros::_src::config::int_state_parser!(Provider; Value::Bool(true)).unwrap()
    );
    assert_eq!(
        float_state_parser::<Provider>(Value::Int(3)).unwrap(),
        jax::macros::_src::config::float_state_parser!(Provider; Value::Int(3)).unwrap()
    );
    assert_eq!(
        float_state_parser::<Provider>(Value::Float("1.5".into())).unwrap(),
        jax::macros::_src::config::float_state_parser!(Provider; Value::Float("1.5".into()))
            .unwrap()
    );
    assert_eq!(
        int_state_parser::<Provider>(Value::None).unwrap(),
        jax::macros::_src::config::int_state_parser!(Provider; Value::None).unwrap()
    );
    assert_eq!(
        string_state_parser::<Provider>(Value::String("same".into())).unwrap(),
        jax::macros::_src::config::string_state_parser!(Provider; Value::String("same".into()))
            .unwrap()
    );
    assert_eq!(
        optional_string_state_parser::<Provider>(Value::None).unwrap(),
        jax::macros::_src::config::optional_string_state_parser!(Provider; Value::None).unwrap()
    );

    let direct_calls = Arc::new(AtomicUsize::new(0));
    let direct_value_calls = Arc::clone(&direct_calls);
    let direct = int_state_parser_with_validator::<Provider, _>(
        {
            direct_value_calls.fetch_add(1, Ordering::SeqCst);
            Value::Int(4)
        },
        |_| Ok(()),
    );
    let macro_calls = Arc::new(AtomicUsize::new(0));
    let macro_value_calls = Arc::clone(&macro_calls);
    let bang = jax::macros::_src::config::int_state_parser_with_validator!(
        Provider;
        {
            macro_value_calls.fetch_add(1, Ordering::SeqCst);
            Value::Int(4)
        },
        |_| Ok(())
    );
    assert_eq!(direct.unwrap(), bang.unwrap());
    assert_eq!(direct_calls.load(Ordering::SeqCst), 1);
    assert_eq!(macro_calls.load(Ordering::SeqCst), 1);

    let direct = parse_enum_class::<NumpyDtypePromotion>(Err(ConfigParseError::new("bad")))
        .unwrap_err()
        .to_string();
    let bang = jax::macros::_src::config::parse_enum_class!(Err::<NumpyDtypePromotion, _>(
        ConfigParseError::new("bad")
    ))
    .unwrap_err()
    .to_string();
    assert_eq!(direct, bang);
}

#[test]
fn bool_state_macro_matches_direct_factory() {
    let direct_provider = Arc::new(Provider::default());
    let direct_config = Config::new(Arc::clone(&direct_provider));
    let direct = bool_state(
        &direct_config,
        "JAX_MACRO_BOOL",
        false,
        "help",
        |name| {
            assert_eq!(name, "JAX_MACRO_BOOL");
            Some("true".into())
        },
        BoolStateOptions::default(),
    )
    .unwrap();

    let macro_provider = Arc::new(Provider::default());
    let macro_config = Config::new(Arc::clone(&macro_provider));
    let bang = jax::macros::_src::config::bool_state!(
        &macro_config,
        "JAX_MACRO_BOOL",
        false,
        "help",
        |name| {
            assert_eq!(name, "JAX_MACRO_BOOL");
            Some("true".into())
        },
        BoolStateOptions::default(),
    )
    .unwrap();
    assert_eq!(direct.name(), bang.name());
    assert_eq!(direct.value().unwrap(), bang.value().unwrap());
    assert_eq!(direct_config.option_help("jax_macro_bool").unwrap(), "help");
    assert_eq!(macro_config.option_help("jax_macro_bool").unwrap(), "help");
}

#[test]
fn optional_bool_state_macro_matches_direct_factory() {
    let direct_provider = Arc::new(Provider::default());
    let direct_config = Config::new(Arc::clone(&direct_provider));
    let direct = optional_bool_state(
        &direct_config,
        "JAX_OPTIONAL_MACRO_BOOL",
        None,
        "help",
        |_name| panic!("None default must not consult the environment"),
        BoolStateOptions::default(),
    )
    .unwrap();
    let macro_provider = Arc::new(Provider::default());
    let macro_config = Config::new(Arc::clone(&macro_provider));
    let bang = jax::macros::_src::config::optional_bool_state!(
        &macro_config,
        "JAX_OPTIONAL_MACRO_BOOL",
        None,
        "help",
        |_name| panic!("None default must not consult the environment"),
        BoolStateOptions::default(),
    )
    .unwrap();
    assert_eq!(direct.name(), bang.name());
    assert_eq!(direct.value().unwrap(), Value::None);
    assert_eq!(bang.value().unwrap(), Value::None);
}

#[test]
fn string_state_macros_match_direct_factories() {
    let direct_provider = Arc::new(Provider::default());
    let direct_config = Config::new(Arc::clone(&direct_provider));
    let direct = string_state(
        &direct_config,
        "JAX_STRING_MACRO",
        "default".to_owned(),
        "help",
        |_name| Some("env".into()),
        StringStateOptions::default(),
    )
    .unwrap();
    let macro_provider = Arc::new(Provider::default());
    let macro_config = Config::new(Arc::clone(&macro_provider));
    let bang = jax::macros::_src::config::string_state!(
        &macro_config,
        "JAX_STRING_MACRO",
        "default".to_owned(),
        "help",
        |_name| Some("env".into()),
        StringStateOptions::default(),
    )
    .unwrap();
    assert_eq!(direct.name(), bang.name());
    assert_eq!(direct.value().unwrap(), bang.value().unwrap());

    let direct_optional_provider = Arc::new(Provider::default());
    let direct_optional_config = Config::new(Arc::clone(&direct_optional_provider));
    let direct_optional = optional_string_state(
        &direct_optional_config,
        "JAX_OPTIONAL_STRING_MACRO",
        None,
        "help",
        |_name| None,
        StringStateOptions::default(),
    )
    .unwrap();
    let macro_optional_provider = Arc::new(Provider::default());
    let macro_optional_config = Config::new(Arc::clone(&macro_optional_provider));
    let macro_optional = jax::macros::_src::config::optional_string_state!(
        &macro_optional_config,
        "JAX_OPTIONAL_STRING_MACRO",
        None,
        "help",
        |_name| None,
        StringStateOptions::default(),
    )
    .unwrap();
    assert_eq!(direct_optional.name(), macro_optional.name());
    assert_eq!(direct_optional.value().unwrap(), Value::None);
    assert_eq!(macro_optional.value().unwrap(), Value::None);
}

#[test]
fn validator_and_environment_macro_arguments_are_evaluated_once() {
    let direct_calls = Arc::new(AtomicUsize::new(0));
    let direct_calls_in_validator = Arc::clone(&direct_calls);
    let direct = enum_state_parser_with_validator::<Provider, NumpyDtypePromotion, _>(
        Value::Promotion(NumpyDtypePromotion::Strict),
        move |_| {
            direct_calls_in_validator.fetch_add(1, Ordering::SeqCst);
            Ok(())
        },
    );
    let macro_calls = Arc::new(AtomicUsize::new(0));
    let macro_calls_in_validator = Arc::clone(&macro_calls);
    let bang = jax::macros::_src::config::enum_state_parser_with_validator!(
        Provider,
        NumpyDtypePromotion;
        Value::Promotion(NumpyDtypePromotion::Strict),
        move |_| {
            macro_calls_in_validator.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    );
    assert_eq!(direct.unwrap(), bang.unwrap());
    assert_eq!(direct_calls.load(Ordering::SeqCst), 1);
    assert_eq!(macro_calls.load(Ordering::SeqCst), 1);

    let direct_lookups = Arc::new(AtomicUsize::new(0));
    let direct_lookups_in_closure = Arc::clone(&direct_lookups);
    assert!(
        bool_env_from("FLAG", false, move |name| {
            direct_lookups_in_closure.fetch_add(1, Ordering::SeqCst);
            assert_eq!(name, "FLAG");
            Some("yes".into())
        })
        .unwrap()
    );
    let macro_lookups = Arc::new(AtomicUsize::new(0));
    let macro_lookups_in_closure = Arc::clone(&macro_lookups);
    assert!(
        jax::macros::_src::config::bool_env_from!("FLAG", false, move |name| {
            macro_lookups_in_closure.fetch_add(1, Ordering::SeqCst);
            assert_eq!(name, "FLAG");
            Some("yes".into())
        })
        .unwrap()
    );
    assert_eq!(direct_lookups.load(Ordering::SeqCst), 1);
    assert_eq!(macro_lookups.load(Ordering::SeqCst), 1);
}

#[test]
fn initial_state_macro_matches_direct_registration_and_lookup_order() {
    let direct_provider = Arc::new(Provider::default());
    let direct_config = Config::new(Arc::clone(&direct_provider));
    let direct_lookups = Arc::new(AtomicUsize::new(0));
    let direct_lookups_in_closure = Arc::clone(&direct_lookups);
    let direct = register_initial_states_from(&direct_config, move |name| {
        direct_lookups_in_closure.fetch_add(1, Ordering::SeqCst);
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

    let macro_provider = Arc::new(Provider::default());
    let macro_config = Config::new(Arc::clone(&macro_provider));
    let macro_lookups = Arc::new(AtomicUsize::new(0));
    let macro_lookups_in_closure = Arc::clone(&macro_lookups);
    let bang =
        jax::macros::_src::config::register_initial_states_from!(&macro_config, move |name| {
            macro_lookups_in_closure.fetch_add(1, Ordering::SeqCst);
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
    assert_eq!(
        direct.enable_x64.typed_value::<bool>().unwrap(),
        bang.enable_x64.typed_value::<bool>().unwrap()
    );
    assert_eq!(
        direct
            .explicit_x64_dtypes
            .typed_value::<ExplicitX64Mode>()
            .unwrap(),
        bang.explicit_x64_dtypes
            .typed_value::<ExplicitX64Mode>()
            .unwrap()
    );
    assert_eq!(
        direct
            .numpy_dtype_promotion
            .typed_value::<NumpyDtypePromotion>()
            .unwrap(),
        bang.numpy_dtype_promotion
            .typed_value::<NumpyDtypePromotion>()
            .unwrap()
    );
    assert_eq!(direct_lookups.load(Ordering::SeqCst), 3);
    assert_eq!(macro_lookups.load(Ordering::SeqCst), 3);
    assert_eq!(
        direct_provider.inner.lock().unwrap().1,
        vec![
            "jax_explicit_x64_dtypes",
            "jax_numpy_dtype_promotion",
            "jax_enable_x64"
        ]
    );
    assert_eq!(
        macro_provider.inner.lock().unwrap().1,
        direct_provider.inner.lock().unwrap().1
    );
}

#[test]
fn custom_enum_diagnostic_uses_source_string_not_debug_repr() {
    let error = jax::macros::_src::config::enum_state_parser!(
        Provider,
        NumpyDtypePromotion;
        Value::Custom {
            debug_repr: "debug-repr".into(),
            source_str: "source-str".into()
        }
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("source-str"));
    assert!(!error.contains("debug-repr"));
}

#[test]
fn environment_and_registration_macros_match_direct_forms() {
    assert_eq!(
        bool_env("JAX_ENABLE_X64", false).map_err(|error| error.to_string()),
        jax::macros::_src::config::bool_env!("JAX_ENABLE_X64", false)
            .map_err(|error| error.to_string())
    );

    let direct_config = Config::new(Arc::new(Provider::default()));
    let macro_config = Config::new(Arc::new(Provider::default()));
    let direct = register_initial_states(&direct_config).map(|states| {
        (
            states
                .enable_x64
                .value()
                .map(|value| value == Value::Bool(true))
                .map_err(|error| error.to_string()),
            states
                .explicit_x64_dtypes
                .value()
                .map_err(|error| error.to_string()),
            states
                .numpy_dtype_promotion
                .value()
                .map_err(|error| error.to_string()),
        )
    });
    let bang = jax::macros::_src::config::register_initial_states!(&macro_config).map(|states| {
        (
            states
                .enable_x64
                .value()
                .map(|value| value == Value::Bool(true))
                .map_err(|error| error.to_string()),
            states
                .explicit_x64_dtypes
                .value()
                .map_err(|error| error.to_string()),
            states
                .numpy_dtype_promotion
                .value()
                .map_err(|error| error.to_string()),
        )
    });
    assert_eq!(
        direct.as_ref().map_err(|error| error.to_string()),
        bang.as_ref().map_err(|error| error.to_string())
    );
    if let (Ok(direct), Ok(bang)) = (direct, bang) {
        assert_eq!(direct, bang);
    }
}
