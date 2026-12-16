use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use jax::_src::config::{
    Config, ConfigMetadata, ConfigParseError, ExplicitX64Mode, NativeConfigProvider, NativeSlot,
    NumpyDtypePromotion, SourceEnumInput, SourceEnumValue, SourceNumericDiagnostic,
    SourceNumericInput, SourceNumericValue, SourceStringInput, SourceStringValue, SourceTruthiness,
    SourceValueDiagnostic, bool_env, bool_env_from, bool_state_parser, enum_state_parser,
    enum_state_parser_with_validator, float_state_parser, int_state_parser,
    int_state_parser_with_validator, optional_string_state_parser, parse_bool_value,
    parse_enum_class, register_initial_states, register_initial_states_from, string_state_parser,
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

impl From<bool> for Value {
    fn from(value: bool) -> Self {
        Self::Bool(value)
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
    fn source_string_input(&self) -> SourceStringInput {
        match self {
            Value::None => SourceStringInput::None,
            Value::String(_) => SourceStringInput::String,
            Value::Bool(_)
            | Value::Int(_)
            | Value::Float(_)
            | Value::Explicit(_)
            | Value::Promotion(_)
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
