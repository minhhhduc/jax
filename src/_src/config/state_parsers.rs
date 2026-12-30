use super::*;


/// Source-level classification used by the numeric config-state parsers.
///
/// The numeric helpers validate values without converting or cloning them, so
/// callers retain the original source value (and any identity it carries).
/// Python's `bool` and `IntEnum` cases are represented by `Integer` by their
/// provider, matching `isinstance(value, int)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SourceNumericInput {
    None,
    Integer,
    Float,
    Other,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceNumericDiagnostic {
    pub repr: String,
    pub type_name: String,
}

/// Shared source `str(value)`/`type(value)` diagnostic payload for parsers.
pub type SourceValueDiagnostic = SourceNumericDiagnostic;

pub trait SourceNumericValue {
    fn source_numeric_input(&self) -> SourceNumericInput;
    fn source_numeric_diagnostic(&self) -> Result<SourceNumericDiagnostic, ConfigParseError>;
}

pub fn int_state_parser<P>(value: P::Value) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceNumericValue,
{
    int_state_parser_with_validator::<P, _>(value, |_| Ok(()))
}

pub fn int_state_parser_with_validator<P, F>(
    value: P::Value,
    validator: F,
) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceNumericValue,
    F: FnOnce(&P::Value) -> Result<(), ConfigParseError>,
{
    match value.source_numeric_input() {
        SourceNumericInput::None => Ok(value),
        SourceNumericInput::Integer => {
            validator(&value)?;
            Ok(value)
        }
        SourceNumericInput::Float | SourceNumericInput::Other => {
            let SourceNumericDiagnostic { repr, type_name } = value.source_numeric_diagnostic()?;
            Err(ConfigParseError::with_class(
                SourceErrorClass::ValueError,
                format!(
                    "new int config value must be None or of type int, got {repr} of type {type_name}"
                ),
            ))
        }
    }
}

pub fn float_state_parser<P>(value: P::Value) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceNumericValue,
{
    match value.source_numeric_input() {
        SourceNumericInput::None | SourceNumericInput::Integer | SourceNumericInput::Float => {
            Ok(value)
        }
        SourceNumericInput::Other => {
            let SourceNumericDiagnostic { repr, type_name } = value.source_numeric_diagnostic()?;
            Err(ConfigParseError::with_class(
                SourceErrorClass::ValueError,
                format!(
                    "new float config value must be None or of type float, got {repr} of type {type_name}"
                ),
            ))
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourceStringInput<'a> {
    None,
    ExactString(&'a str),
    StringSubclass(&'a str),
    Other,
}

pub trait SourceStringValue {
    fn source_string_input(&self) -> SourceStringInput<'_>;
    fn source_string_diagnostic(&self) -> Result<SourceValueDiagnostic, ConfigParseError>;
}

/// Provider-facing construction protocol for string-state defaults and
/// environment values. Implementations retain the provider's value identity.
pub trait SourceStringStateValue: SourceStringValue {
    fn from_source_string(value: String) -> Self;
}

pub trait SourceOptionalStringStateValue: SourceStringStateValue {
    fn source_none() -> Self;
}

/// Fallible source options for string-valued enum states.
pub trait SourceEnumOptions<V> {
    fn contains(&self, value: &V) -> Result<bool, ConfigParseError>;
    fn source_display(&self) -> Result<String, ConfigParseError>;
}

pub fn string_state_parser<P>(value: P::Value) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceStringValue,
{
    match value.source_string_input() {
        SourceStringInput::ExactString(_) | SourceStringInput::StringSubclass(_) => Ok(value),
        SourceStringInput::None | SourceStringInput::Other => {
            let SourceValueDiagnostic { repr, type_name } = value.source_string_diagnostic()?;
            Err(ConfigParseError::with_class(
                SourceErrorClass::TypeError,
                format!(
                    "new string config value must be of type str, got {repr} of type {type_name}."
                ),
            ))
        }
    }
}

pub fn optional_string_state_parser<P>(value: P::Value) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceStringValue,
{
    match value.source_string_input() {
        SourceStringInput::None
        | SourceStringInput::ExactString(_)
        | SourceStringInput::StringSubclass(_) => Ok(value),
        SourceStringInput::Other => {
            let SourceValueDiagnostic { repr, type_name } = value.source_string_diagnostic()?;
            Err(ConfigParseError::with_class(
                SourceErrorClass::ValueError,
                format!(
                    "new string config value must be None or of type str, got {repr} of type {type_name}."
                ),
            ))
        }
    }
}

pub fn enum_string_state_parser<P, O>(
    value: P::Value,
    options: &O,
) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceStringValue,
    O: SourceEnumOptions<P::Value> + ?Sized,
{
    enum_string_state_parser_with_validator::<P, O, _>(value, options, |_| Ok(()))
}

pub fn enum_string_state_parser_with_validator<P, O, F>(
    value: P::Value,
    options: &O,
    validator: F,
) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceStringValue,
    O: SourceEnumOptions<P::Value> + ?Sized,
    F: FnOnce(&P::Value) -> Result<(), ConfigParseError>,
{
    let input = value.source_string_input();
    let SourceStringInput::ExactString(_) = input else {
        let display = options.source_display()?;
        return Err(enum_string_input_error(&value, display, false));
    };
    if !options.contains(&value)? {
        let display = options.source_display()?;
        return Err(enum_string_input_error(&value, display, false));
    }
    validator(&value)?;
    Ok(value)
}

pub fn optional_enum_string_state_parser<P, O>(
    value: P::Value,
    options: &O,
) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceStringValue,
    O: SourceEnumOptions<P::Value> + ?Sized,
{
    let input = value.source_string_input();
    if matches!(input, SourceStringInput::None) {
        return Ok(value);
    }
    let SourceStringInput::ExactString(_) = input else {
        let display = options.source_display()?;
        return Err(enum_string_input_error(&value, display, true));
    };
    if !options.contains(&value)? {
        let display = options.source_display()?;
        return Err(enum_string_input_error(&value, display, true));
    }
    Ok(value)
}

fn enum_string_input_error<V: SourceStringValue>(
    value: &V,
    display: String,
    optional: bool,
) -> ConfigParseError {
    match value.source_string_diagnostic() {
        Ok(SourceValueDiagnostic { repr, type_name }) => {
            let prefix = if optional {
                "new enum value must be None or in"
            } else {
                "new enum value must be in"
            };
            ConfigParseError::with_class(
                SourceErrorClass::ValueError,
                format!("{prefix} {display}, got {repr} of type {type_name}."),
            )
        }
        Err(error) => error,
    }
}

/// Shared options for string-valued enum factories.
pub struct EnumStateOptions<P: NativeConfigProvider> {
    pub update_global_hook: Option<GlobalHook<P>>,
    pub update_thread_local_hook: Option<ThreadHook<P>>,
    pub include_in_jit_key: bool,
    pub include_in_trace_context: bool,
    pub include_in_jaxpr_eqn_ctx: bool,
    pub extra_validator: Option<BoolValidator<P>>,
}

impl<P: NativeConfigProvider> Default for EnumStateOptions<P> {
    fn default() -> Self {
        Self {
            update_global_hook: None,
            update_thread_local_hook: None,
            include_in_jit_key: false,
            include_in_trace_context: false,
            include_in_jaxpr_eqn_ctx: false,
            extra_validator: None,
        }
    }
}

/// Source options for optional string-valued enum states. Optional enum
/// factories do not accept an extra validator in the source API.
pub struct OptionalEnumStateOptions<P: NativeConfigProvider> {
    pub update_global_hook: Option<GlobalHook<P>>,
    pub update_thread_local_hook: Option<ThreadHook<P>>,
    pub include_in_jit_key: bool,
    pub include_in_trace_context: bool,
    pub include_in_jaxpr_eqn_ctx: bool,
}

impl<P: NativeConfigProvider> Default for OptionalEnumStateOptions<P> {
    fn default() -> Self {
        Self {
            update_global_hook: None,
            update_thread_local_hook: None,
            include_in_jit_key: false,
            include_in_trace_context: false,
            include_in_jaxpr_eqn_ctx: false,
        }
    }
}

pub struct EnumClassStateOptions<P: NativeConfigProvider, E: SourceEnum> {
    pub update_global_hook: Option<GlobalHook<P>>,
    pub update_thread_local_hook: Option<ThreadHook<P>>,
    pub include_in_jit_key: bool,
    pub include_in_trace_context: bool,
    pub include_in_jaxpr_eqn_ctx: bool,
    pub extra_validator: Option<EnumValidator<E>>,
}

impl<P: NativeConfigProvider, E: SourceEnum> Default for EnumClassStateOptions<P, E> {
    fn default() -> Self {
        Self {
            update_global_hook: None,
            update_thread_local_hook: None,
            include_in_jit_key: false,
            include_in_trace_context: false,
            include_in_jaxpr_eqn_ctx: false,
            extra_validator: None,
        }
    }
}

#[derive(Clone)]
struct OwnedEnumOptions {
    values: Arc<[String]>,
    display: String,
}

impl<V: SourceStringValue> SourceEnumOptions<V> for OwnedEnumOptions {
    fn contains(&self, value: &V) -> Result<bool, ConfigParseError> {
        Ok(matches!(
            value.source_string_input(),
            SourceStringInput::ExactString(value) | SourceStringInput::StringSubclass(value)
                if self.values.iter().any(|candidate| candidate == value)
        ))
    }

    fn source_display(&self) -> Result<String, ConfigParseError> {
        Ok(self.display.clone())
    }
}

fn owned_enum_options(values: Vec<String>) -> OwnedEnumOptions {
    let display = format!(
        "[{}]",
        values
            .iter()
            .map(|value| python_repr(value))
            .collect::<Vec<_>>()
            .join(", ")
    );
    OwnedEnumOptions {
        values: Arc::from(values),
        display,
    }
}

/// Source `enum_state` factory over a live, fallible options provider.
pub fn enum_state<P, O, D, L>(
    config: &Config<P>,
    name: impl Into<String>,
    enum_options: Arc<O>,
    default: D,
    help: impl Into<String>,
    lookup: L,
    factory_options: EnumStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    O: SourceEnumOptions<P::Value> + Send + Sync + 'static,
    D: Into<P::Value>,
    P::Value: SourceStringStateValue,
    L: Fn(&str) -> Option<String>,
{
    let default_value = default.into();
    if !matches!(
        default_value.source_string_input(),
        SourceStringInput::ExactString(_) | SourceStringInput::StringSubclass(_)
    ) {
        let display = enum_options.source_display().map_err(ConfigError::Parse)?;
        return Err(ConfigError::Parse(enum_string_input_error(
            &default_value,
            display,
            false,
        )));
    }
    if !enum_options
        .contains(&default_value)
        .map_err(ConfigError::Parse)?
    {
        let display = enum_options.source_display().map_err(ConfigError::Parse)?;
        return Err(ConfigError::Parse(enum_string_input_error(
            &default_value,
            display,
            false,
        )));
    }
    let original_name = name.into();
    let name = original_name.to_lowercase();
    let environment_name = name.to_uppercase();
    let default = match lookup(&environment_name) {
        Some(value) => {
            let candidate = P::Value::from_source_string(value.clone());
            if !enum_options
                .contains(&candidate)
                .map_err(ConfigError::Parse)?
            {
                return Err(ConfigError::Parse(ConfigParseError::with_class(
                    SourceErrorClass::ValueError,
                    format!("Invalid value \"{value}\" for JAX flag {name}"),
                )));
            }
            candidate
        }
        None => default_value,
    };
    let parser_options = Arc::clone(&enum_options);
    let validator = factory_options.extra_validator.clone();
    let state = config.register_state_raw_default(
        name.clone(),
        default,
        StateOptions {
            parser: Some(Arc::new(move |value| {
                enum_string_state_parser_with_validator::<P, _, _>(
                    value,
                    parser_options.as_ref(),
                    |value| {
                        validator
                            .as_ref()
                            .map_or(Ok(()), |validator| validator(value))
                    },
                )
            })),
            global_hook: factory_options.update_global_hook,
            thread_local_hook: factory_options.update_thread_local_hook,
            default_context_manager_value: None,
            contextmanager_flag: true,
            metadata: ConfigMetadata {
                include_in_jit_key: factory_options.include_in_jit_key,
                include_in_trace_context: factory_options.include_in_trace_context,
                include_in_jaxpr_eqn_ctx: factory_options.include_in_jaxpr_eqn_ctx,
            },
        },
    )?;
    config.record_option_metadata(&name, "enum".into(), help.into(), String::new());
    Ok(state)
}

/// Convenience `enum_state` adapter for an owned string-value list.
pub fn enum_state_values<P, L>(
    config: &Config<P>,
    name: impl Into<String>,
    enum_values: Vec<String>,
    default: String,
    help: impl Into<String>,
    lookup: L,
    options: EnumStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<String>,
    P::Value: SourceStringStateValue,
    L: Fn(&str) -> Option<String>,
{
    enum_state(
        config,
        name,
        Arc::new(owned_enum_options(enum_values)),
        default,
        help,
        lookup,
        options,
    )
}

/// Optional source `enum_state` factory preserving the provider's `None`.
pub fn optional_enum_state<P, O, L>(
    config: &Config<P>,
    name: impl Into<String>,
    enum_options: Arc<O>,
    default: Option<String>,
    help: impl Into<String>,
    lookup: L,
    factory_options: OptionalEnumStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    O: SourceEnumOptions<P::Value> + Send + Sync + 'static,
    P::Value: SourceOptionalStringStateValue,
    L: Fn(&str) -> Option<String>,
{
    let default_value = default
        .map(P::Value::from_source_string)
        .unwrap_or_else(P::Value::source_none);
    optional_enum_state_value(
        config,
        name,
        enum_options,
        default_value,
        help,
        lookup,
        factory_options,
    )
}

/// Canonical optional enum-state factory over a raw source value. The value
/// remains untouched when no environment override is supplied.
pub fn optional_enum_state_value<P, O, L>(
    config: &Config<P>,
    name: impl Into<String>,
    enum_options: Arc<O>,
    default: P::Value,
    help: impl Into<String>,
    lookup: L,
    factory_options: OptionalEnumStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    O: SourceEnumOptions<P::Value> + Send + Sync + 'static,
    P::Value: SourceOptionalStringStateValue,
    L: Fn(&str) -> Option<String>,
{
    optional_enum_string_default::<P, O, L>(
        config,
        name,
        default,
        enum_options,
        help,
        lookup,
        factory_options,
    )
}

fn optional_enum_string_default<P, O, L>(
    config: &Config<P>,
    name: impl Into<String>,
    default: P::Value,
    enum_options: Arc<O>,
    help: impl Into<String>,
    lookup: L,
    factory_options: OptionalEnumStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    O: SourceEnumOptions<P::Value> + Send + Sync + 'static,
    P::Value: SourceOptionalStringStateValue,
    L: Fn(&str) -> Option<String>,
{
    let default_input = default.source_string_input();
    if !matches!(
        default_input,
        SourceStringInput::None
            | SourceStringInput::ExactString(_)
            | SourceStringInput::StringSubclass(_)
    ) {
        let display = enum_options.source_display().map_err(ConfigError::Parse)?;
        return Err(ConfigError::Parse(enum_string_input_error(
            &default, display, true,
        )));
    }
    if !matches!(default_input, SourceStringInput::None)
        && !enum_options
            .contains(&default)
            .map_err(ConfigError::Parse)?
    {
        let display = enum_options.source_display().map_err(ConfigError::Parse)?;
        return Err(ConfigError::Parse(enum_string_input_error(
            &default, display, true,
        )));
    }
    let original_name = name.into();
    let name = original_name.to_lowercase();
    let environment_name = name.to_uppercase();
    let default = match lookup(&environment_name) {
        Some(value) => {
            let candidate = P::Value::from_source_string(value.clone());
            if !enum_options
                .contains(&candidate)
                .map_err(ConfigError::Parse)?
            {
                return Err(ConfigError::Parse(ConfigParseError::with_class(
                    SourceErrorClass::ValueError,
                    format!("Invalid value \"{value}\" for JAX flag {name}"),
                )));
            }
            candidate
        }
        None => default,
    };
    let parser_options = Arc::clone(&enum_options);
    let state = config.register_state_raw_default(
        name.clone(),
        default,
        StateOptions {
            parser: Some(Arc::new(move |value| {
                optional_enum_string_state_parser::<P, _>(value, parser_options.as_ref())
            })),
            global_hook: factory_options.update_global_hook,
            thread_local_hook: factory_options.update_thread_local_hook,
            default_context_manager_value: None,
            contextmanager_flag: true,
            metadata: ConfigMetadata {
                include_in_jit_key: factory_options.include_in_jit_key,
                include_in_trace_context: factory_options.include_in_trace_context,
                include_in_jaxpr_eqn_ctx: factory_options.include_in_jaxpr_eqn_ctx,
            },
        },
    )?;
    config.record_option_metadata(&name, "enum".into(), help.into(), String::new());
    Ok(state)
}

/// Convenience optional `enum_state` adapter for an owned string-value list.
pub fn optional_enum_state_values<P, L>(
    config: &Config<P>,
    name: impl Into<String>,
    enum_values: Vec<String>,
    default: Option<String>,
    help: impl Into<String>,
    lookup: L,
    options: OptionalEnumStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: SourceOptionalStringStateValue,
    L: Fn(&str) -> Option<String>,
{
    optional_enum_state(
        config,
        name,
        Arc::new(owned_enum_options(enum_values)),
        default,
        help,
        lookup,
        options,
    )
}

/// Source-level classification for an enum parser input.
///
/// For `Other`, `repr` is the provider's source `str(value)` text (the text
/// interpolated as `{new_val}` by the Python diagnostic), not Rust `Debug`
/// output or Python `repr(value)`. `type_name` is the source type text (the
/// text interpolated as `{type(new_val)}`). The field names retain the
/// historical codec shape; providers must supply these source-facing values.
pub enum SourceEnumInput<E> {
    String(String),
    /// A `str` subclass, including a source `StrEnum` member. `repr` preserves
    /// the original member for constructor diagnostics when conversion fails.
    StringSubclass {
        value: String,
        repr: String,
    },
    Enum(E),
    Other {
        repr: String,
        type_name: String,
    },
}

pub trait SourceEnumValue<E> {
    fn source_enum_input(&self) -> Result<SourceEnumInput<E>, ConfigParseError>;
}

pub fn enum_state_parser<P, E>(value: P::Value) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    E: SourceEnum,
    P::Value: SourceEnumValue<E> + From<E>,
{
    enum_state_parser_with_validator::<P, E, _>(value, |_| Ok(()))
}

/// Source `enum_class_state` parser. The string branch returns immediately
/// after enum construction, matching the source quirk that skips
/// `extra_validator` for strings; exact enum instances run the validator.
pub fn enum_state_parser_with_validator<P, E, F>(
    value: P::Value,
    extra_validator: F,
) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    E: SourceEnum,
    P::Value: SourceEnumValue<E> + From<E>,
    F: FnOnce(&E) -> Result<(), ConfigParseError>,
{
    let parsed = match value.source_enum_input()? {
        SourceEnumInput::String(value) => return Ok(P::Value::from(E::from_source_str(&value)?)),
        SourceEnumInput::StringSubclass { value, repr } => {
            return Ok(P::Value::from(E::from_source_str_with_repr(&value, &repr)?));
        }
        SourceEnumInput::Enum(value) => value,
        SourceEnumInput::Other { repr, type_name } => {
            return Err(ConfigParseError::with_class(
                SourceErrorClass::TypeError,
                format!(
                    "new enum value must be an instance of {}, got {} of type {}.",
                    E::source_name(),
                    repr,
                    type_name
                ),
            ));
        }
    };
    extra_validator(&parsed)?;
    Ok(P::Value::from(parsed))
}

/// Source `enum_class_state` factory over the injected configuration provider.
pub fn enum_class_state<P, E, L>(
    config: &Config<P>,
    name: impl Into<String>,
    default: E,
    help: impl Into<String>,
    lookup: L,
    options: EnumClassStateOptions<P, E>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    E: SourceEnum,
    P::Value: SourceEnumValue<E> + From<E>,
    L: Fn(&str) -> Option<String>,
{
    let original_name = name.into();
    let name = original_name.to_lowercase();
    let environment_name = name.to_uppercase();
    let default = match lookup(&environment_name) {
        Some(value) => E::from_source_str(&value).map_err(|error| {
            ConfigError::Parse(ConfigParseError::with_source(
                format!("Invalid value \"{value}\" for JAX flag {name}"),
                error,
            ))
        })?,
        None => default,
    };
    let validator = options.extra_validator.clone();
    let state = config.register_state_raw_default(
        name.clone(),
        P::Value::from(default),
        StateOptions {
            parser: Some(Arc::new(move |value| {
                enum_state_parser_with_validator::<P, E, _>(value, |value| {
                    validator
                        .as_ref()
                        .map_or(Ok(()), |validator| validator(value))
                })
            })),
            global_hook: options.update_global_hook,
            thread_local_hook: options.update_thread_local_hook,
            default_context_manager_value: None,
            contextmanager_flag: true,
            metadata: ConfigMetadata {
                include_in_jit_key: options.include_in_jit_key,
                include_in_trace_context: options.include_in_trace_context,
                include_in_jaxpr_eqn_ctx: options.include_in_jaxpr_eqn_ctx,
            },
        },
    )?;
    config.record_option_metadata(&name, "enum_class".into(), help.into(), String::new());
    Ok(state)
}

pub fn bool_env(varname: &str, default: bool) -> Result<bool, ConfigParseError> {
    bool_env_from(varname, default, |name| std::env::var(name).ok())
}

pub fn bool_env_from(
    varname: &str,
    default: bool,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<bool, ConfigParseError> {
    let value = lookup(varname)
        .unwrap_or_else(|| default.to_string())
        .to_lowercase();
    match value.as_str() {
        "y" | "yes" | "t" | "true" | "on" | "1" => Ok(true),
        "n" | "no" | "f" | "false" | "off" | "0" => Ok(false),
        _ => Err(ConfigParseError::new(format!(
            "invalid truth value {} for environment {}",
            python_repr(&value),
            python_repr(varname)
        ))),
    }
}

/// Source int_env: parse an integer environment value without narrowing it.
pub fn int_env<D: Into<BigInt>>(varname: &str, default: D) -> Result<BigInt, ConfigParseError> {
    int_env_from(varname, default, |name| std::env::var(name).ok())
}

/// Source int_env with an injected environment lookup.
pub fn int_env_from<D: Into<BigInt>>(
    varname: &str,
    default: D,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<BigInt, ConfigParseError> {
    let default = default.into();
    integer_to_string(&default).map_err(|error| {
        ConfigParseError::with_class(SourceErrorClass::ValueError, error.to_string())
    })?;
    match lookup(varname) {
        Some(value) => parse_decimal_integer(&value).map_err(|error| {
            ConfigParseError::with_class(SourceErrorClass::ValueError, error.to_string())
        }),
        None => Ok(default),
    }
}
pub trait SourceEnum: Clone + 'static {
    fn source_name() -> &'static str;
    fn from_source_str(value: &str) -> Result<Self, ConfigParseError>;

    fn from_source_str_with_repr(value: &str, _repr: &str) -> Result<Self, ConfigParseError> {
        Self::from_source_str(value)
    }
}

pub fn parse_enum_class<E: SourceEnum>(
    value: Result<E, ConfigParseError>,
) -> Result<E, ConfigParseError> {
    value
}

impl SourceEnum for ExplicitX64Mode {
    fn source_name() -> &'static str {
        "<enum 'ExplicitX64Mode'>"
    }

    fn from_source_str(value: &str) -> Result<Self, ConfigParseError> {
        match value {
            "warn" => Ok(Self::Warn),
            "error" => Ok(Self::Error),
            "allow" => Ok(Self::Allow),
            _ => Err(ConfigParseError::new(format!(
                "{} is not a valid ExplicitX64Mode",
                python_repr(value)
            ))),
        }
    }

    fn from_source_str_with_repr(value: &str, repr: &str) -> Result<Self, ConfigParseError> {
        Self::from_source_str(value).map_err(|_| {
            ConfigParseError::with_class(
                SourceErrorClass::ValueError,
                format!("{repr} is not a valid ExplicitX64Mode"),
            )
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LegacyPrngKeyState {
    Allow,
    Warn,
    Error,
}

impl LegacyPrngKeyState {
    pub const ALLOW: Self = Self::Allow;
    pub const WARN: Self = Self::Warn;
    pub const ERROR: Self = Self::Error;

    pub const fn value(self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::Warn => "warn",
            Self::Error => "error",
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Allow => "ALLOW",
            Self::Warn => "WARN",
            Self::Error => "ERROR",
        }
    }

    pub const fn repr(self) -> &'static str {
        match self {
            Self::Allow => "<LegacyPrngKeyState.ALLOW: 'allow'>",
            Self::Warn => "<LegacyPrngKeyState.WARN: 'warn'>",
            Self::Error => "<LegacyPrngKeyState.ERROR: 'error'>",
        }
    }
}

impl fmt::Display for LegacyPrngKeyState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.value())
    }
}

impl SourceEnum for LegacyPrngKeyState {
    fn source_name() -> &'static str {
        "<enum 'LegacyPrngKeyState'>"
    }

    fn from_source_str(value: &str) -> Result<Self, ConfigParseError> {
        match value {
            "allow" => Ok(Self::Allow),
            "warn" => Ok(Self::Warn),
            "error" => Ok(Self::Error),
            _ => Err(ConfigParseError::new(format!(
                "{} is not a valid LegacyPrngKeyState",
                python_repr(value)
            ))),
        }
    }

    fn from_source_str_with_repr(value: &str, repr: &str) -> Result<Self, ConfigParseError> {
        Self::from_source_str(value).map_err(|_| {
            ConfigParseError::with_class(
                SourceErrorClass::ValueError,
                format!("{repr} is not a valid LegacyPrngKeyState"),
            )
        })
    }
}
impl SourceEnum for NumpyDtypePromotion {
    fn source_name() -> &'static str {
        "<enum 'NumpyDtypePromotion'>"
    }

    fn from_source_str(value: &str) -> Result<Self, ConfigParseError> {
        match value {
            "standard" => Ok(Self::Standard),
            "strict" => Ok(Self::Strict),
            _ => Err(ConfigParseError::new(format!(
                "{} is not a valid NumpyDtypePromotion",
                python_repr(value)
            ))),
        }
    }

    fn from_source_str_with_repr(value: &str, repr: &str) -> Result<Self, ConfigParseError> {
        Self::from_source_str(value).map_err(|_| {
            ConfigParseError::with_class(
                SourceErrorClass::ValueError,
                format!("{repr} is not a valid NumpyDtypePromotion"),
            )
        })
    }
}
