use super::*;


pub struct StateOptions<P: NativeConfigProvider> {
    pub parser: Option<NativeParser<P>>,
    pub global_hook: Option<GlobalHook<P>>,
    pub thread_local_hook: Option<ThreadHook<P>>,
    pub default_context_manager_value: Option<P::Value>,
    pub contextmanager_flag: bool,
    pub metadata: ConfigMetadata,
}

impl<P: NativeConfigProvider> Default for StateOptions<P> {
    fn default() -> Self {
        Self {
            parser: None,
            global_hook: None,
            thread_local_hook: None,
            default_context_manager_value: None,
            contextmanager_flag: false,
            metadata: ConfigMetadata::default(),
        }
    }
}

pub(super) trait EntryOps<P: NativeConfigProvider> {
    fn update_native(&self, value: P::Value) -> Result<(), ConfigError<P::Error>>;
    fn read_native(&self) -> Result<P::Value, ConfigError<P::Error>>;
}

pub(super) struct StateInner<P: NativeConfigProvider> {
    pub(super) provider: Arc<P>,
    pub(super) id: P::Id,
    pub(super) name: String,
    pub(super) parser: NativeParser<P>,
    pub(super) global_hook: Mutex<Option<GlobalHook<P>>>,
    pub(super) thread_local_hook: Mutex<Option<ThreadHook<P>>>,
    pub(super) default_context_manager_value: Option<P::Value>,
}

impl<P: NativeConfigProvider> EntryOps<P> for StateInner<P> {
    fn update_native(&self, value: P::Value) -> Result<(), ConfigError<P::Error>> {
        let parsed = (self.parser)(value).map_err(ConfigError::Parse)?;
        self.provider
            .set_global(self.id, parsed.clone())
            .map_err(ConfigError::Provider)?;
        let hook = self
            .global_hook
            .lock()
            .expect("config global hook poisoned")
            .clone();
        if let Some(hook) = hook {
            hook(parsed).map_err(ConfigError::Hook)?;
        }
        Ok(())
    }

    fn read_native(&self) -> Result<P::Value, ConfigError<P::Error>> {
        self.provider.get(self.id).map_err(ConfigError::Provider)
    }
}

/// Raw source-compatible native state handle.
pub struct State<P: NativeConfigProvider> {
    pub(super) inner: Arc<StateInner<P>>,
}

impl<P: NativeConfigProvider> Clone for State<P> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<P: NativeConfigProvider> State<P> {
    pub fn name(&self) -> &str {
        &self.inner.name
    }

    /// Raw native `Config::Get`, preserving the provider value.
    pub fn value(&self) -> Result<P::Value, ConfigError<P::Error>> {
        self.inner
            .provider
            .get(self.inner.id)
            .map_err(ConfigError::Provider)
    }
    pub fn get_global(&self) -> Result<P::Value, ConfigError<P::Error>> {
        self.inner
            .provider
            .get_global(self.inner.id)
            .map_err(ConfigError::Provider)
    }
    pub fn get_local(&self) -> Result<NativeSlot<P::Value>, ConfigError<P::Error>> {
        self.inner
            .provider
            .get_local(self.inner.id)
            .map_err(ConfigError::Provider)
    }

    /// Raw native `Config::SetGlobal`; it intentionally bypasses parser/hooks.
    pub fn set_global(&self, value: P::Value) -> Result<(), ConfigError<P::Error>> {
        self.inner
            .provider
            .set_global(self.inner.id, value)
            .map_err(ConfigError::Provider)
    }
    /// Source `State._set`: parser, native set, then global hook.
    pub fn set(&self, value: P::Value) -> Result<(), ConfigError<P::Error>> {
        self.update_native(value)
    }
    pub fn update_native(&self, value: P::Value) -> Result<(), ConfigError<P::Error>> {
        self.inner.update_native(value)
    }
    pub fn set_local(&self, value: NativeSlot<P::Value>) -> Result<(), ConfigError<P::Error>> {
        self.inner
            .provider
            .set_local(self.inner.id, value)
            .map_err(ConfigError::Provider)
    }
    pub fn swap_local(
        &self,
        value: NativeSlot<P::Value>,
    ) -> Result<NativeSlot<P::Value>, ConfigError<P::Error>> {
        self.inner
            .provider
            .swap_local(self.inner.id, value)
            .map_err(ConfigError::Provider)
    }

    pub fn typed_value<T>(&self) -> Result<T, ConfigError<P::Error>>
    where
        T: Clone + 'static,
        P: NativeConfigProvider,
        T: NativeConfigCodec<P, T>,
    {
        T::decode(self.value()?).map_err(ConfigError::Parse)
    }
    pub fn typed_global<T>(&self) -> Result<T, ConfigError<P::Error>>
    where
        T: Clone + 'static,
        T: NativeConfigCodec<P, T>,
    {
        T::decode(self.get_global()?).map_err(ConfigError::Parse)
    }
    pub fn typed_local<T>(&self) -> Result<Option<T>, ConfigError<P::Error>>
    where
        T: Clone + 'static,
        T: NativeConfigCodec<P, T>,
    {
        match self.get_local()? {
            NativeSlot::Unset => Ok(None),
            NativeSlot::Value(value) => T::decode(value).map(Some).map_err(ConfigError::Parse),
        }
    }
    pub fn set_typed<T>(&self, value: T) -> Result<(), ConfigError<P::Error>>
    where
        T: Clone + 'static,
        T: NativeConfigCodec<P, T>,
    {
        self.set(T::encode(value).map_err(ConfigError::Parse)?)
    }
    pub fn with_typed<T>(&self, value: T) -> Result<StateContextManager<P>, ConfigError<P::Error>>
    where
        T: Clone + 'static,
        T: NativeConfigCodec<P, T>,
    {
        self.with(NativeSlot::Value(
            T::encode(value).map_err(ConfigError::Parse)?,
        ))
    }
    pub fn with(
        &self,
        value: NativeSlot<P::Value>,
    ) -> Result<StateContextManager<P>, ConfigError<P::Error>> {
        let value = match value {
            NativeSlot::Unset => {
                return Err(ConfigError::MissingContextValue(self.name().to_owned()));
            }
            NativeSlot::Value(value) => (self.inner.parser)(value).map_err(ConfigError::Parse)?,
        };
        Ok(StateContextManager {
            state: self.clone(),
            new_value: value,
            previous: None,
            entered: false,
            restored: false,
            auto_drop: false,
            thread_id: thread::current().id(),
            _not_send: PhantomData,
        })
    }
    pub fn with_default(&self) -> Result<StateContextManager<P>, ConfigError<P::Error>> {
        self.with(
            self.inner
                .default_context_manager_value
                .clone()
                .map_or(NativeSlot::Unset, NativeSlot::Value),
        )
    }

    pub fn add_hooks(
        &self,
        global_hook: Option<GlobalHook<P>>,
        thread_local_hook: Option<ThreadHook<P>>,
    ) -> Result<(), ConfigError<P::Error>> {
        *self
            .inner
            .global_hook
            .lock()
            .expect("config global hook poisoned") = global_hook.clone();
        *self
            .inner
            .thread_local_hook
            .lock()
            .expect("config thread-local hook poisoned") = thread_local_hook;
        if let Some(hook) = global_hook {
            hook(self.get_global()?).map_err(ConfigError::Hook)?;
        }
        Ok(())
    }
}

impl<P: NativeConfigProvider> StateInner<P> {
    fn update_native(&self, value: P::Value) -> Result<(), ConfigError<P::Error>> {
        <Self as EntryOps<P>>::update_native(self, value)
    }
}

pub struct StateContextManager<P: NativeConfigProvider> {
    state: State<P>,
    new_value: P::Value,
    previous: Option<NativeSlot<P::Value>>,
    entered: bool,
    restored: bool,
    auto_drop: bool,
    thread_id: ThreadId,
    _not_send: PhantomData<std::rc::Rc<()>>,
}

impl<P: NativeConfigProvider> StateContextManager<P> {
    pub fn enter(&mut self) -> Result<(), ConfigError<P::Error>> {
        self.check_thread()?;
        if self.entered {
            return Err(ConfigError::AlreadyEntered);
        }
        let previous = self
            .state
            .swap_local(NativeSlot::Value(self.new_value.clone()))?;
        self.previous = Some(previous);
        self.entered = true;
        self.restored = false;
        self.auto_drop = false;
        self.call_thread_hook(NativeSlot::Value(self.new_value.clone()))?;
        self.auto_drop = true;
        Ok(())
    }

    /// Fallible restoration path. `Drop` below is necessarily best effort.
    pub fn finish(&mut self) -> Result<(), ConfigError<P::Error>> {
        self.check_thread()?;
        if !self.entered {
            return Err(ConfigError::NotEntered);
        }
        let previous = self
            .previous
            .clone()
            .expect("entered context has previous slot");
        // Disable Drop before any fallible provider or hook call. If either
        // fails, a caller may retry finish explicitly without a double restore
        // or a second panic during unwinding.
        self.auto_drop = false;
        if !self.restored {
            self.state.set_local(previous.clone())?;
            self.restored = true;
        }
        self.call_thread_hook(previous)?;
        self.entered = false;
        self.previous = None;
        Ok(())
    }

    fn call_thread_hook(&self, slot: NativeSlot<P::Value>) -> Result<(), ConfigError<P::Error>> {
        let hook = self
            .state
            .inner
            .thread_local_hook
            .lock()
            .expect("config thread-local hook poisoned")
            .clone();
        if let Some(hook) = hook {
            let value = match slot {
                NativeSlot::Unset => None,
                NativeSlot::Value(value) if self.state.inner.provider.is_none(&value) => None,
                NativeSlot::Value(value) => Some(value),
            };
            hook(value).map_err(ConfigError::Hook)?;
        }
        Ok(())
    }

    fn check_thread(&self) -> Result<(), ConfigError<P::Error>> {
        if thread::current().id() != self.thread_id {
            return Err(ConfigError::ThreadViolation);
        }
        Ok(())
    }
}

impl<P: NativeConfigProvider> Drop for StateContextManager<P> {
    fn drop(&mut self) {
        if self.entered && self.auto_drop {
            let _ = self.finish();
        }
    }
}

pub trait SourceTruthiness {
    fn source_truthy(&self) -> Result<bool, ConfigParseError>;
}

/// Provider-facing optional bool protocol used by `optional_bool_state`.
/// Implementations preserve the original provider value for `None` rather
/// than manufacturing a second native representation.
pub trait SourceOptionalBoolValue {
    fn source_optional_truthy(&self) -> Result<Option<bool>, ConfigParseError>;
    fn source_none() -> Self;
}

impl SourceTruthiness for bool {
    fn source_truthy(&self) -> Result<bool, ConfigParseError> {
        Ok(*self)
    }
}

pub fn parse_bool_value<T: SourceTruthiness>(value: &T) -> Result<bool, ConfigParseError> {
    value.source_truthy()
}

pub fn bool_state_parser<P>(value: P::Value) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceTruthiness + From<bool>,
{
    Ok(P::Value::from(value.source_truthy()?))
}

pub fn bool_state_parser_with_validator<P>(
    value: P::Value,
    validator: Option<&BoolValidator<P>>,
) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceTruthiness + From<bool>,
{
    if let Some(validator) = validator {
        validator(&value)?;
    }
    bool_state_parser::<P>(value)
}

pub fn optional_bool_state_parser_with_validator<P>(
    value: P::Value,
    validator: Option<&BoolValidator<P>>,
) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceOptionalBoolValue + From<bool>,
{
    if let Some(validator) = validator {
        validator(&value)?;
    }
    match value.source_optional_truthy()? {
        None => Ok(value),
        Some(value) => Ok(P::Value::from(value)),
    }
}

const UPGRADE_BOOL_HELP: &str = concat!(
    " This will be enabled by default in future versions of JAX, at which point all uses ",
    "of the flag will be considered deprecated (following the `API compatibility policy ",
    "<https://docs.jax.dev/en/latest/api_compatibility.html>`_)."
);
const UPGRADE_BOOL_EXTRA_DESCRIPTION: &str = " (transient)";

pub struct BoolStateOptions<P: NativeConfigProvider> {
    pub update_global_hook: Option<GlobalHook<P>>,
    pub update_thread_local_hook: Option<ThreadHook<P>>,
    pub upgrade: bool,
    pub extra_description: String,
    pub include_in_jit_key: bool,
    pub include_in_trace_context: bool,
    pub include_in_jaxpr_eqn_ctx: bool,
    pub validator: Option<BoolValidator<P>>,
}

impl<P: NativeConfigProvider> Default for BoolStateOptions<P> {
    fn default() -> Self {
        Self {
            update_global_hook: None,
            update_thread_local_hook: None,
            upgrade: false,
            extra_description: String::new(),
            include_in_jit_key: false,
            include_in_trace_context: false,
            include_in_jaxpr_eqn_ctx: false,
            validator: None,
        }
    }
}

pub struct StringStateOptions<P: NativeConfigProvider> {
    pub update_global_hook: Option<GlobalHook<P>>,
    pub update_thread_local_hook: Option<ThreadHook<P>>,
    pub extra_description: String,
    pub include_in_jit_key: bool,
    pub include_in_trace_context: bool,
    pub include_in_jaxpr_eqn_ctx: bool,
}

impl<P: NativeConfigProvider> Default for StringStateOptions<P> {
    fn default() -> Self {
        Self {
            update_global_hook: None,
            update_thread_local_hook: None,
            extra_description: String::new(),
            include_in_jit_key: false,
            include_in_trace_context: false,
            include_in_jaxpr_eqn_ctx: false,
        }
    }
}

/// Source `bool_state` factory over the injected configuration provider.
///
/// Environment lookup and name normalization follow the source order. The
/// constructor default is registered without invoking the update parser;
/// validators are applied only to later updates and context-manager values.
pub fn bool_state<P, L>(
    config: &Config<P>,
    name: impl Into<String>,
    default: bool,
    help: impl Into<String>,
    lookup: L,
    options: BoolStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool> + SourceTruthiness,
    L: Fn(&str) -> Option<String>,
{
    let original_name = name.into();
    let environment_name = original_name.to_uppercase();
    let default = bool_env_from(&environment_name, default, &lookup).map_err(ConfigError::Parse)?;
    let name = original_name.to_lowercase();
    let mut help = help.into();
    let mut extra_description = options.extra_description;
    if options.upgrade {
        help.push(' ');
        help.push_str(UPGRADE_BOOL_HELP);
        extra_description.push_str(UPGRADE_BOOL_EXTRA_DESCRIPTION);
    }
    let validator = options.validator.clone();
    let state = config.register_state_raw_default(
        name.clone(),
        P::Value::from(default),
        StateOptions {
            parser: Some(Arc::new(move |value| {
                bool_state_parser_with_validator::<P>(value, validator.as_ref())
            })),
            global_hook: options.update_global_hook,
            thread_local_hook: options.update_thread_local_hook,
            default_context_manager_value: Some(P::Value::from(true)),
            contextmanager_flag: true,
            metadata: ConfigMetadata {
                include_in_jit_key: options.include_in_jit_key,
                include_in_trace_context: options.include_in_trace_context,
                include_in_jaxpr_eqn_ctx: options.include_in_jaxpr_eqn_ctx,
            },
        },
    )?;
    config.record_option_metadata(&name, "bool".into(), help, extra_description);
    Ok(state)
}

/// Optional variant of [`bool_state`], preserving a provider's native `None`.
pub fn optional_bool_state<P, L>(
    config: &Config<P>,
    name: impl Into<String>,
    default: Option<bool>,
    help: impl Into<String>,
    lookup: L,
    options: BoolStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool> + SourceOptionalBoolValue,
    L: Fn(&str) -> Option<String>,
{
    let original_name = name.into();
    let environment_name = original_name.to_uppercase();
    let default = match default {
        Some(default) => {
            Some(bool_env_from(&environment_name, default, &lookup).map_err(ConfigError::Parse)?)
        }
        None => None,
    };
    let name = original_name.to_lowercase();
    let mut help = help.into();
    let mut extra_description = options.extra_description;
    if options.upgrade {
        help.push(' ');
        help.push_str(UPGRADE_BOOL_HELP);
        extra_description.push_str(UPGRADE_BOOL_EXTRA_DESCRIPTION);
    }
    let validator = options.validator.clone();
    let native_default = default.map_or_else(P::Value::source_none, P::Value::from);
    let state = config.register_state_raw_default(
        name.clone(),
        native_default,
        StateOptions {
            parser: Some(Arc::new(move |value| {
                optional_bool_state_parser_with_validator::<P>(value, validator.as_ref())
            })),
            global_hook: options.update_global_hook,
            thread_local_hook: options.update_thread_local_hook,
            default_context_manager_value: Some(P::Value::from(true)),
            contextmanager_flag: true,
            metadata: ConfigMetadata {
                include_in_jit_key: options.include_in_jit_key,
                include_in_trace_context: options.include_in_trace_context,
                include_in_jaxpr_eqn_ctx: options.include_in_jaxpr_eqn_ctx,
            },
        },
    )?;
    config.record_option_metadata(&name, "bool".into(), help, extra_description);
    Ok(state)
}

/// Source `string_state` factory. Environment/default strings are converted
/// through the provider's identity-preserving source string protocol.
pub fn string_state<P, D, L>(
    config: &Config<P>,
    name: impl Into<String>,
    default: D,
    help: impl Into<String>,
    lookup: L,
    options: StringStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    D: Into<P::Value>,
    P::Value: SourceStringStateValue,
    L: Fn(&str) -> Option<String>,
{
    let default_value = default.into();
    string_state_parser::<P>(default_value.clone()).map_err(ConfigError::Parse)?;
    let original_name = name.into();
    let name = original_name.to_lowercase();
    let environment_name = name.to_uppercase();
    let default = match lookup(&environment_name) {
        Some(value) => P::Value::from_source_string(value),
        None => default_value,
    };
    let help = help.into();
    let extra_description = options.extra_description;
    let state = config.register_state_raw_default(
        name.clone(),
        default,
        StateOptions {
            parser: Some(Arc::new(string_state_parser::<P>)),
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
    config.record_option_metadata(&name, "str".into(), help, extra_description);
    Ok(state)
}

/// Optional source string-state factory preserving the provider's native
/// `None` identity when no environment value is present.
pub fn optional_string_state<P, L>(
    config: &Config<P>,
    name: impl Into<String>,
    default: Option<String>,
    help: impl Into<String>,
    lookup: L,
    options: StringStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: SourceOptionalStringStateValue,
    L: Fn(&str) -> Option<String>,
{
    let default_value = default
        .map(P::Value::from_source_string)
        .unwrap_or_else(P::Value::source_none);
    optional_string_state_value(config, name, default_value, help, lookup, options)
}

/// Canonical optional string-state factory over an already classified source
/// value. This preserves `None` and string-subclass identity when no
/// environment override is supplied.
pub fn optional_string_state_value<P, L>(
    config: &Config<P>,
    name: impl Into<String>,
    default: P::Value,
    help: impl Into<String>,
    lookup: L,
    options: StringStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: SourceOptionalStringStateValue,
    L: Fn(&str) -> Option<String>,
{
    optional_string_state_parser::<P>(default.clone()).map_err(ConfigError::Parse)?;
    let original_name = name.into();
    let name = original_name.to_lowercase();
    let environment_name = name.to_uppercase();
    let default = match lookup(&environment_name) {
        Some(value) => P::Value::from_source_string(value),
        None => default,
    };
    let help = help.into();
    let extra_description = options.extra_description;
    let state = config.register_state_raw_default(
        name.clone(),
        default,
        StateOptions {
            parser: Some(Arc::new(optional_string_state_parser::<P>)),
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
    config.record_option_metadata(&name, "str".into(), help, extra_description);
    Ok(state)
}

/// Shared options for integer and floating-point state factories.
pub struct NumericStateOptions<P: NativeConfigProvider> {
    pub update_global_hook: Option<GlobalHook<P>>,
    pub update_thread_local_hook: Option<ThreadHook<P>>,
    pub include_in_jit_key: bool,
    pub include_in_trace_context: bool,
    pub include_in_jaxpr_eqn_ctx: bool,
    pub validator: Option<BoolValidator<P>>,
}

impl<P: NativeConfigProvider> Default for NumericStateOptions<P> {
    fn default() -> Self {
        Self {
            update_global_hook: None,
            update_thread_local_hook: None,
            include_in_jit_key: false,
            include_in_trace_context: false,
            include_in_jaxpr_eqn_ctx: false,
            validator: None,
        }
    }
}

pub type IntStateOptions<P> = NumericStateOptions<P>;

/// Source options for floating-point state factories. Float states only
/// expose the two update hooks; the source factory does not accept numeric
/// validators or metadata flags.
pub struct FloatStateOptions<P: NativeConfigProvider> {
    pub update_global_hook: Option<GlobalHook<P>>,
    pub update_thread_local_hook: Option<ThreadHook<P>>,
}

impl<P: NativeConfigProvider> Default for FloatStateOptions<P> {
    fn default() -> Self {
        Self {
            update_global_hook: None,
            update_thread_local_hook: None,
        }
    }
}

pub(super) fn parse_integer_environment(value: &str) -> Option<BigInt> {
    parse_decimal_integer(value).ok()
}
pub(super) fn parse_float_environment(value: &str) -> Option<f64> {
    let mut normalized = String::with_capacity(value.len());
    for character in value.trim_matches(is_python_whitespace).chars() {
        if character == '_' {
            normalized.push(character);
            continue;
        }
        if let Some(digit) = unicode_decimal_digit(character) {
            normalized.push(char::from_digit(digit, 10)?);
        } else {
            normalized.push(character);
        }
    }
    let (sign, body) = if normalized.starts_with('+') || normalized.starts_with('-') {
        (&normalized[..1], &normalized[1..])
    } else {
        ("", normalized.as_str())
    };
    if matches!(body.to_ascii_lowercase().as_str(), "inf" | "infinity") {
        return Some(if sign == "-" {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }
    if body.eq_ignore_ascii_case("nan") {
        return Some(if sign == "-" { -f64::NAN } else { f64::NAN });
    }
    if !valid_float_literal(body) {
        return None;
    }
    normalized.replace('_', "").parse().ok()
}

fn is_python_whitespace(character: char) -> bool {
    matches!(
        character,
        '\u{0009}'..='\u{000d}'
            | '\u{0020}'
            | '\u{0085}'
            | '\u{00a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
    )
}

pub(super) fn valid_float_literal(value: &str) -> bool {
    let bytes = value.as_bytes();
    let mut index = 0;
    let mut before_dot = false;
    let mut after_dot = false;
    while index < bytes.len() && bytes[index].is_ascii_digit() {
        before_dot = true;
        index += 1;
        if index < bytes.len() && bytes[index] == b'_' {
            if index + 1 >= bytes.len() || !bytes[index + 1].is_ascii_digit() {
                return false;
            }
            index += 1;
        }
    }
    if index < bytes.len() && bytes[index] == b'.' {
        index += 1;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            after_dot = true;
            index += 1;
            if index < bytes.len() && bytes[index] == b'_' {
                if index + 1 >= bytes.len() || !bytes[index + 1].is_ascii_digit() {
                    return false;
                }
                index += 1;
            }
        }
    }
    if !before_dot && !after_dot {
        return false;
    }
    if index < bytes.len() && matches!(bytes[index], b'e' | b'E') {
        index += 1;
        if index < bytes.len() && matches!(bytes[index], b'+' | b'-') {
            index += 1;
        }
        let mut exponent_digits = false;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            exponent_digits = true;
            index += 1;
            if index < bytes.len() && bytes[index] == b'_' {
                if index + 1 >= bytes.len() || !bytes[index + 1].is_ascii_digit() {
                    return false;
                }
                index += 1;
            }
        }
        if !exponent_digits {
            return false;
        }
    }
    index == bytes.len()
}

fn unicode_decimal_digit(character: char) -> Option<u32> {
    if get_general_category(character) != GeneralCategory::DecimalNumber {
        return None;
    }
    let value = character as u32;
    let mut block_start = value;
    while block_start > 0 {
        let previous = char::from_u32(block_start - 1)?;
        if get_general_category(previous) != GeneralCategory::DecimalNumber {
            break;
        }
        block_start -= 1;
    }
    Some((value - block_start) % 10)
}

fn invalid_environment_value(name: &str, value: &str) -> ConfigParseError {
    ConfigParseError::with_class(
        SourceErrorClass::ValueError,
        format!("Invalid value \"{value}\" for JAX flag {name}"),
    )
}

/// Source `int_state` factory over the injected configuration provider.
pub fn int_state<P, D, L>(
    config: &Config<P>,
    name: impl Into<String>,
    default: D,
    help: impl Into<String>,
    lookup: L,
    options: IntStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    D: Into<P::Value>,
    P::Value: From<BigInt> + SourceNumericValue,
    L: Fn(&str) -> Option<String>,
{
    let default_value = default.into();
    int_state_parser::<P>(default_value.clone()).map_err(ConfigError::Parse)?;
    let original_name = name.into();
    let name = original_name.to_lowercase();
    let environment_name = name.to_uppercase();
    let default = match lookup(&environment_name) {
        Some(value) => P::Value::from(
            parse_integer_environment(&value)
                .ok_or_else(|| invalid_environment_value(&name, &value))
                .map_err(ConfigError::Parse)?,
        ),
        None => default_value,
    };
    let validator = options.validator.clone();
    let state = config.register_state_raw_default(
        name.clone(),
        default,
        StateOptions {
            parser: Some(Arc::new(move |value| {
                int_state_parser_with_validator::<P, _>(value, |value| {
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
    config.record_option_metadata(&name, "int".into(), help.into(), String::new());
    Ok(state)
}

/// Source `float_state` factory over the injected configuration provider.
pub fn float_state<P, D, L>(
    config: &Config<P>,
    name: impl Into<String>,
    default: D,
    help: impl Into<String>,
    lookup: L,
    options: FloatStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    D: Into<P::Value>,
    P::Value: From<f64> + SourceNumericValue,
    L: Fn(&str) -> Option<String>,
{
    let default_value = default.into();
    float_state_parser::<P>(default_value.clone()).map_err(ConfigError::Parse)?;
    let original_name = name.into();
    let name = original_name.to_lowercase();
    let environment_name = name.to_uppercase();
    let default = match lookup(&environment_name) {
        Some(value) => P::Value::from(
            parse_float_environment(&value)
                .ok_or_else(|| invalid_environment_value(&name, &value))
                .map_err(ConfigError::Parse)?,
        ),
        None => default_value,
    };
    let state = config.register_state_raw_default(
        name.clone(),
        default,
        StateOptions {
            parser: Some(Arc::new(float_state_parser::<P>)),
            global_hook: options.update_global_hook,
            thread_local_hook: options.update_thread_local_hook,
            default_context_manager_value: None,
            contextmanager_flag: true,
            metadata: ConfigMetadata::default(),
        },
    )?;
    config.record_option_metadata(&name, "float".into(), help.into(), String::new());
    Ok(state)
}
