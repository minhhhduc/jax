// Copyright 2023 The JAX Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Deprecation lookup and acceleration state.
//!
//! Python exposes module-level `__getattr__` factories and a process-global
//! registry. Rust cannot mutate a module's namespace implicitly, so
//! [`deprecation_getattr`] returns an explicit lookup object whose [`get`]
//! method has the same warning/error behavior. The lookup owns shared value
//! handles and caches successful lookups, matching the source's
//! `@functools.cache`; failed attribute lookups are not cached.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::panic::Location;
use std::sync::{Arc, Mutex, OnceLock};

use num_bigint::BigInt;
use unicode_general_category::{GeneralCategory, get_general_category};

pub use jax_macros::dataclass;

const CPYTHON_UNICODE_VERSION: (u64, u64, u64) = (15, 0, 0);
const _: () = assert!(
    unicode_general_category::UNICODE_VERSION.0 == CPYTHON_UNICODE_VERSION.0,
    "python_repr requires Unicode 15.0.0 major category data"
);
const _: () = assert!(
    unicode_general_category::UNICODE_VERSION.1 == CPYTHON_UNICODE_VERSION.1,
    "python_repr requires Unicode 15.0.0 minor category data"
);
const _: () = assert!(
    unicode_general_category::UNICODE_VERSION.2 == CPYTHON_UNICODE_VERSION.2,
    "python_repr requires Unicode 15.0.0 patch category data"
);

/// A value and message associated with a deprecated module attribute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeprecatedAttribute<T> {
    /// Warning/error text returned for this attribute.
    pub message: String,
    /// The shared value returned while the attribute is not accelerated.
    pub value: Option<Arc<T>>,
}

impl<T> DeprecatedAttribute<T> {
    /// Creates a deprecated attribute that returns `value` with a warning.
    pub fn warning(message: impl Into<String>, value: T) -> Self {
        Self {
            message: message.into(),
            value: Some(Arc::new(value)),
        }
    }

    /// Creates an accelerated attribute that raises its message.
    pub fn accelerated(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            value: None,
        }
    }
}

/// Attribute lookup errors corresponding to Python `AttributeError` paths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AttributeLookupError {
    /// The deprecated attribute was accelerated and is no longer available.
    Deprecated(String),
    /// The module has no attribute with this name.
    Missing { module: String, name: String },
    /// A dictionary-style acceleration query named a non-deprecated attribute.
    KeyError { name: String },
    /// A warning filter promoted a deprecation warning to an error.
    Warning(String),
}

impl fmt::Display for AttributeLookupError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Deprecated(message) | Self::Warning(message) => formatter.write_str(message),
            Self::Missing { module, name } => {
                write!(
                    formatter,
                    "module {} has no attribute {}",
                    python_repr(module),
                    python_repr(name)
                )
            }
            Self::KeyError { name } => formatter.write_str(&python_repr(name)),
        }
    }
}

impl AttributeLookupError {
    /// Returns the source-level exception category for callers that need to
    /// distinguish a dictionary `KeyError` from an `AttributeError` path.
    pub const fn category(&self) -> &'static str {
        match self {
            Self::Deprecated(_) | Self::Missing { .. } => "AttributeError",
            Self::KeyError { .. } => "KeyError",
            Self::Warning(_) => "DeprecationWarning",
        }
    }
}

impl std::error::Error for AttributeLookupError {}

/// Explicit Rust equivalent of a module-level deprecated `__getattr__`.
pub struct DeprecationLookup<T> {
    module: String,
    attributes: HashMap<String, DeprecatedAttribute<T>>,
    cached: RefCell<HashMap<String, Arc<T>>>,
}

impl<T> DeprecationLookup<T> {
    /// Look up `name`, warning and returning its value unless accelerated.
    #[track_caller]
    pub fn get(&self, name: &str) -> Result<Arc<T>, AttributeLookupError> {
        if let Some(value) = self.cached.borrow().get(name).cloned() {
            return Ok(value);
        }

        let Some(attribute) = self.attributes.get(name) else {
            return Err(AttributeLookupError::Missing {
                module: self.module.clone(),
                name: name.to_owned(),
            });
        };
        let Some(value) = attribute.value.clone() else {
            return Err(AttributeLookupError::Deprecated(attribute.message.clone()));
        };
        emit_warning(
            &attribute.message,
            BigInt::from(2_u8),
            Some(&self.module),
            Location::caller(),
        )
        .map_err(|error| AttributeLookupError::Warning(error.message))?;
        self.cached
            .borrow_mut()
            .insert(name.to_owned(), Arc::clone(&value));
        Ok(value)
    }

    /// Accelerate each named deprecated attribute in this lookup.
    ///
    /// Existing successful cache entries intentionally remain valid, matching
    /// Python's `functools.cache` behavior when the source mapping is mutated.
    pub fn accelerate(
        &mut self,
        names: impl IntoIterator<Item = impl AsRef<str>>,
    ) -> Result<(), AttributeLookupError> {
        for name in names {
            let name = name.as_ref();
            let Some(attribute) = self.attributes.get_mut(name) else {
                return Err(AttributeLookupError::KeyError {
                    name: name.to_owned(),
                });
            };
            attribute.value = None;
        }
        Ok(())
    }

    /// Returns whether `name` is an accelerated deprecated attribute.
    pub fn is_accelerated(&self, name: &str) -> Result<bool, AttributeLookupError> {
        self.attributes
            .get(name)
            .map(|attribute| attribute.value.is_none())
            .ok_or_else(|| AttributeLookupError::KeyError {
                name: name.to_owned(),
            })
    }
}

/// Constructs an explicit lookup object for deprecated module attributes.
pub fn deprecation_getattr<T>(
    module: impl Into<String>,
    attributes: impl IntoIterator<Item = (String, DeprecatedAttribute<T>)>,
) -> DeprecationLookup<T> {
    DeprecationLookup {
        module: module.into(),
        attributes: attributes.into_iter().collect(),
        cached: RefCell::new(HashMap::new()),
    }
}

/// Accelerates deprecated attributes in an explicit lookup object.
pub fn accelerate_getattr_deprecation<T>(
    lookup: &mut DeprecationLookup<T>,
    names: impl IntoIterator<Item = impl AsRef<str>>,
) -> Result<(), AttributeLookupError> {
    lookup.accelerate(names)
}

/// Returns whether an attribute in an explicit lookup object is accelerated.
pub fn is_accelerated_attribute<T>(
    lookup: &DeprecationLookup<T>,
    name: &str,
) -> Result<bool, AttributeLookupError> {
    lookup.is_accelerated(name)
}

/// State for one named deprecation.
#[derive(Clone, Copy)]
#[dataclass(slots, init = generated, eq = derive, repr = source_bool)]
pub struct DeprecationState {
    /// Whether this deprecation has been accelerated from warning to error.
    #[dataclass(default = false)]
    pub accelerated: bool,
}

static REGISTERED_DEPRECATIONS: OnceLock<Mutex<HashMap<String, DeprecationState>>> =
    OnceLock::new();
static WARNINGS: OnceLock<Mutex<Vec<Warning>>> = OnceLock::new();
static WARNING_FILTER: OnceLock<Mutex<WarningFilter>> = OnceLock::new();
static SEEN_WARNINGS: OnceLock<Mutex<HashSet<WarningKey>>> = OnceLock::new();
pub type WarningHandler = Arc<dyn Fn(&Warning) + Send + Sync + 'static>;
static WARNING_HANDLER: OnceLock<Mutex<Option<WarningHandler>>> = OnceLock::new();

fn registry() -> &'static Mutex<HashMap<String, DeprecationState>> {
    REGISTERED_DEPRECATIONS.get_or_init(|| {
        let mut registry = HashMap::new();
        for id in [
            "jax-array-numpy-dtype",
            "jax-nn-one-hot-float-input",
            "jax-numpy-astype-complex-to-real",
            "jax-pallas-triton",
            "jax-pallas-mgpu-program-id",
            "jax-pallas-device-id-type",
            "jax-pallas-sc-bitcast",
            "jax-pallas-buffertype-manual",
        ] {
            registry.insert(id.to_owned(), DeprecationState::default());
        }
        Mutex::new(registry)
    })
}

fn warning_store() -> &'static Mutex<Vec<Warning>> {
    WARNINGS.get_or_init(|| Mutex::new(Vec::new()))
}

fn warning_filter() -> &'static Mutex<WarningFilter> {
    WARNING_FILTER.get_or_init(|| Mutex::new(WarningFilter::Default))
}

fn seen_warnings() -> &'static Mutex<HashSet<WarningKey>> {
    SEEN_WARNINGS.get_or_init(|| Mutex::new(HashSet::new()))
}

fn warning_handler() -> &'static Mutex<Option<WarningHandler>> {
    WARNING_HANDLER.get_or_init(|| Mutex::new(None))
}

/// Python-warning-compatible delivery policy for the deprecation provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarningFilter {
    /// Deliver one warning for each source call site until cleared.
    Default,
    /// Deliver one warning for each message/category pair until cleared.
    Once,
    /// Deliver one warning for each message/category/module pair until cleared.
    Module,
    /// Deliver every warning occurrence.
    Always,
    /// Suppress warning delivery.
    Ignore,
    /// Promote warning delivery to a `DeprecationWarning` error.
    Error,
}

/// Selects the process-wide warning delivery policy.
pub fn set_warning_filter(filter: WarningFilter) {
    *warning_filter()
        .lock()
        .expect("deprecation warning filter poisoned") = filter;
    seen_warnings()
        .lock()
        .expect("deprecation warning history poisoned")
        .clear();
}

/// Restores the default warning policy.
pub fn reset_warning_filter() {
    set_warning_filter(WarningFilter::Default);
}

/// Installs a process-wide sink for delivered warnings.
pub fn install_warning_handler(handler: WarningHandler) {
    *warning_handler()
        .lock()
        .expect("deprecation warning handler poisoned") = Some(handler);
}

/// Removes the process-wide warning sink.
pub fn clear_warning_handler() {
    *warning_handler()
        .lock()
        .expect("deprecation warning handler poisoned") = None;
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct WarningKey {
    message: String,
    category: String,
    module: Option<String>,
    file: String,
    line: u32,
}

fn emit_warning(
    message: &str,
    stacklevel: BigInt,
    module: Option<&str>,
    caller: &'static Location<'static>,
) -> Result<(), DeprecationError> {
    emit_warning_with_category(message, stacklevel, module, caller, "DeprecationWarning")
}

/// What a scoped warning interceptor wants done with a warning.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WarningAction {
    /// The interceptor consumed the warning; nothing else is delivered.
    Handled,
    /// The interceptor turns the warning into an error.
    Raise,
}

/// A thread-local warning interceptor.
///
/// Returning `None` declines the warning and lets lower interceptors (and the
/// process-wide handler) see it. Interceptors run before the filter/dedup
/// pipeline so a scoped capture observes every occurrence, which is what makes
/// the source test-capture utilities thread-safe.
pub type WarningInterceptor = Arc<dyn Fn(&Warning) -> Option<WarningAction> + Send + Sync>;

thread_local! {
    static INTERCEPTORS: RefCell<Vec<WarningInterceptor>> = const { RefCell::new(Vec::new()) };
}

/// Pops its interceptor when dropped.
pub struct WarningScope(());

impl Drop for WarningScope {
    fn drop(&mut self) {
        INTERCEPTORS.with(|stack| {
            stack.borrow_mut().pop();
        });
    }
}

/// Pushes a thread-local warning interceptor for the scope's lifetime.
pub fn push_warning_interceptor(interceptor: WarningInterceptor) -> WarningScope {
    INTERCEPTORS.with(|stack| stack.borrow_mut().push(interceptor));
    WarningScope(())
}

/// Runs the thread-local interceptors from newest to oldest.
fn run_warning_interceptors(warning: &Warning) -> Option<WarningAction> {
    let stack: Vec<WarningInterceptor> = INTERCEPTORS.with(|stack| stack.borrow().clone());
    for interceptor in stack.iter().rev() {
        if let Some(action) = interceptor(warning) {
            return Some(action);
        }
    }
    None
}

fn emit_warning_with_category(
    message: &str,
    stacklevel: BigInt,
    module: Option<&str>,
    caller: &'static Location<'static>,
    category: &str,
) -> Result<(), DeprecationError> {
    let intercepted = Warning {
        message: message.to_owned(),
        stacklevel: stacklevel.clone(),
        category: category.to_owned(),
        module: module.map(str::to_owned),
        file: caller.file().to_owned(),
        line: caller.line(),
    };
    match run_warning_interceptors(&intercepted) {
        Some(WarningAction::Handled) => return Ok(()),
        Some(WarningAction::Raise) => {
            return Err(DeprecationError {
                class: ErrorClass::Custom(category.to_owned()),
                message: message.to_owned(),
            });
        }
        None => {}
    }
    let filter = *warning_filter()
        .lock()
        .expect("deprecation warning filter poisoned");
    if filter == WarningFilter::Ignore {
        return Ok(());
    }
    if filter == WarningFilter::Error {
        return Err(DeprecationError {
            class: ErrorClass::Custom(category.to_owned()),
            message: message.to_owned(),
        });
    }
    let key = WarningKey {
        message: message.to_owned(),
        category: category.to_owned(),
        module: module.map(str::to_owned),
        file: caller.file().to_owned(),
        line: caller.line(),
    };
    if filter != WarningFilter::Always {
        let dedup_key = match filter {
            WarningFilter::Default => key.clone(),
            WarningFilter::Once => WarningKey {
                module: None,
                file: String::new(),
                line: 0,
                ..key.clone()
            },
            WarningFilter::Module => WarningKey {
                file: String::new(),
                line: 0,
                ..key.clone()
            },
            WarningFilter::Always | WarningFilter::Ignore | WarningFilter::Error => key.clone(),
        };
        if !seen_warnings()
            .lock()
            .expect("deprecation warning history poisoned")
            .insert(dedup_key)
        {
            return Ok(());
        }
    }
    let warning = Warning {
        message: message.to_owned(),
        stacklevel,
        category: category.to_owned(),
        module: module.map(str::to_owned),
        file: caller.file().to_owned(),
        line: caller.line(),
    };
    warning_store()
        .lock()
        .expect("deprecation warning store poisoned")
        .push(warning.clone());
    let handler = warning_handler()
        .lock()
        .expect("deprecation warning handler poisoned")
        .clone();
    if let Some(handler) = handler {
        handler(&warning);
    } else {
        eprintln!(
            "{}: {} ({}:{})",
            warning.category, warning.message, warning.file, warning.line
        );
    }
    Ok(())
}

/// A queued deprecation warning delivered by [`warn`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Warning {
    /// Warning message.
    pub message: String,
    /// Effective caller stack level (`stacklevel + 1` in the Python source).
    pub stacklevel: BigInt,
    /// Python warning category.
    pub category: String,
    /// Source module when supplied by a module lookup provider.
    pub module: Option<String>,
    /// Rust callsite file used as the provider's location identity.
    pub file: String,
    /// Rust callsite line used as the provider's location identity.
    pub line: u32,
}

/// Removes and returns all queued deprecation warnings.
pub fn take_warnings() -> Vec<Warning> {
    std::mem::take(
        &mut *warning_store()
            .lock()
            .expect("deprecation warning store poisoned"),
    )
}

/// Clears queued deprecation warnings.
pub fn clear_warnings() {
    warning_store()
        .lock()
        .expect("deprecation warning store poisoned")
        .clear();
    seen_warnings()
        .lock()
        .expect("deprecation warning history poisoned")
        .clear();
}

/// Error class supported by accelerated deprecations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ErrorClass {
    /// Python `ValueError` equivalent.
    ValueError,
    /// Python `TypeError` equivalent.
    TypeError,
    /// A source-defined exception class supplied through an error factory.
    Custom(String),
}

/// Factory contract for source-defined exception classes.
pub trait ErrorFactory {
    /// Constructs the Rust error representation for an accelerated warning.
    fn create(&self, message: String) -> DeprecationError;
}

impl ErrorFactory for ErrorClass {
    fn create(&self, message: String) -> DeprecationError {
        DeprecationError {
            class: self.clone(),
            message,
        }
    }
}

/// Error factory for an arbitrary source-level exception class name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CustomErrorFactory {
    class_name: String,
}

impl CustomErrorFactory {
    /// Creates a factory retaining the source exception class name.
    pub fn new(class_name: impl Into<String>) -> Self {
        Self {
            class_name: class_name.into(),
        }
    }
}

impl ErrorFactory for CustomErrorFactory {
    fn create(&self, message: String) -> DeprecationError {
        DeprecationError {
            class: ErrorClass::Custom(self.class_name.clone()),
            message,
        }
    }
}

/// Error raised by [`warn`] when an accelerated deprecation is used.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeprecationError {
    /// Requested source-level error class.
    pub class: ErrorClass,
    /// Error message.
    pub message: String,
}

impl fmt::Display for DeprecationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for DeprecationError {}

/// Registry error for operations on an unknown deprecation ID.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegistryError {
    /// Unknown deprecation ID.
    pub id: String,
}

impl fmt::Display for RegistryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "deprecation_id={} not registered.",
            python_repr(&self.id)
        )
    }
}

/// Shared Python-compatible repr for standalone Cargo CLIs.
#[doc(hidden)]
pub fn python_repr(value: &str) -> String {
    // CPython's unicode_repr uses double quotes only for a string containing
    // a single quote and no double quote. It does not minimize quote counts.
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut rendered = String::with_capacity(value.len() + 2);
    rendered.push(quote);
    for character in value.chars() {
        match character {
            '\\' => rendered.push_str("\\\\"),
            '\n' => rendered.push_str("\\n"),
            '\r' => rendered.push_str("\\r"),
            '\t' => rendered.push_str("\\t"),
            '\0' => rendered.push_str("\\x00"),
            '\x07' => rendered.push_str("\\x07"),
            '\x08' => rendered.push_str("\\x08"),
            '\x0b' => rendered.push_str("\\x0b"),
            '\x0c' => rendered.push_str("\\x0c"),
            character if character == quote => {
                rendered.push('\\');
                rendered.push(character);
            }
            character if character.is_ascii_control() => {
                use std::fmt::Write;
                let _ = write!(rendered, "\\x{:02x}", character as u32);
            }
            character if !is_python_printable(character) => {
                use std::fmt::Write;
                let value = character as u32;
                if value <= 0xff {
                    let _ = write!(rendered, "\\x{:02x}", value);
                } else if value <= 0xffff {
                    let _ = write!(rendered, "\\u{:04x}", value);
                } else {
                    let _ = write!(rendered, "\\U{:08x}", value);
                }
            }
            character => rendered.push(character),
        }
    }
    rendered.push(quote);
    rendered
}

/// Formats a binary64 with CPython's shortest-round-trip decimal style.
///
/// Rust's shortest formatter leaves exact decimal ties unspecified.  Compare
/// those ties against the exact binary value and select the even decimal
/// candidate, matching CPython's mode-0 dtoa path.
pub(crate) fn python_float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value == f64::INFINITY {
        return "inf".to_owned();
    }
    if value == f64::NEG_INFINITY {
        return "-inf".to_owned();
    }
    let negative = value.is_sign_negative();
    if value == 0.0 {
        return if negative { "-0.0" } else { "0.0" }.to_owned();
    }

    let magnitude = value.abs();
    let rendered = format!("{magnitude:e}");
    let (mantissa, exponent) = rendered.split_once('e').expect("Rust float exponent");
    let exponent = exponent.parse::<i32>().expect("Rust float exponent");
    let digits = mantissa.replace('.', "");
    let mut coefficient = BigInt::parse_bytes(digits.as_bytes(), 10)
        .expect("Rust float mantissa is a decimal integer");
    let mut decimal_exponent = exponent - (digits.len() as i32 - 1);

    while (&coefficient % 10_u8) == BigInt::from(0_u8) {
        coefficient /= 10_u8;
        decimal_exponent += 1;
    }

    if (&coefficient % 2_u8) != BigInt::from(0_u8) {
        let lower = &coefficient - 1_u8;
        let upper = &coefficient + 1_u8;
        let lower_midpoint = (&coefficient * 2_u8) - 1_u8;
        let upper_midpoint = (&coefficient * 2_u8) + 1_u8;
        if compare_binary_to_decimal_midpoint(magnitude, &lower_midpoint, decimal_exponent)
            == Ordering::Equal
            && decimal_candidate_roundtrips(&lower, decimal_exponent, magnitude)
        {
            coefficient = lower;
        } else if compare_binary_to_decimal_midpoint(magnitude, &upper_midpoint, decimal_exponent)
            == Ordering::Equal
            && decimal_candidate_roundtrips(&upper, decimal_exponent, magnitude)
        {
            coefficient = upper;
        }
    }

    while (&coefficient % 10_u8) == BigInt::from(0_u8) {
        coefficient /= 10_u8;
        decimal_exponent += 1;
    }

    let digits = coefficient.to_string();
    let decimal_point = decimal_exponent + digits.len() as i32;
    let mut output = if decimal_point <= -4 || decimal_point > 16 {
        let exponent = decimal_point - 1;
        let mut scientific = String::with_capacity(digits.len() + 8);
        scientific.push(digits.as_bytes()[0] as char);
        if digits.len() > 1 {
            scientific.push('.');
            scientific.push_str(&digits[1..]);
        }
        scientific.push('e');
        scientific.push(if exponent < 0 { '-' } else { '+' });
        scientific.push_str(&format!("{:02}", exponent.unsigned_abs()));
        scientific
    } else if decimal_point <= 0 {
        format!("0.{}{}", "0".repeat((-decimal_point) as usize), digits)
    } else if decimal_point as usize >= digits.len() {
        format!(
            "{}{}.0",
            digits,
            "0".repeat(decimal_point as usize - digits.len())
        )
    } else {
        let split = decimal_point as usize;
        format!("{}.{}", &digits[..split], &digits[split..])
    };

    if negative {
        output.insert(0, '-');
    }
    output
}

fn compare_binary_to_decimal_midpoint(
    value: f64,
    midpoint: &BigInt,
    decimal_exponent: i32,
) -> Ordering {
    let bits = value.to_bits();
    let exponent_bits = ((bits >> 52) & 0x7ff) as i32;
    let significand = if exponent_bits == 0 {
        bits & ((1_u64 << 52) - 1)
    } else {
        (1_u64 << 52) | (bits & ((1_u64 << 52) - 1))
    };
    let binary_exponent = if exponent_bits == 0 {
        -1074
    } else {
        exponent_bits - 1023 - 52
    } + 1;

    let mut left_numerator = BigInt::from(significand);
    let mut left_denominator = BigInt::from(1_u8);
    if binary_exponent >= 0 {
        left_numerator <<= binary_exponent as usize;
    } else {
        left_denominator <<= (-binary_exponent) as usize;
    }

    let mut right_numerator = midpoint.clone();
    let mut right_denominator = BigInt::from(1_u8);
    if decimal_exponent >= 0 {
        right_numerator *= BigInt::from(10_u8).pow(decimal_exponent as u32);
    } else {
        right_denominator *= BigInt::from(10_u8).pow((-decimal_exponent) as u32);
    }

    (left_numerator * right_denominator).cmp(&(right_numerator * left_denominator))
}

fn decimal_candidate_roundtrips(coefficient: &BigInt, decimal_exponent: i32, value: f64) -> bool {
    format!("{coefficient}e{decimal_exponent}")
        .parse::<f64>()
        .is_ok_and(|parsed| parsed.to_bits() == value.to_bits())
}

fn is_python_printable(character: char) -> bool {
    if character == ' ' {
        return true;
    }
    matches!(
        get_general_category(character),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
            | GeneralCategory::NonspacingMark
            | GeneralCategory::SpacingMark
            | GeneralCategory::EnclosingMark
            | GeneralCategory::DecimalNumber
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
            | GeneralCategory::ConnectorPunctuation
            | GeneralCategory::DashPunctuation
            | GeneralCategory::OpenPunctuation
            | GeneralCategory::ClosePunctuation
            | GeneralCategory::InitialPunctuation
            | GeneralCategory::FinalPunctuation
            | GeneralCategory::OtherPunctuation
            | GeneralCategory::CurrencySymbol
            | GeneralCategory::ModifierSymbol
            | GeneralCategory::MathSymbol
            | GeneralCategory::OtherSymbol
    )
}

impl std::error::Error for RegistryError {}

/// Registers or resets a globally named deprecation.
pub fn register(deprecation_id: impl Into<String>) {
    registry()
        .lock()
        .expect("deprecation registry poisoned")
        .insert(deprecation_id.into(), DeprecationState::default());
}

/// Removes a globally named deprecation.
pub fn unregister(deprecation_id: &str) -> Result<(), RegistryError> {
    let removed = registry()
        .lock()
        .expect("deprecation registry poisoned")
        .remove(deprecation_id);
    removed.map(|_| ()).ok_or_else(|| RegistryError {
        id: deprecation_id.to_owned(),
    })
}

/// Accelerates a globally named deprecation.
pub fn accelerate(deprecation_id: &str) -> Result<(), RegistryError> {
    let mut registry = registry().lock().expect("deprecation registry poisoned");
    let Some(state) = registry.get_mut(deprecation_id) else {
        return Err(RegistryError {
            id: deprecation_id.to_owned(),
        });
    };
    state.accelerated = true;
    Ok(())
}

/// Returns whether a globally named deprecation is accelerated.
pub fn is_accelerated(deprecation_id: &str) -> Result<bool, RegistryError> {
    registry()
        .lock()
        .expect("deprecation registry poisoned")
        .get(deprecation_id)
        .map(|state| state.accelerated)
        .ok_or_else(|| RegistryError {
            id: deprecation_id.to_owned(),
        })
}

/// Warns while unaccelerated, or returns the requested error when accelerated.
#[track_caller]
pub fn warn<S: Into<BigInt>>(
    deprecation_id: &str,
    message: &str,
    stacklevel: S,
) -> Result<(), DeprecationError> {
    warn_with_error(deprecation_id, message, stacklevel, ErrorClass::ValueError)
}

/// [`warn`] with an explicit built-in error class.
#[track_caller]
pub fn warn_with_error<S: Into<BigInt>>(
    deprecation_id: &str,
    message: &str,
    stacklevel: S,
    error_class: ErrorClass,
) -> Result<(), DeprecationError> {
    warn_with_error_factory(deprecation_id, message, stacklevel, &error_class)
}

/// [`warn`] with a source-defined exception factory.
#[track_caller]
pub fn warn_with_error_factory<S: Into<BigInt>, F: ErrorFactory + ?Sized>(
    deprecation_id: &str,
    message: &str,
    stacklevel: S,
    error_factory: &F,
) -> Result<(), DeprecationError> {
    match is_accelerated(deprecation_id) {
        Ok(true) => Err(error_factory.create(message.to_owned())),
        Ok(false) => {
            let effective_stacklevel = stacklevel.into() + BigInt::from(1_u8);
            emit_warning(message, effective_stacklevel, None, Location::caller())
        }
        Err(error) => Err(DeprecationError {
            class: ErrorClass::ValueError,
            message: error.to_string(),
        }),
    }
}

/// Emits a warning through the shared provider with a source warning category.
///
/// This is the provider seam for non-deprecation callers such as the bounded
/// cache's source `warnings.warn(message)` (`UserWarning`). The process-wide
/// filter, location-aware deduplication, callback capture, default delivery,
/// and `Error` promotion are shared with [`warn`].
#[track_caller]
pub fn warn_with_category<S: Into<BigInt>>(
    message: &str,
    category: impl Into<String>,
    stacklevel: S,
) -> Result<(), DeprecationError> {
    let effective_stacklevel = stacklevel.into() + BigInt::from(1_u8);
    let category = category.into();
    emit_warning_with_category(
        message,
        effective_stacklevel,
        None,
        Location::caller(),
        &category,
    )
}

#[macro_export]
macro_rules! deprecation_getattr {
    ($module:expr, $attributes:expr $(,)?) => {{ $crate::_src::deprecations::deprecation_getattr($module, $attributes) }};
}

#[macro_export]
macro_rules! accelerate_getattr_deprecation {
    ($lookup:expr, $names:expr $(,)?) => {{ $crate::_src::deprecations::accelerate_getattr_deprecation($lookup, $names) }};
}

#[macro_export]
macro_rules! is_accelerated_attribute {
    ($lookup:expr, $name:expr $(,)?) => {{ $crate::_src::deprecations::is_accelerated_attribute($lookup, $name) }};
}

#[macro_export]
macro_rules! register_deprecation {
    ($id:expr $(,)?) => {{ $crate::_src::deprecations::register($id) }};
}

#[macro_export]
macro_rules! unregister_deprecation {
    ($id:expr $(,)?) => {{ $crate::_src::deprecations::unregister($id) }};
}

#[macro_export]
macro_rules! accelerate_deprecation {
    ($id:expr $(,)?) => {{ $crate::_src::deprecations::accelerate($id) }};
}

#[macro_export]
macro_rules! is_deprecation_accelerated {
    ($id:expr $(,)?) => {{ $crate::_src::deprecations::is_accelerated($id) }};
}

#[macro_export]
macro_rules! warn_deprecation {
    ($id:expr, $message:expr, $stacklevel:expr $(,)?) => {{ $crate::_src::deprecations::warn($id, $message, $stacklevel) }};
    ($id:expr, $message:expr, $stacklevel:expr, $error_class:expr $(,)?) => {{ $crate::_src::deprecations::warn_with_error($id, $message, $stacklevel, $error_class) }};
}

/// Calls [`warn_with_error_factory`] with a source-defined error factory.
#[macro_export]
macro_rules! warn_deprecation_with_factory {
    ($id:expr, $message:expr, $stacklevel:expr, $factory:expr $(,)?) => {{ $crate::_src::deprecations::warn_with_error_factory($id, $message, $stacklevel, $factory) }};
}

/// Serialization for library tests that mutate the warning provider.
///
/// The provider state is process-global, mirroring CPython's process-wide
/// `warnings` state, so parallel tests in one binary observe each other's
/// filter, queue, and handler mutations. Serializing those tests and restoring
/// the default state on drop keeps each test's observation deterministic
/// without weakening the assertions, including after a panic.
#[cfg(test)]
pub(crate) mod test_support {
    use std::sync::{Mutex, MutexGuard};

    static WARNING_STATE_LOCK: Mutex<()> = Mutex::new(());

    pub(crate) struct WarningStateGuard {
        _lock: MutexGuard<'static, ()>,
    }

    impl WarningStateGuard {
        pub(crate) fn new() -> Self {
            let lock = WARNING_STATE_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            super::reset_warning_filter();
            super::clear_warning_handler();
            super::clear_warnings();
            Self { _lock: lock }
        }
    }

    impl Drop for WarningStateGuard {
        fn drop(&mut self) {
            super::reset_warning_filter();
            super::clear_warning_handler();
            super::clear_warnings();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[test]
    fn warning_handler_callback_runs_after_handler_lock_release() {
        let _warning_state = test_support::WarningStateGuard::new();
        let callback_reentered = Arc::new(AtomicBool::new(false));
        let callback_reentered_for_handler = Arc::clone(&callback_reentered);
        let replacement_calls = Arc::new(AtomicUsize::new(0));
        let replacement_calls_for_handler = Arc::clone(&replacement_calls);
        let replacement: WarningHandler = Arc::new(move |warning| {
            // Count only this test's targeted follow-up warning. Unrelated
            // warning traffic may use the replacement handler concurrently.
            if warning.message == "handler-lock-regression-2" {
                replacement_calls_for_handler.fetch_add(1, Ordering::SeqCst);
            }
        });
        set_warning_filter(WarningFilter::Always);
        install_warning_handler(Arc::new(move |warning| {
            if warning.message != "handler-lock-regression" {
                return;
            }
            // Re-enter the process-global handler registry from the callback.
            // This is deterministic for this thread and proves the handler
            // mutex is not held across user callback execution; a try_lock()
            // probe could fail because an unrelated warning thread owns it.
            install_warning_handler(Arc::clone(&replacement));
            callback_reentered_for_handler.store(true, Ordering::SeqCst);
        }));

        warn_with_category("handler-lock-regression", "RuntimeWarning", 1_u8).unwrap();
        warn_with_category("handler-lock-regression-2", "RuntimeWarning", 1_u8).unwrap();

        assert!(callback_reentered.load(Ordering::SeqCst));
        assert_eq!(replacement_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn python_float_repr_matches_cpython_shortest_style_and_ties() {
        let tie_down = 2_f64.powi(50) + 0.25;
        let tie_up = 2_f64.powi(50) + 0.75;
        assert_eq!(python_float_repr(tie_down), "1125899906842624.2");
        assert_eq!(python_float_repr(tie_up), "1125899906842624.8");
        assert_eq!(python_float_repr(-tie_down), "-1125899906842624.2");
        assert_eq!(python_float_repr(-tie_up), "-1125899906842624.8");
        assert_eq!(python_float_repr(2_f64.powi(-24)), "5.960464477539063e-08");
        assert_eq!(
            python_float_repr(-2_f64.powi(-24)),
            "-5.960464477539063e-08"
        );
        assert_eq!(python_float_repr(2_f64.powi(-25)), "2.9802322387695312e-08");
        assert_eq!(python_float_repr(1e-4), "0.0001");
        assert_eq!(python_float_repr(1e-5), "1e-05");
        assert_eq!(python_float_repr(1e15), "1000000000000000.0");
        assert_eq!(python_float_repr(1e16), "1e+16");
    }

    #[test]
    fn python_float_repr_handles_special_binary64_values() {
        assert_eq!(python_float_repr(0.0), "0.0");
        assert_eq!(python_float_repr(-0.0), "-0.0");
        assert_eq!(python_float_repr(f64::from_bits(1)), "5e-324");
        assert_eq!(python_float_repr(f64::MAX), "1.7976931348623157e+308");
        assert_eq!(python_float_repr(f64::NAN), "nan");
        assert_eq!(python_float_repr(f64::INFINITY), "inf");
        assert_eq!(python_float_repr(f64::NEG_INFINITY), "-inf");
    }
}
