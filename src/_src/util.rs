//! Small, allocation-oriented sequence helpers from `jax._src.util`.
//!
//! The upstream helpers operate on Python sequences and Python's arbitrary
//! precision `int`.  The Rust equivalents therefore use [`PyIndex`] and
//! [`num_bigint::BigInt`] for positions instead of narrowing positions to
//! `usize` at the API boundary.  Values are cloned from borrowed slices; this
//! is the closest safe equivalent to constructing a new Python list while
//! retaining Rust's static element types.

use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::error::Error;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use indexmap::IndexMap;
use num_bigint::Sign;
use num_bigint::{BigInt, BigUint};

use super::config::{NativeConfigProvider, State};
use super::core::{
    CoreIrValue, ShapeDimensionInput, ShapeIndexError, SourceError, SourceErrorClass, dataclass,
};
use super::custom_api_util::{ClassIdentity, ClassToken};

pub use jax_macros::{immutable, property};

/// The source Either dataclass used to retain a value on either side of a
/// filter operation.
///
/// Python stores an arbitrary object in val; Rust keeps that value typed and
/// borrows it from the immutable container. This preserves the source
/// object's identity without invoking a user Clone implementation.
#[dataclass(frozen, init = preserve, eq = preserve, hash = preserve, repr = preserve)]
#[derive(Clone, Eq, Hash, PartialEq)]
pub struct Either<T> {
    is_right: bool,
    val: T,
}

impl<T> Either<T> {
    /// Construct an Either with the source field order (is_right, val).
    pub fn new(is_right: bool, val: T) -> Self {
        Self { is_right, val }
    }

    /// Construct a left value.
    pub fn left(value: T) -> Self {
        Self::new(false, value)
    }

    /// Construct a right value.
    pub fn right(value: T) -> Self {
        Self::new(true, value)
    }

    /// Return the source is_right field.
    pub const fn is_right(&self) -> bool {
        self.is_right
    }

    /// Return the source is_left property.
    pub const fn is_left(&self) -> bool {
        !self.is_right
    }

    /// Borrow the immutable source value.
    pub const fn val(&self) -> &T {
        &self.val
    }

    /// Borrow the left value, or return a blank source assertion failure.
    pub fn from_left(&self) -> Result<&T, SourceError> {
        if self.is_left() {
            Ok(&self.val)
        } else {
            Err(SourceError::new(SourceErrorClass::AssertionError, ""))
        }
    }

    /// Borrow the right value, or return a blank source assertion failure.
    pub fn from_right(&self) -> Result<&T, SourceError> {
        if self.is_right {
            Ok(&self.val)
        } else {
            Err(SourceError::new(SourceErrorClass::AssertionError, ""))
        }
    }
}

impl<T: fmt::Display> Either<T> {
    /// Render the source custom Left(...)/Right(...) representation.
    pub fn repr(&self) -> String {
        let side = if self.is_right { "Right" } else { "Left" };
        format!("{side}({})", self.val)
    }
}

impl<T: fmt::Display> fmt::Debug for Either<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.repr())
    }
}

impl<T: fmt::Display> fmt::Display for Either<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.repr())
    }
}

/// Function form of Either::left.
pub fn either_left<T>(value: T) -> Either<T> {
    Either::left(value)
}

/// Function form of Either::right.
pub fn either_right<T>(value: T) -> Either<T> {
    Either::right(value)
}

/// Shared immutable protocol state for one source class identity.
#[derive(Clone)]
pub struct ImmutableClassDescriptor {
    token: ClassToken,
    installed: Arc<RwLock<bool>>,
}

static IMMUTABLE_CLASSES: OnceLock<Mutex<HashMap<ClassIdentity, Arc<RwLock<bool>>>>> =
    OnceLock::new();

fn immutable_class_state() -> &'static Mutex<HashMap<ClassIdentity, Arc<RwLock<bool>>>> {
    IMMUTABLE_CLASSES.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Get the canonical immutable descriptor for one source class identity.
pub fn immutable_class_descriptor(token: ClassToken) -> ImmutableClassDescriptor {
    let identity = token.descriptor().identity();
    let installed = {
        let mut classes = immutable_class_state()
            .lock()
            .expect("immutable class registry lock poisoned");
        classes
            .entry(identity)
            .or_insert_with(|| Arc::new(RwLock::new(false)))
            .clone()
    };
    ImmutableClassDescriptor { token, installed }
}

impl ImmutableClassDescriptor {
    /// Return the unchanged source class token represented by this descriptor.
    pub const fn class_token(&self) -> ClassToken {
        self.token
    }

    /// Return the stable class identity used by all descriptor aliases.
    pub const fn identity(&self) -> ClassIdentity {
        self.token.descriptor().identity()
    }

    /// Return whether the immutable protocol has been installed.
    pub fn is_installed(&self) -> bool {
        *self
            .installed
            .read()
            .expect("immutable class state lock poisoned")
    }

    fn require_installed(&self) -> Result<(), SourceError> {
        if self.is_installed() {
            Ok(())
        } else {
            Err(SourceError::new(
                SourceErrorClass::RuntimeError,
                "immutable protocol is not installed",
            ))
        }
    }

    /// Dispatch source deepcopy while preserving the actual instance handle.
    pub fn deepcopy<T, M: ?Sized>(&self, value: &Arc<T>, _memo: &M) -> Result<Arc<T>, SourceError> {
        self.require_installed()?;
        Ok(immutable_deepcopy(value))
    }

    /// Dispatch source state extraction.
    pub fn getstate<T>(&self, value: &T) -> Result<Option<CoreIrValue>, SourceError> {
        self.require_installed()?;
        Ok(immutable_getstate(value))
    }

    /// Dispatch source state restoration without mutating the instance.
    pub fn setstate<T, S>(&self, value: &T, state: S) -> Result<(), SourceError> {
        self.require_installed()?;
        immutable_setstate(value, state);
        Ok(())
    }

    /// Dispatch source attribute assignment rejection.
    pub fn setattr<T, V>(&self, _value: &T, name: &str, _new_value: V) -> Result<(), SourceError> {
        self.require_installed()?;
        immutable_setattr(name)
    }

    /// Dispatch source attribute deletion rejection.
    pub fn delattr<T>(&self, _value: &T, name: &str) -> Result<(), SourceError> {
        self.require_installed()?;
        immutable_delattr(name)
    }
}

/// Function form of the source immutable decorator.
pub fn immutable(descriptor: ImmutableClassDescriptor) -> ImmutableClassDescriptor {
    let old = {
        let mut installed = descriptor
            .installed
            .write()
            .expect("immutable class state lock poisoned");
        std::mem::replace(&mut *installed, true)
    };
    let _ = old;
    descriptor
}

/// Return the same identity-bearing object for an immutable deep copy.
pub fn immutable_deepcopy<T>(value: &Arc<T>) -> Arc<T> {
    Arc::clone(value)
}

/// Return the source immutable pickle state.
pub fn immutable_getstate<T>(_value: &T) -> Option<CoreIrValue> {
    None
}

/// Ignore the supplied source pickle state.
pub fn immutable_setstate<T, S>(_value: &T, state: S) {
    drop(state);
}

/// Reject source attribute assignment with Python-compatible field spelling.
pub fn immutable_setattr(name: &str) -> Result<(), SourceError> {
    Err(SourceError::new(
        SourceErrorClass::AttributeError,
        format!(
            "cannot assign to field {}",
            super::deprecations::python_repr(name)
        ),
    ))
}

/// Reject source attribute deletion with Python-compatible field spelling.
pub fn immutable_delattr(name: &str) -> Result<(), SourceError> {
    Err(SourceError::new(
        SourceErrorClass::AttributeError,
        format!(
            "cannot delete field {}",
            super::deprecations::python_repr(name)
        ),
    ))
}

/// Callback used by the source test-event hook.
///
/// The callback receives typed shared values instead of arbitrary Python
/// objects. Its successful return value is deliberately discarded by
/// test_event_with_args, matching the source helper.
pub type TestEventListener =
    Arc<dyn Fn(&str, &[CoreIrValue]) -> Result<CoreIrValue, SourceError> + Send + Sync + 'static>;

static TEST_EVENT_LISTENER: OnceLock<Mutex<Option<TestEventListener>>> = OnceLock::new();

fn test_event_listener_slot() -> &'static Mutex<Option<TestEventListener>> {
    TEST_EVENT_LISTENER.get_or_init(|| Mutex::new(None))
}

/// Replace the optional source test-event listener.
///
/// The previous callback is dropped after the lock is released so a callback
/// destructor can safely replace the listener.
pub fn set_test_event_listener(listener: Option<TestEventListener>) {
    let old = {
        let mut current = test_event_listener_slot()
            .lock()
            .expect("test event listener lock poisoned");
        std::mem::replace(&mut *current, listener)
    };
    drop(old);
}

/// Return the current listener handle, if one is registered.
pub fn get_test_event_listener() -> Option<TestEventListener> {
    test_event_listener_slot()
        .lock()
        .expect("test event listener lock poisoned")
        .clone()
}

/// Emit a source test event without positional arguments.
pub fn test_event(name: impl Into<String>) -> Result<(), SourceError> {
    test_event_with_args(name, std::iter::empty())
}

/// Emit a source test event with ordered typed positional arguments.
pub fn test_event_with_args(
    name: impl Into<String>,
    args: impl IntoIterator<Item = CoreIrValue>,
) -> Result<(), SourceError> {
    let Some(listener) = get_test_event_listener() else {
        return Ok(());
    };
    let name = name.into();
    let args: Vec<_> = args.into_iter().collect();
    listener(&name, &args).map(|_| ())
}

/// The source-level failure category raised by a sequence helper.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum UtilErrorClass {
    /// A source `assert` failed.
    AssertionError,
    /// A Python sequence index was outside the valid range.
    IndexError,
    /// A source iterator was exhausted while a value was required.
    StopIteration,
    /// A division by zero was requested.
    ZeroDivisionError,
}

/// The integer/float input family accepted by [`pprint_bytes`].
#[derive(Clone, Debug)]
pub enum PprintBytesInput {
    Integer(BigInt),
    Float(f64),
}

impl From<BigInt> for PprintBytesInput {
    fn from(value: BigInt) -> Self {
        Self::Integer(value)
    }
}

impl From<f64> for PprintBytesInput {
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

impl From<bool> for PprintBytesInput {
    fn from(value: bool) -> Self {
        Self::Integer(BigInt::from(u8::from(value)))
    }
}

macro_rules! impl_pprint_bytes_integer {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl From<$ty> for PprintBytesInput {
                fn from(value: $ty) -> Self {
                    Self::Integer(BigInt::from(value))
                }
            }
        )+
    };
}

impl_pprint_bytes_integer!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

/// Compatibility aliases for the shared source error family.
pub type PprintBytesError = SourceError;
pub type PprintBytesErrorClass = SourceErrorClass;

const PPRINT_BYTES_PREFIXES: [&str; 5] = ["", "K", "M", "G", "T"];
const PPRINT_BYTES_INTEGER_DIVISION_OVERFLOW: &str =
    "integer division result too large for a float";

/// Render a byte count using the pinned source's logarithmic SI prefixes.
///
/// The logarithm and true-division stages intentionally remain floating-point
/// operations. In particular, negative exponents use Python tuple indexing
/// (including its negative-index behavior) rather than a threshold table.
pub fn pprint_bytes<N>(num_bytes: N) -> Result<String, PprintBytesError>
where
    N: Into<PprintBytesInput>,
{
    let num_bytes = num_bytes.into();
    match &num_bytes {
        PprintBytesInput::Integer(value) if value <= &BigInt::from(0_u8) => {
            return Ok("0.00B".to_owned());
        }
        PprintBytesInput::Float(value) if *value <= 0.0 => return Ok("0.00B".to_owned()),
        _ => {}
    }

    let exponent = match &num_bytes {
        PprintBytesInput::Integer(value) => bigint_log_base_1000(value).floor() as i32,
        PprintBytesInput::Float(value) => {
            if value.is_nan() {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    "cannot convert float NaN to integer",
                ));
            }
            if value.is_infinite() {
                return Err(SourceError::new(
                    SourceErrorClass::OverflowError,
                    "cannot convert float infinity to integer",
                ));
            }
            (value.ln() / 1000.0_f64.ln()).floor() as i32
        }
    }
    .min(PPRINT_BYTES_PREFIXES.len() as i32 - 1);

    let scaled_value = match num_bytes {
        PprintBytesInput::Integer(value) => bigint_true_divide(&value, exponent)?,
        PprintBytesInput::Float(value) => {
            let denominator = 1000.0_f64.powi(exponent);
            if denominator == 0.0 {
                return Err(SourceError::new(
                    SourceErrorClass::ZeroDivisionError,
                    "float division by zero",
                ));
            }
            value / denominator
        }
    };

    let prefix_index = if exponent < 0 {
        PPRINT_BYTES_PREFIXES.len() as i32 + exponent
    } else {
        exponent
    };
    let Some(prefix) = PPRINT_BYTES_PREFIXES.get(prefix_index as usize) else {
        return Err(SourceError::new(
            SourceErrorClass::IndexError,
            "tuple index out of range",
        ));
    };
    Ok(format!("{scaled_value:.2}{prefix}B"))
}

fn bigint_log_base_1000(value: &BigInt) -> f64 {
    let (_, bytes) = value.to_bytes_be();
    let magnitude = BigUint::from_bytes_be(&bytes);
    if let Some(value) = bigint_to_f64_checked(value) {
        return value.ln() / 1000.0_f64.ln();
    }

    // CPython's integer conversion falls back to a frexp-style calculation
    // only when the integer cannot be represented as a finite double.  Keep
    // the mantissa in [0.5, 1) and add the exponent term separately; using a
    // fused multiply-add here changes the boundary rounding of floor().
    let (mantissa, exponent) = bigint_frexp_parts(&magnitude);
    (mantissa.ln() + (exponent as f64) * 2.0_f64.ln()) / 1000.0_f64.ln()
}

fn bigint_frexp_parts(magnitude: &BigUint) -> (f64, u64) {
    let bits = magnitude.bits();
    if bits <= 53 {
        return (
            biguint_to_u64(magnitude) as f64 / 2.0_f64.powi(bits as i32),
            bits,
        );
    }

    let shift = bits - 53;
    let mut top = magnitude >> shift;
    let remainder = magnitude - (&top << shift);
    let half = BigUint::from(1_u8) << (shift - 1);
    if remainder > half
        || (remainder == half && (&top & BigUint::from(1_u8)) != BigUint::from(0_u8))
    {
        top += BigUint::from(1_u8);
    }
    let exponent = if top == (BigUint::from(1_u8) << 53) {
        top >>= 1;
        bits + 1
    } else {
        bits
    };
    (biguint_to_u64(&top) as f64 / 2.0_f64.powi(53), exponent)
}

fn bigint_true_divide(value: &BigInt, exponent: i32) -> Result<f64, PprintBytesError> {
    let denominator = BigInt::from(1000_u32).pow(exponent as u32);
    let (sign, bytes) = value.to_bytes_be();
    let numerator = BigUint::from_bytes_be(&bytes);
    let denominator = denominator.magnitude().clone();
    let result = rational_to_f64(&numerator, &denominator);
    match (sign, result) {
        (_, Some(value)) if value.is_finite() => Ok(value),
        _ => Err(SourceError::new(
            SourceErrorClass::OverflowError,
            PPRINT_BYTES_INTEGER_DIVISION_OVERFLOW,
        )),
    }
}

fn bigint_to_f64_checked(value: &BigInt) -> Option<f64> {
    let (sign, bytes) = value.to_bytes_be();
    let magnitude = BigUint::from_bytes_be(&bytes);
    let value = rational_to_f64(&magnitude, &BigUint::from(1_u8))?;
    Some(if sign == Sign::Minus { -value } else { value })
}

/// Convert a positive exact rational to the nearest IEEE-754 binary64 value.
///
/// This is deliberately a single rational rounding step.  Converting the
/// integer quotient and then adding a separately rounded remainder can lose a
/// half-ulp at the 53-bit boundary, which differs from Python's true division.
/// The current caller supplies a selected SI denominator and therefore reaches
/// only normal finite results or the overflow boundary; this helper is not a
/// general subnormal-rational conversion API.
fn rational_to_f64(numerator: &BigUint, denominator: &BigUint) -> Option<f64> {
    if numerator == &BigUint::from(0_u8) {
        return Some(0.0);
    }

    let numerator_bits = numerator.bits() as i64;
    let denominator_bits = denominator.bits() as i64;
    let mut exponent = numerator_bits - denominator_bits;
    let threshold = if exponent >= 0 {
        denominator << (exponent as usize)
    } else {
        numerator << ((-exponent) as usize)
    };
    let at_threshold = if exponent >= 0 {
        numerator >= &threshold
    } else {
        threshold >= *denominator
    };
    if !at_threshold {
        exponent -= 1;
    }

    let shift = 52_i64 - exponent;
    let (quotient, remainder, rounding_denominator) = if shift >= 0 {
        let shifted = numerator << (shift as usize);
        let quotient = &shifted / denominator;
        let remainder = &shifted % denominator;
        (quotient, remainder, denominator.clone())
    } else {
        let shifted_denominator = denominator << ((-shift) as usize);
        let quotient = numerator / &shifted_denominator;
        let remainder = numerator % &shifted_denominator;
        (quotient, remainder, shifted_denominator)
    };

    let twice_remainder = &remainder << 1usize;
    let round_up = twice_remainder > rounding_denominator
        || (twice_remainder == rounding_denominator
            && (&quotient & BigUint::from(1_u8)) != BigUint::from(0_u8));
    let mut significand = quotient;
    if round_up {
        significand += BigUint::from(1_u8);
    }
    if significand == (BigUint::from(1_u8) << 53usize) {
        significand >>= 1usize;
        exponent += 1;
    }

    if !(-1022..=1023).contains(&exponent) {
        return None;
    }
    let significand = biguint_to_u64(&significand);
    let bits = ((exponent + 1023) as u64) << 52 | (significand - (1_u64 << 52));
    Some(f64::from_bits(bits))
}

fn biguint_to_u64(value: &BigUint) -> u64 {
    value
        .to_bytes_be()
        .into_iter()
        .fold(0_u64, |accumulator, byte| {
            (accumulator << 8) | u64::from(byte)
        })
}

/// A bounded sequence-helper error retaining its Python-like class.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UtilError {
    class: UtilErrorClass,
    message: String,
}

/// The source descriptor kind retained by a typed property declaration.
///
/// `Cached` records only the source decorator classification.  It does not
/// provide storage or invalidation; those source semantics remain an active
/// implementation boundary.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum PropertyKind {
    ReadOnly,
    Cached,
}

/// Stable declaration metadata for a property getter.
///
/// The declaration string is a source-span family key.  It is deliberately
/// independent of a Rust type name so generic monomorphizations of one
/// declaration retain one semantic identity.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct PropertyGetterIdentity {
    declaration: &'static str,
    name: &'static str,
}

impl PropertyGetterIdentity {
    pub const fn new(declaration: &'static str, name: &'static str) -> Self {
        Self { declaration, name }
    }

    pub const fn declaration(&self) -> &'static str {
        self.declaration
    }

    pub const fn name(&self) -> &'static str {
        self.name
    }
}

/// A typed, read-only source descriptor retaining the original getter value.
///
/// `Getter` is intentionally a concrete function item/pointer type selected
/// by the attribute expansion.  No erased callback, allocation, or registry
/// is involved.  The descriptor constructor never invokes `getter`.
#[derive(Clone, Copy)]
pub struct PropertyDescriptor<Owner, Getter> {
    identity: PropertyGetterIdentity,
    kind: PropertyKind,
    getter: Option<Getter>,
    _owner: PhantomData<fn(&Owner)>,
}

impl<Owner, Getter> fmt::Debug for PropertyDescriptor<Owner, Getter> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PropertyDescriptor")
            .field("identity", &self.identity)
            .field("kind", &self.kind)
            .finish()
    }
}

impl<Owner, Getter> PartialEq for PropertyDescriptor<Owner, Getter> {
    fn eq(&self, other: &Self) -> bool {
        self.identity == other.identity
    }
}

impl<Owner, Getter> Eq for PropertyDescriptor<Owner, Getter> {}

impl<Owner, Getter> Hash for PropertyDescriptor<Owner, Getter> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.identity.hash(state);
    }
}

impl<Owner, Getter> PropertyDescriptor<Owner, Getter> {
    pub const fn read_only(declaration: &'static str, name: &'static str, getter: Getter) -> Self {
        Self::from_optional_getter(declaration, name, Some(getter))
    }

    pub const fn cached(declaration: &'static str, name: &'static str, getter: Getter) -> Self {
        Self {
            identity: PropertyGetterIdentity::new(declaration, name),
            kind: PropertyKind::Cached,
            getter: Some(getter),
            _owner: PhantomData,
        }
    }

    /// Construct descriptor metadata with an optional typed getter.
    ///
    /// A missing getter is intentionally retained until [`_original_func`]
    /// performs the source-shaped unwrap.
    pub const fn from_optional_getter(
        declaration: &'static str,
        name: &'static str,
        getter: Option<Getter>,
    ) -> Self {
        Self {
            identity: PropertyGetterIdentity::new(declaration, name),
            kind: PropertyKind::ReadOnly,
            getter,
            _owner: PhantomData,
        }
    }

    pub const fn identity(&self) -> PropertyGetterIdentity {
        self.identity
    }

    pub const fn kind(&self) -> PropertyKind {
        self.kind
    }

    /// Borrow the actual typed getter value stored by this descriptor.
    pub const fn getter(&self) -> Option<&Getter> {
        self.getter.as_ref()
    }

    /// Adapt this descriptor to the source `_original_func` carrier.
    pub const fn as_callable(&self) -> PropertyCallable<'_, Getter> {
        match self.kind {
            PropertyKind::ReadOnly => PropertyCallable::Property {
                fget: self.getter.as_ref(),
            },
            PropertyKind::Cached => PropertyCallable::CachedProperty {
                func: self
                    .getter
                    .as_ref()
                    .expect("cached descriptors always retain a getter"),
            },
        }
    }
}

/// Typed source-shaped callable input accepted by [`_original_func`].
///
/// The variants hold references to the actual callable values.  A missing
/// property getter is represented explicitly so construction can succeed and
/// the source assertion is raised only when unwrapping is requested.
pub enum PropertyCallable<'a, F: ?Sized> {
    Function(&'a F),
    Property { fget: Option<&'a F> },
    CachedProperty { func: &'a F },
}

/// Return the original callable represented by a source function/property.
pub fn _original_func<'a, F: ?Sized>(
    callable: PropertyCallable<'a, F>,
) -> Result<&'a F, SourceError> {
    match callable {
        PropertyCallable::Function(function)
        | PropertyCallable::CachedProperty { func: function }
        | PropertyCallable::Property {
            fget: Some(function),
        } => Ok(function),
        PropertyCallable::Property { fget: None } => Err(SourceError::new(
            super::core::SourceErrorClass::AssertionError,
            "",
        )),
    }
}

impl UtilError {
    fn assertion() -> Self {
        Self {
            class: UtilErrorClass::AssertionError,
            message: String::new(),
        }
    }

    fn index() -> Self {
        Self {
            class: UtilErrorClass::IndexError,
            message: "list index out of range".to_owned(),
        }
    }

    fn index_overflow() -> Self {
        Self {
            class: UtilErrorClass::IndexError,
            message: "cannot fit 'int' into an index-sized integer".to_owned(),
        }
    }

    fn assignment_index() -> Self {
        Self {
            class: UtilErrorClass::IndexError,
            message: "list assignment index out of range".to_owned(),
        }
    }

    fn stop_iteration() -> Self {
        Self {
            class: UtilErrorClass::StopIteration,
            message: String::new(),
        }
    }

    fn zero_division() -> Self {
        Self {
            class: UtilErrorClass::ZeroDivisionError,
            message: "integer division or modulo by zero".to_owned(),
        }
    }

    fn tuple_assertion(index: &str, len: usize) -> Self {
        Self {
            class: UtilErrorClass::AssertionError,
            message: format!("({index}, {len})"),
        }
    }

    /// Return the source-level class of this failure.
    pub const fn class(&self) -> UtilErrorClass {
        self.class
    }

    /// Return the source-style diagnostic text.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for UtilError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for UtilError {}

/// An exact, arbitrary-precision index accepted by the sequence helpers.
///
/// Primitive integer implementations are provided for Rust ergonomics.  They
/// convert exactly to [`BigInt`], so a large or negative `BigInt` is never
/// silently truncated before Python's index/slice rules are applied.
pub trait PyIndex {
    /// Convert this index without narrowing.
    fn to_bigint(&self) -> BigInt;

    /// Render the source index for diagnostics. Python bools retain `True`/
    /// `False` rather than being rendered as their integer spellings.
    fn source_repr(&self) -> String {
        self.to_bigint().to_string()
    }
}

impl PyIndex for BigInt {
    fn to_bigint(&self) -> BigInt {
        self.clone()
    }
}

macro_rules! impl_py_index {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl PyIndex for $ty {
                fn to_bigint(&self) -> BigInt {
                    BigInt::from(*self)
                }
            }
        )+
    };
}

impl_py_index!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

impl PyIndex for bool {
    fn to_bigint(&self) -> BigInt {
        BigInt::from(u8::from(*self))
    }

    fn source_repr(&self) -> String {
        (if *self { "True" } else { "False" }).to_owned()
    }
}

impl<T: PyIndex + ?Sized> PyIndex for &T {
    fn to_bigint(&self) -> BigInt {
        (**self).to_bigint()
    }

    fn source_repr(&self) -> String {
        (**self).source_repr()
    }
}

/// The fallible source `operator.index` protocol used by axis helpers.
///
/// This remains separate from [`PyIndex`], whose infallible conversion is the
/// established contract for the sequence helpers below.  A source indexer may
/// fail with a tracer, provider, or custom protocol error, so axis conversion
/// must retain the project's [`SourceError`] rather than narrowing to a
/// `BigInt` unconditionally.
pub trait IndexProtocol {
    fn source_index(&self) -> Result<BigInt, SourceError>;
}

macro_rules! impl_index_protocol_via_py_index {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl IndexProtocol for $ty {
                fn source_index(&self) -> Result<BigInt, SourceError> {
                    Ok(self.to_bigint())
                }
            }
        )+
    };
}

impl_index_protocol_via_py_index!(
    BigInt, bool, i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

impl<T: IndexProtocol + ?Sized> IndexProtocol for &T {
    fn source_index(&self) -> Result<BigInt, SourceError> {
        (**self).source_index()
    }
}

impl<T: IndexProtocol + ?Sized> IndexProtocol for Box<T> {
    fn source_index(&self) -> Result<BigInt, SourceError> {
        (**self).source_index()
    }
}

/// Explicit adapter for a value already participating in the core shape
/// protocol.  Axis callers use only its fallible source-index operation; they
/// do not need to implement symbolic-dimension or array behavior.
pub struct ShapeDimensionIndex<'a> {
    value: &'a dyn ShapeDimensionInput,
}

impl<'a> ShapeDimensionIndex<'a> {
    pub fn new(value: &'a dyn ShapeDimensionInput) -> Self {
        Self { value }
    }
}

impl IndexProtocol for ShapeDimensionIndex<'_> {
    fn source_index(&self) -> Result<BigInt, SourceError> {
        match self.value.source_index() {
            Ok(value) => Ok(value),
            Err(ShapeIndexError::TypeError(error) | ShapeIndexError::NonTypeError(error)) => {
                Err(error)
            }
        }
    }
}

/// Axis-specific failures preserve source protocol errors and distinguish
/// source `ValueError`, `OverflowError`, and allocation `MemoryError` paths.
#[derive(Debug)]
pub enum AxisError {
    Source(SourceError),
    ValueError { message: String },
    OverflowError { message: String },
    MemoryError { message: String },
}

impl AxisError {
    fn value_error(message: impl Into<String>) -> Self {
        Self::ValueError {
            message: message.into(),
        }
    }

    fn overflow_error(message: impl Into<String>) -> Self {
        Self::OverflowError {
            message: message.into(),
        }
    }

    fn memory_error(message: impl Into<String>) -> Self {
        Self::MemoryError {
            message: message.into(),
        }
    }

    /// Return the source protocol class when this is a propagated protocol
    /// error.  Validation/allocation variants intentionally return `None`.
    pub fn source_class(&self) -> Option<super::core::SourceErrorClass> {
        match self {
            Self::Source(error) => Some(error.class),
            Self::ValueError { .. } | Self::OverflowError { .. } | Self::MemoryError { .. } => None,
        }
    }

    pub fn message(&self) -> &str {
        match self {
            Self::Source(error) => &error.message,
            Self::ValueError { message }
            | Self::OverflowError { message }
            | Self::MemoryError { message } => message,
        }
    }
}

impl fmt::Display for AxisError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.message())
    }
}

impl Error for AxisError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Source(error) => Some(error),
            Self::ValueError { .. } | Self::OverflowError { .. } | Self::MemoryError { .. } => None,
        }
    }
}

/// A source `Sequence` adapter.  Implementations visit items in encounter
/// order and may return a source/provider error while obtaining an item.
pub trait AxisSequence {
    fn visit_indices(
        &self,
        visit: &mut dyn FnMut(&dyn IndexProtocol) -> Result<(), AxisError>,
    ) -> Result<(), AxisError>;
}

impl<I: IndexProtocol> AxisSequence for [I] {
    fn visit_indices(
        &self,
        visit: &mut dyn FnMut(&dyn IndexProtocol) -> Result<(), AxisError>,
    ) -> Result<(), AxisError> {
        for item in self {
            visit(item)?;
        }
        Ok(())
    }
}

impl<I: IndexProtocol> AxisSequence for Vec<I> {
    fn visit_indices(
        &self,
        visit: &mut dyn FnMut(&dyn IndexProtocol) -> Result<(), AxisError>,
    ) -> Result<(), AxisError> {
        self.as_slice().visit_indices(visit)
    }
}

impl<I: IndexProtocol, const N: usize> AxisSequence for [I; N] {
    fn visit_indices(
        &self,
        visit: &mut dyn FnMut(&dyn IndexProtocol) -> Result<(), AxisError>,
    ) -> Result<(), AxisError> {
        self.as_slice().visit_indices(visit)
    }
}

/// Explicitly distinguish the three source branches of
/// `canonicalize_axis_tuple`.
pub enum AxisInput<'a> {
    None,
    Scalar(&'a dyn IndexProtocol),
    Sequence(&'a dyn AxisSequence),
}

impl<'a> AxisInput<'a> {
    pub fn scalar(value: &'a dyn IndexProtocol) -> Self {
        Self::Scalar(value)
    }

    pub fn sequence(value: &'a dyn AxisSequence) -> Self {
        Self::Sequence(value)
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub enum MoveAxisSequenceKind {
    List,
    Tuple,
}

/// Inputs presented to the required source equality provider.  Equality is
/// intentionally independent from `operator.index` and sequence iteration;
/// providers may short-circuit, fail, or distinguish list and tuple kinds.
#[derive(Clone, Copy)]
pub enum MoveAxisEqualityInput<'a> {
    Scalar(&'a dyn IndexProtocol),
    Sequence {
        values: &'a dyn AxisSequence,
        kind: MoveAxisSequenceKind,
    },
}

pub trait MoveAxisEquality {
    fn equal(
        &self,
        left: MoveAxisEqualityInput<'_>,
        right: MoveAxisEqualityInput<'_>,
    ) -> Result<bool, SourceError>;
}

/// The scalar/sequence axis forms accepted by [`moveaxis`].
#[derive(Clone, Copy)]
pub enum MoveAxisInput<'a> {
    Scalar {
        value: &'a dyn IndexProtocol,
        equality: &'a dyn MoveAxisEquality,
    },
    Sequence {
        values: &'a dyn AxisSequence,
        kind: MoveAxisSequenceKind,
        equality: &'a dyn MoveAxisEquality,
    },
}

impl<'a> MoveAxisInput<'a> {
    pub fn scalar(value: &'a dyn IndexProtocol, equality: &'a dyn MoveAxisEquality) -> Self {
        Self::Scalar { value, equality }
    }

    pub fn scalar_with_equality(
        value: &'a dyn IndexProtocol,
        equality: &'a dyn MoveAxisEquality,
    ) -> Self {
        Self::scalar(value, equality)
    }

    pub fn sequence(value: &'a dyn AxisSequence, equality: &'a dyn MoveAxisEquality) -> Self {
        Self::Sequence {
            values: value,
            kind: MoveAxisSequenceKind::List,
            equality,
        }
    }

    pub fn tuple(value: &'a dyn AxisSequence, equality: &'a dyn MoveAxisEquality) -> Self {
        Self::Sequence {
            values: value,
            kind: MoveAxisSequenceKind::Tuple,
            equality,
        }
    }

    pub fn sequence_with_equality(
        value: &'a dyn AxisSequence,
        equality: &'a dyn MoveAxisEquality,
    ) -> Self {
        Self::sequence(value, equality)
    }

    pub fn tuple_with_equality(
        value: &'a dyn AxisSequence,
        equality: &'a dyn MoveAxisEquality,
    ) -> Self {
        Self::tuple(value, equality)
    }

    fn source_equal(self, other: Self) -> Result<bool, SourceError> {
        let (left_equality, left_input) = match self {
            Self::Scalar { value, equality } => (equality, MoveAxisEqualityInput::Scalar(value)),
            Self::Sequence {
                values,
                kind,
                equality,
            } => (equality, MoveAxisEqualityInput::Sequence { values, kind }),
        };
        let (_right_equality, right_input) = match other {
            Self::Scalar { value, equality } => (equality, MoveAxisEqualityInput::Scalar(value)),
            Self::Sequence {
                values,
                kind,
                equality,
            } => (equality, MoveAxisEqualityInput::Sequence { values, kind }),
        };
        left_equality.equal(left_input, right_input)
    }
}

/// Array/provider seam required by the source `x.ndim`, `np.ndim(x)`, and
/// `x.transpose(perm)` operations.  `source_numpy_ndim` is intentionally
/// separate: NumPy first reads `a.ndim` and falls back to array conversion on
/// `AttributeError`, while the source helper's `x.ndim` reads are performed
/// once per axis during canonicalization.
pub trait MoveAxisArray: Sized {
    fn source_ndim(&self) -> Result<BigInt, SourceError>;
    fn source_numpy_ndim(&self) -> Result<BigInt, SourceError>;
    fn source_transpose(self, permutation: &[BigInt]) -> Result<Self, SourceError>;
}

fn axis_error_to_source(error: AxisError) -> SourceError {
    match error {
        AxisError::Source(error) => error,
        AxisError::ValueError { message } => {
            SourceError::new(SourceErrorClass::ValueError, message)
        }
        AxisError::OverflowError { message } => {
            SourceError::new(SourceErrorClass::OverflowError, message)
        }
        AxisError::MemoryError { message } => {
            SourceError::new(SourceErrorClass::MemoryError, message)
        }
    }
}

fn canonicalize_moveaxis_values<A>(
    x: &A,
    input: MoveAxisInput<'_>,
) -> Result<Vec<BigInt>, SourceError>
where
    A: MoveAxisArray,
{
    match input {
        MoveAxisInput::Scalar { value, .. } => {
            let ndim = x.source_ndim()?;
            canonicalize_axis(value, &ndim)
                .map(|axis| vec![axis])
                .map_err(axis_error_to_source)
        }
        MoveAxisInput::Sequence { values, .. } => {
            let mut axes = Vec::new();
            values
                .visit_indices(&mut |value| {
                    let ndim = x.source_ndim().map_err(AxisError::Source)?;
                    axes.push(canonicalize_axis(value, &ndim)?);
                    Ok(())
                })
                .map_err(axis_error_to_source)?;
            Ok(axes)
        }
    }
}

/// Move source axes without imposing validation absent from the Python
/// helper.  In particular, `zip(dst, src)` truncates to the shorter input and
/// duplicate axes are left for the transpose provider to diagnose.
pub fn moveaxis<A>(x: A, src: MoveAxisInput<'_>, dst: MoveAxisInput<'_>) -> Result<A, SourceError>
where
    A: MoveAxisArray,
{
    if src.source_equal(dst)? {
        return Ok(x);
    }

    let src = canonicalize_moveaxis_values(&x, src)?;
    let dst = canonicalize_moveaxis_values(&x, dst)?;
    let ndim = x.source_numpy_ndim()?;
    let mut permutation = Vec::new();
    // Python's `range(ndim)` is empty for a negative ndim.  Keep the rank
    // arbitrary-precision until the provider boundary instead of inventing
    // a host-index overflow diagnostic.
    if ndim.sign() != Sign::Minus {
        let mut axis = BigInt::from(0);
        while axis < ndim {
            if !src.contains(&axis) {
                permutation.push(axis.clone());
            }
            axis += 1;
        }
    }
    // `sorted(zip(dst, src))` compares the complete pairs, so equal
    // destinations are ordered by their source axes too.
    let mut moved = dst.into_iter().zip(src).collect::<Vec<_>>();
    moved.sort();
    for (destination, source) in moved {
        let insertion = if destination.sign() == Sign::Minus {
            permutation.len()
        } else {
            match usize::try_from(&destination) {
                Ok(index) => index.min(permutation.len()),
                Err(_) => permutation.len(),
            }
        };
        permutation.insert(insertion, source);
    }
    x.source_transpose(&permutation)
}

/// Format a canonical axis tuple using Python's tuple spelling.
fn axis_tuple_repr(axes: &[BigInt]) -> String {
    match axes {
        [] => "()".to_owned(),
        [axis] => format!("({},)", axis),
        _ => format!(
            "({})",
            axes.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Wrap a transformed name using the source's exact formatting operation.
pub fn wrap_name(transform_name: &str, name: &str) -> String {
    format!("{transform_name}({name})")
}

/// A fallible metadata/partial provider for source callable-name helpers.
///
/// Python's `getattr` can return any object, so metadata remains an owned
/// [`CoreIrValue`] rather than being silently converted to a string.  The
/// partial hook models `functools.partial.func`; providers return a borrow so
/// recursive name lookup does not clone or eagerly inspect the wrapped value.
pub trait CallableMetadataProvider {
    /// Look up one attribute with the source `getattr(..., None)` boundary.
    /// `AttributeError` is suppressed by the name helpers; every other error
    /// is propagated unchanged.
    fn callable_attribute(&self, name: &str) -> Result<Option<CoreIrValue>, SourceError>;

    /// Return the wrapped callable when this value represents a partial.
    fn partial_func(&self) -> Result<Option<&dyn CallableMetadataProvider>, SourceError> {
        Ok(None)
    }
}

/// Defaults used by the dynamic metadata reads performed by [`wraps`].
///
/// The provider owns the Python-object semantics for these defaults.  A
/// concrete provider must implement the source `getattr(...) or ""`
/// truthiness boundary for `Doc`; this adapter does not guess falsey values.
#[derive(Clone)]
pub enum WrapsAttributeDefault {
    Doc,
    EmptyDict,
    UnknownModule,
    Fallback(CoreIrValue),
}

/// Fallible seam for the dynamic operations used by `jax._src.util.wraps`.
///
/// Metadata mutation is deliberately expressed as operations rather than as a
/// generic Rust map.  Implementors can therefore retain source object
/// identity and partial mutations without cloning values under a lock.
pub trait CallableWrapsProvider: CallableMetadataProvider {
    /// Read an attribute with the source-specific default and truthiness rule.
    fn wraps_get_attribute(
        &self,
        name: &str,
        default: WrapsAttributeDefault,
    ) -> Result<CoreIrValue, SourceError>;

    /// Read a required callable attribute without applying a default.
    fn wraps_get_required_attribute(&self, name: &str) -> Result<CoreIrValue, SourceError>;

    /// Update `self.__dict__` from `wrapped.__dict__` in source order.
    fn wraps_update_dict(&self, wrapped: &dyn CallableMetadataProvider) -> Result<(), SourceError>;

    /// Write one callable metadata attribute, retaining provider-defined identity.
    fn wraps_set_attribute(&self, name: &str, value: CoreIrValue) -> Result<(), SourceError>;

    /// Format `namestr.format(fun=name)` using the source formatter.
    fn wraps_format_name(
        &self,
        template: &str,
        name: &CoreIrValue,
    ) -> Result<CoreIrValue, SourceError>;

    /// Format `docstr.format(fun=name, doc=doc, **kwargs)` using the source formatter.
    fn wraps_format_doc(
        &self,
        template: &str,
        name: &CoreIrValue,
        doc: &CoreIrValue,
        kwargs: &IndexMap<String, CoreIrValue>,
    ) -> Result<CoreIrValue, SourceError>;

    /// Assign the original callable object to `self.__wrapped__`.
    fn wraps_set_wrapped(&self, wrapped: &dyn CallableMetadataProvider) -> Result<(), SourceError>;
}

impl<T: CallableWrapsProvider + ?Sized> CallableWrapsProvider for &T {
    fn wraps_get_attribute(
        &self,
        name: &str,
        default: WrapsAttributeDefault,
    ) -> Result<CoreIrValue, SourceError> {
        (**self).wraps_get_attribute(name, default)
    }

    fn wraps_get_required_attribute(&self, name: &str) -> Result<CoreIrValue, SourceError> {
        (**self).wraps_get_required_attribute(name)
    }

    fn wraps_update_dict(&self, wrapped: &dyn CallableMetadataProvider) -> Result<(), SourceError> {
        (**self).wraps_update_dict(wrapped)
    }

    fn wraps_set_attribute(&self, name: &str, value: CoreIrValue) -> Result<(), SourceError> {
        (**self).wraps_set_attribute(name, value)
    }

    fn wraps_format_name(
        &self,
        template: &str,
        name: &CoreIrValue,
    ) -> Result<CoreIrValue, SourceError> {
        (**self).wraps_format_name(template, name)
    }

    fn wraps_format_doc(
        &self,
        template: &str,
        name: &CoreIrValue,
        doc: &CoreIrValue,
        kwargs: &IndexMap<String, CoreIrValue>,
    ) -> Result<CoreIrValue, SourceError> {
        (**self).wraps_format_doc(template, name, doc, kwargs)
    }

    fn wraps_set_wrapped(&self, wrapped: &dyn CallableMetadataProvider) -> Result<(), SourceError> {
        (**self).wraps_set_wrapped(wrapped)
    }
}

impl<T: CallableWrapsProvider + ?Sized> CallableWrapsProvider for Arc<T> {
    fn wraps_get_attribute(
        &self,
        name: &str,
        default: WrapsAttributeDefault,
    ) -> Result<CoreIrValue, SourceError> {
        (**self).wraps_get_attribute(name, default)
    }

    fn wraps_get_required_attribute(&self, name: &str) -> Result<CoreIrValue, SourceError> {
        (**self).wraps_get_required_attribute(name)
    }

    fn wraps_update_dict(&self, wrapped: &dyn CallableMetadataProvider) -> Result<(), SourceError> {
        (**self).wraps_update_dict(wrapped)
    }

    fn wraps_set_attribute(&self, name: &str, value: CoreIrValue) -> Result<(), SourceError> {
        (**self).wraps_set_attribute(name, value)
    }

    fn wraps_format_name(
        &self,
        template: &str,
        name: &CoreIrValue,
    ) -> Result<CoreIrValue, SourceError> {
        (**self).wraps_format_name(template, name)
    }

    fn wraps_format_doc(
        &self,
        template: &str,
        name: &CoreIrValue,
        doc: &CoreIrValue,
        kwargs: &IndexMap<String, CoreIrValue>,
    ) -> Result<CoreIrValue, SourceError> {
        (**self).wraps_format_doc(template, name, doc, kwargs)
    }

    fn wraps_set_wrapped(&self, wrapped: &dyn CallableMetadataProvider) -> Result<(), SourceError> {
        (**self).wraps_set_wrapped(wrapped)
    }
}

/// The source `wraps(wrapped, namestr, docstr, **kwargs)` decorator factory.
pub struct WrapsFactory<W: ?Sized> {
    wrapped: Arc<W>,
    namestr: Option<String>,
    docstr: Option<String>,
    kwargs: IndexMap<String, CoreIrValue>,
}

impl<W: ?Sized> Clone for WrapsFactory<W> {
    fn clone(&self) -> Self {
        Self {
            wrapped: Arc::clone(&self.wrapped),
            namestr: self.namestr.clone(),
            docstr: self.docstr.clone(),
            kwargs: self.kwargs.clone(),
        }
    }
}

impl<W: CallableWrapsProvider + ?Sized> WrapsFactory<W> {
    /// Apply the inner wrapper and return the exact same callable handle.
    ///
    /// Source `Exception` failures are swallowed after retaining earlier
    /// mutations, including warning classes because Python warnings inherit
    /// from `Exception` at this boundary.
    pub fn apply(&self, fun: Arc<W>) -> Result<Arc<W>, SourceError> {
        let _ = self.apply_inner(&fun);
        Ok(fun)
    }

    fn apply_inner(&self, fun: &Arc<W>) -> Result<(), SourceError> {
        let original_name = fun_name(self.wrapped.as_ref(), "<unnamed function>")?;
        let doc = self
            .wrapped
            .wraps_get_attribute("__doc__", WrapsAttributeDefault::Doc)?;
        fun.wraps_update_dict(&self.wrapped)?;
        let annotations = self
            .wrapped
            .wraps_get_attribute("__annotations__", WrapsAttributeDefault::EmptyDict)?;
        fun.wraps_set_attribute("__annotations__", annotations)?;

        let assigned_name = match self.namestr.as_deref() {
            Some(template) => fun.wraps_format_name(template, &original_name)?,
            None => original_name.clone(),
        };
        fun.wraps_set_attribute("__name__", assigned_name)?;

        let module = self
            .wrapped
            .wraps_get_attribute("__module__", WrapsAttributeDefault::UnknownModule)?;
        fun.wraps_set_attribute("__module__", module)?;

        let doc = match self.docstr.as_deref() {
            Some(template) => fun.wraps_format_doc(template, &original_name, &doc, &self.kwargs)?,
            None => doc,
        };
        fun.wraps_set_attribute("__doc__", doc)?;

        // Python evaluates the fallback `fun.__name__` before the qualname getattr.
        let fallback = fun.wraps_get_required_attribute("__name__")?;
        let qualname = self
            .wrapped
            .wraps_get_attribute("__qualname__", WrapsAttributeDefault::Fallback(fallback))?;
        fun.wraps_set_attribute("__qualname__", qualname)?;
        fun.wraps_set_wrapped(&self.wrapped)
    }
}

/// Construct the source `wraps` decorator factory.
pub fn wraps<W: CallableWrapsProvider + ?Sized>(
    wrapped: Arc<W>,
    namestr: Option<String>,
    docstr: Option<String>,
    kwargs: IndexMap<String, CoreIrValue>,
) -> WrapsFactory<W> {
    WrapsFactory {
        wrapped,
        namestr,
        docstr,
        kwargs,
    }
}

/// The source `set_module(module)` decorator factory.
///
/// The module is intentionally kept as an arbitrary [`CoreIrValue`].  The
/// source checks only whether it is `None`; validation and metadata identity
/// belong to the callable provider.
#[derive(Clone)]
pub struct SetModuleFactory {
    module: Option<CoreIrValue>,
}

impl SetModuleFactory {
    /// Set `__module__` when present and return the exact callable handle.
    pub fn apply<W: CallableWrapsProvider + ?Sized>(
        &self,
        func: Arc<W>,
    ) -> Result<Arc<W>, SourceError> {
        if let Some(module) = &self.module {
            func.wraps_set_attribute("__module__", Arc::clone(module))?;
        }
        Ok(func)
    }
}

/// Construct the source `set_module(module)` decorator factory.
pub fn set_module(module: Option<CoreIrValue>) -> SetModuleFactory {
    SetModuleFactory { module }
}

impl<T: CallableMetadataProvider + ?Sized> CallableMetadataProvider for &T {
    fn callable_attribute(&self, name: &str) -> Result<Option<CoreIrValue>, SourceError> {
        (**self).callable_attribute(name)
    }

    fn partial_func(&self) -> Result<Option<&dyn CallableMetadataProvider>, SourceError> {
        (**self).partial_func()
    }
}

impl<T: CallableMetadataProvider + ?Sized> CallableMetadataProvider for Arc<T> {
    fn callable_attribute(&self, name: &str) -> Result<Option<CoreIrValue>, SourceError> {
        (**self).callable_attribute(name)
    }

    fn partial_func(&self) -> Result<Option<&dyn CallableMetadataProvider>, SourceError> {
        (**self).partial_func()
    }
}

const UNNAMED_FUNCTION: &str = "<unnamed function>";

fn callable_attribute_or_absent<F: CallableMetadataProvider + ?Sized>(
    fun: &F,
    name: &str,
) -> Result<Option<CoreIrValue>, SourceError> {
    match fun.callable_attribute(name) {
        Ok(value) => Ok(value),
        Err(error) if error.class == super::core::SourceErrorClass::AttributeError => Ok(None),
        Err(error) => Err(error),
    }
}

/// Return a callable's source `__name__`, retaining arbitrary metadata values.
///
/// A partial without a name recursively uses the source standard default,
/// even when the outer call supplied a custom default.
pub fn fun_name<F: CallableMetadataProvider + ?Sized>(
    fun: &F,
    default_name: &str,
) -> Result<CoreIrValue, SourceError> {
    if let Some(name) = callable_attribute_or_absent(fun, "__name__")? {
        return Ok(name);
    }
    if let Some(partial) = fun.partial_func()? {
        return fun_name(partial, UNNAMED_FUNCTION);
    }
    Ok(Arc::new(default_name.to_owned()))
}

/// Return a callable's source `__qualname__`, with the source fallback order.
pub fn fun_qual_name<F: CallableMetadataProvider + ?Sized>(
    fun: &F,
) -> Result<CoreIrValue, SourceError> {
    if let Some(name) = callable_attribute_or_absent(fun, "__qualname__")? {
        return Ok(name);
    }
    if let Some(partial) = fun.partial_func()? {
        return fun_qual_name(partial);
    }
    fun_name(fun, UNNAMED_FUNCTION)
}

/// Dispatch an axis to the positional or named callback using one source
/// `operator.index` probe. Only a `TypeError` selects the named branch.
pub fn maybe_named_axis<A, T, P, N>(axis: &A, if_pos: P, if_named: N) -> Result<T, SourceError>
where
    A: IndexProtocol + ?Sized,
    P: FnOnce(BigInt) -> Result<T, SourceError>,
    N: FnOnce(&A) -> Result<T, SourceError>,
{
    match axis.source_index() {
        Ok(position) => if_pos(position),
        Err(error) if error.class == super::core::SourceErrorClass::TypeError => if_named(axis),
        Err(error) => Err(error),
    }
}

/// Configuration seam for [`distributed_debug_log`].  The source reads the
/// current state value before touching the variadic pairs, so the adapter is
/// deliberately fallible and is queried exactly once per call.
pub trait DistributedDebugConfig {
    type Error;

    fn distributed_debug_enabled(&self) -> Result<bool, Self::Error>;
}

impl DistributedDebugConfig for bool {
    type Error = Infallible;

    fn distributed_debug_enabled(&self) -> Result<bool, Self::Error> {
        Ok(*self)
    }
}

impl<C: DistributedDebugConfig + ?Sized> DistributedDebugConfig for &C {
    type Error = C::Error;

    fn distributed_debug_enabled(&self) -> Result<bool, Self::Error> {
        (**self).distributed_debug_enabled()
    }
}

impl<P> DistributedDebugConfig for State<P>
where
    P: NativeConfigProvider,
    P::Value: From<bool> + TryInto<bool>,
    <P::Value as TryInto<bool>>::Error: std::error::Error + Send + Sync + fmt::Display + 'static,
{
    type Error = super::config::ConfigError<P::Error>;

    fn distributed_debug_enabled(&self) -> Result<bool, Self::Error> {
        self.typed_value::<bool>()
    }
}

/// A typed pair accepted by [`distributed_debug_log`].  The `Result` form is
/// the narrow adapter for source sequence indexing/unpacking: its failure is
/// handled by the source formatting `except` boundary, after earlier lines
/// have been retained.
pub trait DistributedDebugPair {
    fn source_pair_strings(self) -> Result<(String, String), SourceError>;
}

impl<L, V> DistributedDebugPair for (L, V)
where
    L: SourceStrProtocol,
    V: SourceStrProtocol,
{
    fn source_pair_strings(self) -> Result<(String, String), SourceError> {
        let label = self.0.source_str()?;
        let value = self.1.source_str()?;
        Ok((label, value))
    }
}

impl<L, V> DistributedDebugPair for Result<(L, V), SourceError>
where
    L: SourceStrProtocol,
    V: SourceStrProtocol,
{
    fn source_pair_strings(self) -> Result<(String, String), SourceError> {
        self?.source_pair_strings()
    }
}

fn distributed_debug_pair_index_error() -> SourceError {
    SourceError::new(SourceErrorClass::IndexError, "tuple index out of range")
}

/// Format and warning-log distributed diagnostics using the source ordering
/// and exception boundary.  Configuration and logger access are outside the
/// formatting catch; only pair indexing, unpacking, and string conversion are
/// converted into the source fallback lines.
pub fn distributed_debug_log<C, I>(config: &C, pairs: I) -> Result<(), C::Error>
where
    C: DistributedDebugConfig + ?Sized,
    I: IntoIterator,
    I::Item: DistributedDebugPair,
{
    if !config.distributed_debug_enabled()? {
        return Ok(());
    }

    let mut lines = vec!["\nDISTRIBUTED_DEBUG_BEGIN".to_owned()];
    let formatting = (|| -> Result<(), SourceError> {
        let mut pairs = pairs.into_iter();
        let first = pairs
            .next()
            .ok_or_else(distributed_debug_pair_index_error)?;
        let (label, value) = first.source_pair_strings()?;
        lines.push(format!("{label}: {value}"));
        for pair in pairs {
            let (label, value) = pair.source_pair_strings()?;
            lines.push(format!("  {label}: {value}"));
        }
        Ok(())
    })();
    if let Err(error) = formatting {
        lines.push("DISTRIBUTED_DEBUG logging failed!".to_owned());
        lines.push(error.to_string());
    }
    lines.push("DISTRIBUTED_DEBUG_END".to_owned());

    let message = lines.join("\n");
    super::logging_config::emit_log(
        "jax._src.util",
        super::logging_config::LogLevel::Warning,
        line!(),
        &message,
    );
    Ok(())
}

/// Canonicalize one source axis without narrowing either the axis or rank.
pub fn canonicalize_axis<I, N>(axis: &I, num_dims: &N) -> Result<BigInt, AxisError>
where
    I: IndexProtocol + ?Sized,
    N: PyIndex + ?Sized,
{
    let axis = axis.source_index().map_err(AxisError::Source)?;
    let num_dims_value = num_dims.to_bigint();
    let lower = -&num_dims_value;
    if axis < lower || axis >= num_dims_value {
        return Err(AxisError::value_error(format!(
            "axis {axis} is out of bounds for array of dimension {}",
            num_dims.source_repr()
        )));
    }
    if axis.sign() == Sign::Minus {
        Ok(axis + num_dims_value)
    } else {
        Ok(axis)
    }
}

const PY_SSIZE_OVERFLOW: &str = "Python int too large to convert to C ssize_t";

/// Canonicalize a scalar, sequence, or `None` axis using the source default
/// `allow_duplicate=False`.
pub fn canonicalize_axis_tuple<N>(axis: AxisInput<'_>, ndim: &N) -> Result<Vec<BigInt>, AxisError>
where
    N: PyIndex + ?Sized,
{
    canonicalize_axis_tuple_with_options(axis, ndim, false)
}

/// Explicit option form shared by the default function and bang macro forms.
pub fn canonicalize_axis_tuple_with_options<N>(
    axis: AxisInput<'_>,
    ndim: &N,
    allow_duplicate: bool,
) -> Result<Vec<BigInt>, AxisError>
where
    N: PyIndex + ?Sized,
{
    let mut canonical = Vec::new();
    match axis {
        AxisInput::None => {
            let ndim_value = ndim.to_bigint();
            if ndim_value.sign() == Sign::Minus {
                return Ok(canonical);
            }
            let max = BigInt::from(isize::MAX);
            if ndim_value > max {
                return Err(AxisError::overflow_error(PY_SSIZE_OVERFLOW));
            }
            let count = usize::try_from(&ndim_value)
                .map_err(|_| AxisError::overflow_error(PY_SSIZE_OVERFLOW))?;
            canonical
                .try_reserve(count)
                .map_err(|error| AxisError::memory_error(error.to_string()))?;
            for value in 0..count {
                canonical.push(BigInt::from(value));
            }
            return Ok(canonical);
        }
        AxisInput::Scalar(value) => {
            canonical
                .try_reserve(1)
                .map_err(|error| AxisError::memory_error(error.to_string()))?;
            canonical.push(canonicalize_axis(value, ndim)?);
        }
        AxisInput::Sequence(sequence) => {
            sequence.visit_indices(&mut |value| {
                canonical
                    .try_reserve(1)
                    .map_err(|error| AxisError::memory_error(error.to_string()))?;
                canonical.push(canonicalize_axis(value, ndim)?);
                Ok(())
            })?;
        }
    }

    if !allow_duplicate {
        for (position, value) in canonical.iter().enumerate() {
            if canonical[..position]
                .iter()
                .any(|previous| previous == value)
            {
                return Err(AxisError::value_error(format!(
                    "repeated axis: {}",
                    axis_tuple_repr(&canonical)
                )));
            }
        }
    }
    Ok(canonical)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum IndexFailure {
    Overflow,
    OutOfRange,
}

/// Normalize a Python sequence index, including negative indices.
///
/// Python converts an index to `Py_ssize_t` before applying negative-index
/// normalization. Keep that boundary explicit so an arbitrary-precision value
/// outside `isize` retains the source overflow diagnostic instead of being
/// conflated with an ordinary out-of-range list index.
fn sequence_index<I: PyIndex + ?Sized>(index: &I, len: usize) -> Result<usize, IndexFailure> {
    let original = index.to_bigint();
    if original < BigInt::from(isize::MIN) || original > BigInt::from(isize::MAX) {
        return Err(IndexFailure::Overflow);
    }
    let mut normalized = original.clone();
    if normalized.sign() == Sign::Minus {
        normalized += BigInt::from(len);
    }
    let length = BigInt::from(len);
    if normalized.sign() == Sign::Minus || normalized >= length {
        return Err(IndexFailure::OutOfRange);
    }
    usize::try_from(&normalized).map_err(|_| IndexFailure::OutOfRange)
}

/// Convert a Python slice endpoint to a bounded Rust offset.
fn slice_endpoint<I: PyIndex + ?Sized>(endpoint: &I, len: usize) -> usize {
    let endpoint = endpoint.to_bigint();
    let length = BigInt::from(len);
    let bounded = if endpoint.sign() == Sign::Minus {
        let from_end = endpoint + &length;
        if from_end.sign() == Sign::Minus {
            BigInt::from(0_u8)
        } else {
            from_end
        }
    } else if endpoint > length {
        length
    } else {
        endpoint
    };
    usize::try_from(&bounded).expect("bounded Python slice endpoint fits usize")
}

/// Unzip an iterable of pairs into two eagerly collected vectors.
pub fn unzip2<I, T1, T2>(pairs: I) -> (Vec<T1>, Vec<T2>)
where
    I: IntoIterator<Item = (T1, T2)>,
{
    let mut first = Vec::new();
    let mut second = Vec::new();
    for (x, y) in pairs {
        first.push(x);
        second.push(y);
    }
    (first, second)
}

/// Unzip an iterable of triples into three eagerly collected vectors.
pub fn unzip3<I, T1, T2, T3>(triples: I) -> (Vec<T1>, Vec<T2>, Vec<T3>)
where
    I: IntoIterator<Item = (T1, T2, T3)>,
{
    let mut first = Vec::new();
    let mut second = Vec::new();
    let mut third = Vec::new();
    for (x, y, z) in triples {
        first.push(x);
        second.push(y);
        third.push(z);
    }
    (first, second, third)
}

/// Return unique items in encounter order.
///
/// The source implementation is `dict.fromkeys(it).keys()`: constructing the
/// dictionary consumes the input iterable eagerly, while the resulting keys
/// view iterates in insertion order.  A `Vec` is the Rust equivalent of that
/// ordered view for the homogeneous, statically hashable values represented
/// here.  `Hash` and `Eq` are Rust's infallible value protocols; source objects
/// whose dynamic `__hash__`/`__eq__` methods can raise remain outside this
/// static adapter and are not silently represented as fallible callbacks.
pub fn stable_unique<I, T>(items: I) -> Vec<T>
where
    I: IntoIterator<Item = T>,
    T: Eq + Hash + Clone,
{
    let mut seen = HashSet::new();
    let mut unique = Vec::new();
    for item in items {
        if seen.insert(item.clone()) {
            // The source stores one object reference in both dictionary and
            // keys view.  Cloning is the explicit homogeneous Rust value /
            // aliasing adaptation.
            unique.push(item);
        }
    }
    unique
}

/// The source-level hash protocol used by dynamic ordered collections.
///
/// Unlike Rust's [`Hash`] trait, a source `__hash__` implementation can fail.
/// The error is therefore returned unchanged, including its class and cause.
pub trait HashProtocol {
    fn source_hash(&self) -> Result<u64, SourceError>;

    /// Return the stable source identity token used when a wrapper falls back
    /// from a failed hash to object identity.  Ordinary values use their
    /// receiver address; identity-bearing adapters may override it.
    fn source_identity_token(&self) -> u64
    where
        Self: Sized,
    {
        self as *const Self as usize as u64
    }
}

/// The source-level equality protocol used by dynamic ordered collections.
///
/// `source_identity` models Python's identity fast path.  It is deliberately
/// separate from value equality: two references to the same source object are
/// duplicates without invoking `__eq__`, while a hash collision invokes the
/// fallible equality callback.
pub trait EqProtocol {
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError>;

    fn source_identity(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

/// A value that can participate in source-style fallible hash/equality.
pub trait HashEqProtocol: HashProtocol + EqProtocol {}

impl<T> HashEqProtocol for T where T: HashProtocol + EqProtocol {}

impl HashProtocol for String {
    fn source_hash(&self) -> Result<u64, SourceError> {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.hash(&mut hasher);
        Ok(hasher.finish())
    }
}

impl EqProtocol for String {
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        Ok(self == other)
    }
}

impl<T> HashProtocol for Arc<T>
where
    T: HashProtocol,
{
    fn source_hash(&self) -> Result<u64, SourceError> {
        T::source_hash(self)
    }

    fn source_identity_token(&self) -> u64 {
        T::source_identity_token(self)
    }
}

impl<T> EqProtocol for Arc<T>
where
    T: EqProtocol,
{
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        T::source_eq(self, other)
    }

    fn source_identity(&self, other: &Self) -> bool {
        T::source_identity(self, other)
    }
}

const CPYTHON_TUPLE_HASH_PRIME_1: u64 = 11_400_714_785_074_694_791;
const CPYTHON_TUPLE_HASH_PRIME_2: u64 = 14_029_467_366_897_019_727;
const CPYTHON_TUPLE_HASH_PRIME_5: u64 = 2_870_177_450_012_600_261;

/// CPython 3.12's 64-bit tuple hash mix, shared with host mesh ordering.
pub(crate) fn cpython_tuple_hash64<I>(values: I) -> u64
where
    I: IntoIterator<Item = u64>,
{
    let mut accumulator = CPYTHON_TUPLE_HASH_PRIME_5;
    let mut length = 0_u64;
    for value in values {
        accumulator = accumulator.wrapping_add(value.wrapping_mul(CPYTHON_TUPLE_HASH_PRIME_2));
        accumulator = accumulator.rotate_left(31);
        accumulator = accumulator.wrapping_mul(CPYTHON_TUPLE_HASH_PRIME_1);
        length = length.wrapping_add(1);
    }
    accumulator = accumulator.wrapping_add(length ^ (CPYTHON_TUPLE_HASH_PRIME_5 ^ 3_527_539));
    if accumulator == u64::MAX {
        1_546_275_796
    } else {
        accumulator
    }
}

/// A fallible source `str(closure)` conversion used by dynamic wrappers.
pub trait SourceStrProtocol {
    fn source_str(&self) -> Result<String, SourceError>;
}

/// Explicit metadata and call seam for a source function's `__code__`, name,
/// and invocation.  The code value has its own fallible source equality/hash;
/// Rust function pointers or `TypeId` are deliberately not substituted.
pub trait HashableFunctionCodeProvider: CallableMetadataProvider {
    type Code: HashEqProtocol;
    type Value: ?Sized;
    type CallError;

    fn source_code(&self) -> Result<Arc<Self::Code>, SourceError>;

    fn source_name(&self) -> Result<String, SourceError>;

    fn source_call(
        &self,
        args: &[Arc<Self::Value>],
        kwargs: Arc<RwLock<IndexMap<String, Arc<Self::Value>>>>,
    ) -> Result<Arc<Self::Value>, Self::CallError>;

    /// Construct the source call error for duplicate keyword expansion.
    fn duplicate_keyword_error(&self, name: &str) -> Self::CallError;
}

impl SourceStrProtocol for String {
    fn source_str(&self) -> Result<String, SourceError> {
        Ok(self.clone())
    }
}

impl SourceStrProtocol for str {
    fn source_str(&self) -> Result<String, SourceError> {
        Ok(self.to_owned())
    }
}

impl<T> SourceStrProtocol for &T
where
    T: SourceStrProtocol + ?Sized,
{
    fn source_str(&self) -> Result<String, SourceError> {
        (**self).source_str()
    }
}

impl<T> SourceStrProtocol for Arc<T>
where
    T: SourceStrProtocol + ?Sized,
{
    fn source_str(&self) -> Result<String, SourceError> {
        (**self).source_str()
    }
}

impl<T> HashableFunctionCodeProvider for Arc<T>
where
    T: HashableFunctionCodeProvider + ?Sized,
{
    type Code = T::Code;
    type Value = T::Value;
    type CallError = T::CallError;

    fn source_code(&self) -> Result<Arc<Self::Code>, SourceError> {
        (**self).source_code()
    }

    fn source_name(&self) -> Result<String, SourceError> {
        (**self).source_name()
    }

    fn source_call(
        &self,
        args: &[Arc<Self::Value>],
        kwargs: Arc<RwLock<IndexMap<String, Arc<Self::Value>>>>,
    ) -> Result<Arc<Self::Value>, Self::CallError> {
        (**self).source_call(args, kwargs)
    }

    fn duplicate_keyword_error(&self, name: &str) -> Self::CallError {
        (**self).duplicate_keyword_error(name)
    }
}

struct HashableFunctionState<F: ?Sized, C: ?Sized> {
    f: Arc<F>,
    closure: Arc<C>,
}

/// A source function wrapper whose equality/hash use function code and
/// closure semantics instead of Rust callable identity.
pub struct HashableFunction<F: ?Sized, C: ?Sized> {
    state: Arc<RwLock<HashableFunctionState<F, C>>>,
}

impl<F: ?Sized, C: ?Sized> Clone for HashableFunction<F, C> {
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
        }
    }
}

impl<F: ?Sized, C: ?Sized> HashableFunction<F, C> {
    /// Construct a wrapper from identity-bearing function and closure handles.
    pub fn new(f: Arc<F>, closure: Arc<C>) -> Self {
        Self {
            state: Arc::new(RwLock::new(HashableFunctionState { f, closure })),
        }
    }

    fn f_handle(&self) -> Arc<F> {
        self.state
            .read()
            .expect("hashable function state lock poisoned")
            .f
            .clone()
    }

    fn closure_handle(&self) -> Arc<C> {
        self.state
            .read()
            .expect("hashable function state lock poisoned")
            .closure
            .clone()
    }

    /// Replace `f` and expose the change through all clone aliases.
    pub fn set_f(&self, f: Arc<F>) {
        let old = {
            let mut state = self
                .state
                .write()
                .expect("hashable function state lock poisoned");
            std::mem::replace(&mut state.f, f)
        };
        drop(old);
    }

    /// Replace `closure` and expose the change through all clone aliases.
    pub fn set_closure(&self, closure: Arc<C>) {
        let old = {
            let mut state = self
                .state
                .write()
                .expect("hashable function state lock poisoned");
            std::mem::replace(&mut state.closure, closure)
        };
        drop(old);
    }
}

impl<F, C> HashableFunction<F, C>
where
    F: HashableFunctionCodeProvider + ?Sized,
    C: ?Sized,
{
    /// Forward a call with an independently-owned ordered kwargs map.
    pub fn call(
        &self,
        args: &[Arc<F::Value>],
        kwargs: &IndexMap<String, Arc<F::Value>>,
    ) -> Result<Arc<F::Value>, F::CallError> {
        let f = self.f_handle();
        let fresh_kwargs = kwargs
            .iter()
            .map(|(key, value)| (key.clone(), Arc::clone(value)))
            .collect::<IndexMap<_, _>>();
        f.source_call(args, Arc::new(RwLock::new(fresh_kwargs)))
    }
}

impl<F, C> HashableFunction<F, C>
where
    F: HashableFunctionCodeProvider + ?Sized,
    C: SourceStrProtocol + ?Sized,
{
    /// Render `<hashable name with closure=...>` in source evaluation order.
    pub fn source_repr(&self) -> Result<String, SourceError> {
        let f = self.f_handle();
        let name = f.source_name()?;
        let closure = self.closure_handle();
        let closure_repr = closure.source_str()?;
        Ok(format!("<hashable {name} with closure={closure_repr}>"))
    }
}

impl<F, C> HashProtocol for HashableFunction<F, C>
where
    F: HashableFunctionCodeProvider + ?Sized,
    C: HashProtocol + ?Sized,
{
    fn source_hash(&self) -> Result<u64, SourceError> {
        let f = self.f_handle();
        let code = f.source_code()?;
        let closure = self.closure_handle();
        // Evaluate the tuple members before either hash callback, matching
        // hash((f.__code__, closure)) and avoiding a state lock callback.
        let code_hash = code.source_hash()?;
        let closure_hash = closure.source_hash()?;
        Ok(cpython_tuple_hash64([code_hash, closure_hash]))
    }

    fn source_identity_token(&self) -> u64 {
        Arc::as_ptr(&self.state) as usize as u64
    }
}

impl<F, C> EqProtocol for HashableFunction<F, C>
where
    F: HashableFunctionCodeProvider + ?Sized,
    C: EqProtocol + ?Sized,
{
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        let left_f = self.f_handle();
        let left_code = left_f.source_code()?;
        let right_f = other.f_handle();
        let right_code = right_f.source_code()?;
        if !left_code.source_eq(&right_code)? {
            return Ok(false);
        }
        let left_closure = self.closure_handle();
        let right_closure = other.closure_handle();
        left_closure.source_eq(&right_closure)
    }

    fn source_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }
}

/// Function form of [`HashableFunction::new`].
pub fn hashable_function<F: ?Sized, C: ?Sized>(
    f: Arc<F>,
    closure: Arc<C>,
) -> HashableFunction<F, C> {
    HashableFunction::new(f, closure)
}

struct HashablePartialState<F: ?Sized>
where
    F: HashableFunctionCodeProvider,
{
    f: Arc<F>,
    args: Arc<RwLock<Vec<Arc<F::Value>>>>,
    kwargs: Arc<RwLock<IndexMap<String, Arc<F::Value>>>>,
}

/// A source partial whose hash/equality include code, positional values, and
/// insertion-preserving keyword values.  Keyword hashing uses source-sorted
/// keys, while calls retain the source insertion order.
pub struct HashablePartial<F: ?Sized>
where
    F: HashableFunctionCodeProvider,
{
    state: Arc<RwLock<HashablePartialState<F>>>,
}

impl<F> Clone for HashablePartial<F>
where
    F: HashableFunctionCodeProvider + ?Sized,
{
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
        }
    }
}

impl<F> HashablePartial<F>
where
    F: HashableFunctionCodeProvider + ?Sized,
{
    /// Construct a partial from identity-bearing arguments and keyword values.
    pub fn new(
        f: Arc<F>,
        args: Vec<Arc<F::Value>>,
        kwargs: IndexMap<String, Arc<F::Value>>,
    ) -> Self {
        Self {
            state: Arc::new(RwLock::new(HashablePartialState {
                f,
                args: Arc::new(RwLock::new(args)),
                kwargs: Arc::new(RwLock::new(kwargs)),
            })),
        }
    }

    fn f_handle(&self) -> Arc<F> {
        self.state
            .read()
            .expect("hashable partial state lock poisoned")
            .f
            .clone()
    }

    fn args_handle(&self) -> Arc<RwLock<Vec<Arc<F::Value>>>> {
        self.state
            .read()
            .expect("hashable partial state lock poisoned")
            .args
            .clone()
    }

    fn kwargs_handle(&self) -> Arc<RwLock<IndexMap<String, Arc<F::Value>>>> {
        self.state
            .read()
            .expect("hashable partial state lock poisoned")
            .kwargs
            .clone()
    }

    fn snapshot_args(&self) -> Vec<Arc<F::Value>> {
        self.args_handle()
            .read()
            .expect("hashable partial args lock poisoned")
            .iter()
            .cloned()
            .collect()
    }

    fn snapshot_kwargs(&self) -> Vec<(String, Arc<F::Value>)> {
        self.kwargs_handle()
            .read()
            .expect("hashable partial kwargs lock poisoned")
            .iter()
            .map(|(key, value)| (key.clone(), Arc::clone(value)))
            .collect()
    }

    fn sorted_kwargs(&self) -> Vec<(String, Arc<F::Value>)> {
        let mut entries = self.snapshot_kwargs();
        entries.sort_by(|left, right| left.0.cmp(&right.0));
        entries
    }

    /// Replace the callable through all clone aliases.
    pub fn set_f(&self, f: Arc<F>) {
        let old = {
            let mut state = self
                .state
                .write()
                .expect("hashable partial state lock poisoned");
            std::mem::replace(&mut state.f, f)
        };
        drop(old);
    }

    /// Return the live positional storage handle.
    pub fn args(&self) -> Arc<RwLock<Vec<Arc<F::Value>>>> {
        self.args_handle()
    }

    /// Return the live insertion-ordered keyword storage handle.
    pub fn kwargs(&self) -> Arc<RwLock<IndexMap<String, Arc<F::Value>>>> {
        self.kwargs_handle()
    }

    /// Replace positional storage through all clone aliases.
    pub fn set_args(&self, args: Vec<Arc<F::Value>>) {
        let old = {
            let mut state = self
                .state
                .write()
                .expect("hashable partial state lock poisoned");
            std::mem::replace(&mut state.args, Arc::new(RwLock::new(args)))
        };
        drop(old);
    }

    /// Replace keyword storage through all clone aliases.
    pub fn set_kwargs(&self, kwargs: IndexMap<String, Arc<F::Value>>) {
        let old = {
            let mut state = self
                .state
                .write()
                .expect("hashable partial state lock poisoned");
            std::mem::replace(&mut state.kwargs, Arc::new(RwLock::new(kwargs)))
        };
        drop(old);
    }

    /// Forward a call after checking duplicate expanded keyword names.
    pub fn call(
        &self,
        args: &[Arc<F::Value>],
        kwargs: &IndexMap<String, Arc<F::Value>>,
    ) -> Result<Arc<F::Value>, F::CallError> {
        let f = self.f_handle();
        let stored_args = self.snapshot_args();
        let mut combined_args = stored_args;
        combined_args.extend(args.iter().cloned());

        let stored_kwargs = self.snapshot_kwargs();
        let mut combined_kwargs = IndexMap::new();
        for (key, value) in stored_kwargs {
            combined_kwargs.insert(key, value);
        }
        for (key, value) in kwargs {
            if combined_kwargs.contains_key(key) {
                return Err(f.duplicate_keyword_error(key));
            }
            combined_kwargs.insert(key.clone(), Arc::clone(value));
        }
        f.source_call(&combined_args, Arc::new(RwLock::new(combined_kwargs)))
    }
}

impl<F> HashProtocol for HashablePartial<F>
where
    F: HashableFunctionCodeProvider + ?Sized,
    F::Value: HashEqProtocol,
{
    fn source_hash(&self) -> Result<u64, SourceError> {
        // Source sorts and snapshots kwargs before reading f.__code__.
        let sorted_kwargs = self.sorted_kwargs();
        let f = self.f_handle();
        let code = f.source_code()?;
        // Tuple members are captured before the first element hash callback.
        let args = self.snapshot_args();
        let code_hash = code.source_hash()?;

        let mut arg_hashes = Vec::with_capacity(args.len());
        for value in args {
            arg_hashes.push(value.source_hash()?);
        }
        let args_hash = cpython_tuple_hash64(arg_hashes);

        let mut pair_hashes = Vec::with_capacity(sorted_kwargs.len());
        for (key, value) in sorted_kwargs {
            let key_hash = key.source_hash()?;
            let value_hash = value.source_hash()?;
            pair_hashes.push(cpython_tuple_hash64([key_hash, value_hash]));
        }
        let kwargs_hash = cpython_tuple_hash64(pair_hashes);
        Ok(cpython_tuple_hash64([code_hash, args_hash, kwargs_hash]))
    }

    fn source_identity_token(&self) -> u64 {
        Arc::as_ptr(&self.state) as usize as u64
    }
}

impl<F> EqProtocol for HashablePartial<F>
where
    F: HashableFunctionCodeProvider + ?Sized,
    F::Value: EqProtocol,
{
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        let left_code = self.f_handle().source_code()?;
        let right_code = other.f_handle().source_code()?;
        if !left_code.source_eq(&right_code)? {
            return Ok(false);
        }

        let left_args = self.snapshot_args();
        let right_args = other.snapshot_args();
        if left_args.len() != right_args.len() {
            return Ok(false);
        }
        for (left, right) in left_args.iter().zip(right_args.iter()) {
            if !left.source_identity(right) && !left.source_eq(right)? {
                return Ok(false);
            }
        }

        let left_kwargs = self.snapshot_kwargs();
        let right_kwargs = other.snapshot_kwargs();
        if left_kwargs.len() != right_kwargs.len() {
            return Ok(false);
        }
        for (left_key, left_value) in &left_kwargs {
            let Some((_, right_value)) = right_kwargs
                .iter()
                .find(|(right_key, _)| right_key == left_key)
            else {
                return Ok(false);
            };
            if !left_value.source_identity(right_value) && !left_value.source_eq(right_value)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn source_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }
}

/// Function form of [`HashablePartial::new`].
pub fn hashable_partial<F: HashableFunctionCodeProvider + ?Sized>(
    f: Arc<F>,
    args: Vec<Arc<F::Value>>,
    kwargs: IndexMap<String, Arc<F::Value>>,
) -> HashablePartial<F> {
    HashablePartial::new(f, args, kwargs)
}

struct UnhashableState<T> {
    val: Arc<T>,
}

/// A source value that intentionally does not expose a useful hash operation.
///
/// Clones alias the mutable source field through shared state.  A read copies
/// only the `Arc` handle under a short lock; no user value is cloned or called
/// while that lock is held.
pub struct Unhashable<T> {
    state: Arc<RwLock<UnhashableState<T>>>,
}

impl<T> Clone for Unhashable<T> {
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
        }
    }
}

impl<T> Unhashable<T> {
    /// Construct an unhashable wrapper around an identity-bearing value.
    pub fn new(val: Arc<T>) -> Self {
        Self {
            state: Arc::new(RwLock::new(UnhashableState { val })),
        }
    }

    /// Construct an unhashable wrapper from an owned value.
    pub fn from_value(val: T) -> Self {
        Self::new(Arc::new(val))
    }

    fn value_handle(&self) -> Arc<T> {
        self.state
            .read()
            .expect("unhashable state lock poisoned")
            .val
            .clone()
    }

    /// Borrow the current source value handle.
    pub fn val(&self) -> Arc<T> {
        self.value_handle()
    }

    /// Replace the source value handle, matching mutable Python field access.
    pub fn set_val(&self, val: Arc<T>) {
        let old = {
            let mut state = self.state.write().expect("unhashable state lock poisoned");
            std::mem::replace(&mut state.val, val)
        };
        drop(old);
    }
}

impl<T> HashProtocol for Unhashable<T> {
    fn source_hash(&self) -> Result<u64, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::TypeError,
            "unhashable type: 'Unhashable'",
        ))
    }

    fn source_identity_token(&self) -> u64 {
        Arc::as_ptr(&self.state) as usize as u64
    }
}

impl<T> EqProtocol for Unhashable<T>
where
    T: EqProtocol,
{
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        let left = self.value_handle();
        let right = other.value_handle();
        left.source_eq(&right)
    }

    fn source_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }
}

impl<T> Unhashable<T>
where
    T: EqProtocol,
{
    /// Compare with a hashable wrapper through the underlying source values.
    pub fn source_eq_hashable(&self, other: &Hashable<T>) -> Result<bool, SourceError> {
        let left = self.value_handle();
        let right = other.value_handle();
        left.source_eq(&right)
    }
}

struct HashableState<T> {
    val: Arc<T>,
}

/// A source value whose hash and equality are delegated to `val`.
pub struct Hashable<T> {
    state: Arc<RwLock<HashableState<T>>>,
}

impl<T> Clone for Hashable<T> {
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
        }
    }
}

impl<T> Hashable<T> {
    /// Construct a hashable wrapper around an identity-bearing value.
    pub fn new(val: Arc<T>) -> Self {
        Self {
            state: Arc::new(RwLock::new(HashableState { val })),
        }
    }

    /// Construct a hashable wrapper from an owned value.
    pub fn from_value(val: T) -> Self {
        Self::new(Arc::new(val))
    }

    fn value_handle(&self) -> Arc<T> {
        self.state
            .read()
            .expect("hashable state lock poisoned")
            .val
            .clone()
    }

    /// Borrow the current source value handle.
    pub fn val(&self) -> Arc<T> {
        self.value_handle()
    }

    /// Replace the source value handle, matching mutable Python field access.
    pub fn set_val(&self, val: Arc<T>) {
        let old = {
            let mut state = self.state.write().expect("hashable state lock poisoned");
            std::mem::replace(&mut state.val, val)
        };
        drop(old);
    }
}

impl<T> HashProtocol for Hashable<T>
where
    T: HashProtocol,
{
    fn source_hash(&self) -> Result<u64, SourceError> {
        self.value_handle().source_hash()
    }

    fn source_identity_token(&self) -> u64 {
        Arc::as_ptr(&self.state) as usize as u64
    }
}

impl<T> EqProtocol for Hashable<T>
where
    T: EqProtocol,
{
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        let left = self.value_handle();
        let right = other.value_handle();
        left.source_eq(&right)
    }

    fn source_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }
}

impl<T> Hashable<T>
where
    T: EqProtocol,
{
    /// Compare with an unhashable wrapper through the underlying source values.
    pub fn source_eq_unhashable(&self, other: &Unhashable<T>) -> Result<bool, SourceError> {
        let left = self.value_handle();
        let right = other.value_handle();
        left.source_eq(&right)
    }
}

struct HashableWrapperState<T> {
    x: Arc<T>,
    cached_hash: Option<u64>,
}

/// A source wrapper that caches `hash(x)` once while retaining `x` by handle.
///
/// Construction intentionally catches source hash failures, as the Python
/// implementation does.  Equality is therefore asymmetric in the same way:
/// a left wrapper with a cached hash delegates to `x == other.x`, while a left
/// wrapper without one compares the underlying object identity.
pub struct HashableWrapper<T> {
    state: Arc<RwLock<HashableWrapperState<T>>>,
}

impl<T> Clone for HashableWrapper<T> {
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
        }
    }
}

impl<T> HashableWrapper<T>
where
    T: HashProtocol,
{
    /// Construct and cache the source hash, swallowing only the source
    /// constructor's catch-all failure behavior.
    pub fn new(x: Arc<T>) -> Self {
        let cached_hash = x.source_hash().ok();
        Self {
            state: Arc::new(RwLock::new(HashableWrapperState { x, cached_hash })),
        }
    }

    /// Construct a wrapper from an owned value.
    pub fn from_value(x: T) -> Self {
        Self::new(Arc::new(x))
    }

    fn x_handle(&self) -> Arc<T> {
        self.state
            .read()
            .expect("hashable wrapper state lock poisoned")
            .x
            .clone()
    }

    fn cached_hash_value(&self) -> Option<u64> {
        self.state
            .read()
            .expect("hashable wrapper state lock poisoned")
            .cached_hash
    }

    /// Borrow the wrapped source value handle.
    pub fn x(&self) -> Arc<T> {
        self.x_handle()
    }

    /// Return the cached source hash, if construction succeeded.
    pub fn cached_hash(&self) -> Option<u64> {
        self.cached_hash_value()
    }

    /// Replace `x` without recomputing the source-cached hash.
    pub fn set_x(&self, x: Arc<T>) {
        let old = {
            let mut state = self
                .state
                .write()
                .expect("hashable wrapper state lock poisoned");
            std::mem::replace(&mut state.x, x)
        };
        drop(old);
    }

    /// Mutate the cached source hash without invoking the wrapped value.
    pub fn set_cached_hash(&self, cached_hash: Option<u64>) {
        let old = {
            let mut state = self
                .state
                .write()
                .expect("hashable wrapper state lock poisoned");
            std::mem::replace(&mut state.cached_hash, cached_hash)
        };
        let _ = old;
    }
}

impl<T> HashProtocol for HashableWrapper<T>
where
    T: HashProtocol,
{
    fn source_hash(&self) -> Result<u64, SourceError> {
        let (cached_hash, x) = {
            let state = self
                .state
                .read()
                .expect("hashable wrapper state lock poisoned");
            (state.cached_hash, Arc::clone(&state.x))
        };
        Ok(cached_hash.unwrap_or_else(|| x.source_identity_token()))
    }
}

impl<T> EqProtocol for HashableWrapper<T>
where
    T: HashProtocol + EqProtocol,
{
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        let (cached_hash, left) = {
            let state = self
                .state
                .read()
                .expect("hashable wrapper state lock poisoned");
            (state.cached_hash, Arc::clone(&state.x))
        };
        if cached_hash.is_some() {
            let right = other.x_handle();
            left.source_eq(&right)
        } else {
            let right = other.x_handle();
            Ok(left.source_identity(&right))
        }
    }

    fn source_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }
}

/// Function form of [`Unhashable::from_value`].
pub fn unhashable<T>(value: T) -> Unhashable<T> {
    Unhashable::from_value(value)
}

/// Function form of [`Hashable::from_value`].
pub fn hashable<T>(value: T) -> Hashable<T> {
    Hashable::from_value(value)
}

/// Function form of [`HashableWrapper::from_value`].
pub fn hashable_wrapper<T>(value: T) -> HashableWrapper<T>
where
    T: HashProtocol,
{
    HashableWrapper::from_value(value)
}

/// The shared tuple storage used by [`PyArgs`].  Each element is an identity
/// handle, so reading a value never clones an arbitrary user value.
pub type PyArgsTuple<V> = Arc<[Arc<V>]>;

/// One borrowed-source dictionary key/value pair represented by identity
/// handles.
pub type PyArgsPair<K, V> = (Arc<K>, Arc<V>);

/// The aliased, insertion-ordered keyword storage used by [`PyArgs`].
pub type PyArgsDict<K, V> = Arc<RwLock<IndexMap<Arc<K>, Arc<V>>>>;

/// A source-protocol output dictionary.  Unlike [`PyArgsDict`], it stores
/// each incoming source hash once and never recollects through Rust `Hash` or
/// `Eq`, so dynamic source relations remain authoritative.
pub type PyArgsProtocolDict<K, V> = Arc<RwLock<Vec<PyArgsProtocolEntry<K, V>>>>;

/// One insertion-ordered source-protocol dictionary entry.
#[derive(Clone, Debug)]
pub struct PyArgsProtocolEntry<K, V> {
    pub key: Arc<K>,
    pub value: Arc<V>,
    pub source_hash: u64,
}

/// Fresh output of a dynamic source-protocol operation.
#[derive(Clone, Debug)]
pub struct PyArgsProtocol<K, V> {
    args: PyArgsTuple<V>,
    kwargs: PyArgsProtocolDict<K, V>,
}

impl<K, V> PyArgsProtocol<K, V> {
    fn from_parts(args: Vec<Arc<V>>, kwargs: Vec<PyArgsProtocolEntry<K, V>>) -> Self {
        Self {
            args: Arc::from(args.into_boxed_slice()),
            kwargs: Arc::new(RwLock::new(kwargs)),
        }
    }

    pub fn args(&self) -> PyArgsTuple<V> {
        self.args.clone()
    }

    pub fn kwargs(&self) -> PyArgsProtocolDict<K, V> {
        self.kwargs.clone()
    }

    pub fn args_kwargs(&self) -> (PyArgsTuple<V>, PyArgsProtocolDict<K, V>) {
        (self.args.clone(), self.kwargs.clone())
    }

    pub fn len(&self) -> Result<usize, SourceError> {
        Ok(self.args.len() + self.kwargs.read().map_err(py_args_lock_error)?.len())
    }

    pub fn is_empty(&self) -> Result<bool, SourceError> {
        Ok(self.len()? == 0)
    }

    pub fn items(&self) -> Result<Vec<PyArgsPair<K, V>>, SourceError> {
        Ok(self
            .kwargs
            .read()
            .map_err(py_args_lock_error)?
            .iter()
            .map(|entry| (entry.key.clone(), entry.value.clone()))
            .collect())
    }
}

/// A boxed source dictionary item iterator.
pub type PyArgsDictIter<'a, K, V> =
    Box<dyn Iterator<Item = Result<(Arc<K>, Arc<V>), SourceError>> + 'a>;

/// A boxed source mask iterator.
pub type PyArgsMaskIter<'a, M> = Box<dyn Iterator<Item = Result<M, SourceError>> + 'a>;

/// A narrow fallible dictionary provider for dynamic `PyArgs` adapters.
///
/// The iterator is boxed only at this protocol boundary.  Implementations
/// must acquire and release any source lock around each `next` operation and
/// must not hold it while a caller invokes a callback.
pub trait PyArgsDictProvider<K, V> {
    fn len(&self) -> Result<usize, SourceError>;

    fn is_empty(&self) -> Result<bool, SourceError> {
        Ok(self.len()? == 0)
    }

    fn items(&self) -> Result<PyArgsDictIter<'_, K, V>, SourceError>;
}

/// A narrow fallible mask provider for `filter_with_mask`.
pub trait PyArgsMaskProvider<M> {
    fn len(&self) -> Result<usize, SourceError>;

    fn is_empty(&self) -> Result<bool, SourceError> {
        Ok(self.len()? == 0)
    }

    fn iter(&self) -> Result<PyArgsMaskIter<'_, M>, SourceError>;
}

impl PyArgsMaskProvider<bool> for [bool] {
    fn len(&self) -> Result<usize, SourceError> {
        Ok(<[bool]>::len(self))
    }

    fn iter(&self) -> Result<PyArgsMaskIter<'_, bool>, SourceError> {
        Ok(Box::new(self.iter().copied().map(Ok)))
    }
}

impl PyArgsMaskProvider<bool> for Vec<bool> {
    fn len(&self) -> Result<usize, SourceError> {
        Ok(self.as_slice().len())
    }

    fn iter(&self) -> Result<PyArgsMaskIter<'_, bool>, SourceError> {
        Ok(Box::new(self.as_slice().iter().copied().map(Ok)))
    }
}

impl<const N: usize> PyArgsMaskProvider<bool> for [bool; N] {
    fn len(&self) -> Result<usize, SourceError> {
        Ok(N)
    }

    fn iter(&self) -> Result<PyArgsMaskIter<'_, bool>, SourceError> {
        Ok(Box::new(self.as_slice().iter().copied().map(Ok)))
    }
}

/// A source-shaped `(args, kwargs)` container.
///
/// `kwargs` remains a shared mutable dictionary alias.  All operations read
/// its keys and values through short guards and release the guard before
/// invoking user callbacks or protocols.
#[derive(Clone, Debug)]
pub struct PyArgs<K, V> {
    args: PyArgsTuple<V>,
    kwargs: PyArgsDict<K, V>,
}

impl<K, V> PyArgs<K, V>
where
    K: Eq + Hash,
{
    /// Construct a typed value from owned arguments and an owned keyword map.
    /// Hashing the owned map occurs before the shared lock is installed.
    pub fn new<I>(args: I, kwargs: IndexMap<K, V>) -> Self
    where
        I: IntoIterator<Item = V>,
    {
        let args = Arc::from(
            args.into_iter()
                .map(Arc::new)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        let kwargs = kwargs
            .into_iter()
            .map(|(key, value)| (Arc::new(key), Arc::new(value)))
            .collect();
        Self {
            args,
            kwargs: Arc::new(RwLock::new(kwargs)),
        }
    }

    /// Construct from the original identity-bearing tuple and dictionary
    /// handles.  No snapshot or conversion is performed.
    pub fn from_shared(args: PyArgsTuple<V>, kwargs: PyArgsDict<K, V>) -> Self {
        Self { args, kwargs }
    }

    /// Validate the tuple input before probing the dictionary input, then
    /// retain both original identity handles without snapshotting either.
    pub fn try_from_shared_providers<A, D>(
        args_provider: A,
        dict_provider: D,
    ) -> Result<Self, SourceError>
    where
        A: FnOnce() -> Result<PyArgsTuple<V>, SourceError>,
        D: FnOnce() -> Result<PyArgsDict<K, V>, SourceError>,
    {
        let args = args_provider()?;
        let kwargs = dict_provider()?;
        Ok(Self::from_shared(args, kwargs))
    }

    /// Return the original tuple/dictionary handles.
    pub fn args_kwargs(&self) -> (PyArgsTuple<V>, PyArgsDict<K, V>) {
        (self.args.clone(), self.kwargs.clone())
    }

    /// Return the original tuple handle.
    pub fn args(&self) -> PyArgsTuple<V> {
        self.args.clone()
    }

    /// Return the original mutable dictionary handle.
    pub fn kwargs(&self) -> PyArgsDict<K, V> {
        self.kwargs.clone()
    }

    /// Return the source container length.
    pub fn len(&self) -> Result<usize, SourceError> {
        let kwargs = self.kwargs.read().map_err(py_args_lock_error)?;
        Ok(self.args.len() + kwargs.len())
    }

    /// Return the source container length through an explicit keyword
    /// provider, preserving the provider's fallible length operation.
    pub fn len_with_dict_provider<P>(&self, provider: &P) -> Result<usize, SourceError>
    where
        P: PyArgsDictProvider<K, V>,
    {
        Ok(self.args.len() + provider.len()?)
    }

    /// Return whether the source container is empty.
    pub fn is_empty(&self) -> Result<bool, SourceError> {
        Ok(self.len()? == 0)
    }

    /// Apply a callback in source order and return fresh containers.
    pub fn map<F>(&self, callback: F) -> Result<Self, SourceError>
    where
        F: FnMut(Arc<V>) -> Result<Arc<V>, SourceError>,
    {
        self.map_with_dict_provider_typed(&SharedPyArgsDict(self.kwargs.clone()), callback)
    }

    /// Apply a callback using an explicit dynamic keyword provider.
    pub fn map_with_dict_provider<P, F>(
        &self,
        provider: &P,
        mut callback: F,
    ) -> Result<PyArgsProtocol<K, V>, SourceError>
    where
        K: HashEqProtocol,
        P: PyArgsDictProvider<K, V>,
        F: FnMut(Arc<V>) -> Result<Arc<V>, SourceError>,
    {
        let mapped_args = self.map_positional(&mut callback)?;
        let mut mapped_kwargs = Vec::new();
        for item in provider.items()? {
            let (key, value) = item?;
            let mapped = callback(value)?;
            insert_protocol_output(&mut mapped_kwargs, key, mapped)?;
        }
        Ok(PyArgsProtocol::from_parts(mapped_args, mapped_kwargs))
    }

    fn map_with_dict_provider_typed<P, F>(
        &self,
        provider: &P,
        mut callback: F,
    ) -> Result<Self, SourceError>
    where
        P: PyArgsDictProvider<K, V>,
        F: FnMut(Arc<V>) -> Result<Arc<V>, SourceError>,
    {
        let mapped_args = self.map_positional_typed(&mut callback)?;
        let mut mapped_kwargs = IndexMap::new();
        for item in provider.items()? {
            let (key, value) = item?;
            let mapped = callback(value)?;
            mapped_kwargs.insert(key, mapped);
        }
        Ok(Self::from_typed_parts(mapped_args, mapped_kwargs))
    }

    fn map_positional<F>(&self, callback: &mut F) -> Result<Vec<Arc<V>>, SourceError>
    where
        F: FnMut(Arc<V>) -> Result<Arc<V>, SourceError>,
    {
        self.args
            .iter()
            .map(|value| callback(value.clone()).map_err(py_args_positional_error))
            .collect()
    }

    fn map_positional_typed<F>(&self, callback: &mut F) -> Result<Vec<Arc<V>>, SourceError>
    where
        F: FnMut(Arc<V>) -> Result<Arc<V>, SourceError>,
    {
        self.args
            .iter()
            .map(|value| callback(value.clone()).map_err(py_args_positional_error))
            .collect()
    }

    /// Map one item from `ys` with every value, consuming no extra item.
    pub fn map2<I, Y, F>(&self, ys: I, callback: F) -> Result<Self, SourceError>
    where
        I: IntoIterator<Item = Y>,
        F: FnMut(Arc<V>, Y) -> Result<Arc<V>, SourceError>,
    {
        self.map2_with_dict_provider_typed(ys, &SharedPyArgsDict(self.kwargs.clone()), callback)
    }

    /// `map2` with an explicit dynamic keyword provider.
    pub fn map2_with_dict_provider<I, Y, P, F>(
        &self,
        ys: I,
        provider: &P,
        mut callback: F,
    ) -> Result<PyArgsProtocol<K, V>, SourceError>
    where
        I: IntoIterator<Item = Y>,
        K: HashEqProtocol,
        P: PyArgsDictProvider<K, V>,
        F: FnMut(Arc<V>, Y) -> Result<Arc<V>, SourceError>,
    {
        let mut values = ys.into_iter();
        let mut mapped_args = Vec::with_capacity(self.args.len());
        for value in self.args.iter() {
            let next = values.next().ok_or_else(py_args_positional_stop)?;
            mapped_args.push(callback(value.clone(), next).map_err(py_args_positional_error)?);
        }
        let mut mapped_kwargs = Vec::new();
        for item in provider.items()? {
            let (key, value) = item?;
            let next = values.next().ok_or_else(py_args_stop)?;
            insert_protocol_output(&mut mapped_kwargs, key, callback(value, next)?)?;
        }
        Ok(PyArgsProtocol::from_parts(mapped_args, mapped_kwargs))
    }

    fn map2_with_dict_provider_typed<I, Y, P, F>(
        &self,
        ys: I,
        provider: &P,
        mut callback: F,
    ) -> Result<Self, SourceError>
    where
        I: IntoIterator<Item = Y>,
        P: PyArgsDictProvider<K, V>,
        F: FnMut(Arc<V>, Y) -> Result<Arc<V>, SourceError>,
    {
        let mut values = ys.into_iter();
        let mut mapped_args = Vec::with_capacity(self.args.len());
        for value in self.args.iter() {
            let next = values.next().ok_or_else(py_args_positional_stop)?;
            mapped_args.push(callback(value.clone(), next).map_err(py_args_positional_error)?);
        }
        let mut mapped_kwargs = IndexMap::new();
        for item in provider.items()? {
            let (key, value) = item?;
            let next = values.next().ok_or_else(py_args_stop)?;
            let mapped = callback(value, next)?;
            mapped_kwargs.insert(key, mapped);
        }
        Ok(Self::from_typed_parts(mapped_args, mapped_kwargs))
    }

    /// Filter values with a provider, using source-order truthiness calls.
    pub fn filter_with_mask<P>(&self, mask: &P) -> Result<Self, SourceError>
    where
        P: PyArgsMaskProvider<bool>,
    {
        self.filter_with_mask_provider(mask, Ok)
    }

    /// Fallible source hash/equality output path for filtered dynamic keys.
    pub fn filter_with_mask_protocol<P>(
        &self,
        mask: &P,
    ) -> Result<PyArgsProtocol<K, V>, SourceError>
    where
        K: HashEqProtocol,
        P: PyArgsMaskProvider<bool>,
    {
        let provider = SharedPyArgsDict(self.kwargs.clone());
        self.filter_with_mask_and_dict_provider_protocol(mask, &provider, Ok)
    }

    /// Filter values with a dynamic mask and fallible truthiness callback.
    pub fn filter_with_mask_provider<M, P, F>(
        &self,
        mask: &P,
        truthy: F,
    ) -> Result<Self, SourceError>
    where
        P: PyArgsMaskProvider<M>,
        F: FnMut(M) -> Result<bool, SourceError>,
    {
        let provider = SharedPyArgsDict(self.kwargs.clone());
        self.filter_with_mask_and_dict_provider_typed(mask, &provider, truthy)
    }

    /// Filter with both explicit dynamic mask and dictionary providers.
    pub fn filter_with_mask_and_dict_provider<M, P, D, F>(
        &self,
        mask: &P,
        provider: &D,
        mut truthy: F,
    ) -> Result<PyArgsProtocol<K, V>, SourceError>
    where
        K: HashEqProtocol,
        P: PyArgsMaskProvider<M>,
        D: PyArgsDictProvider<K, V>,
        F: FnMut(M) -> Result<bool, SourceError>,
    {
        let mask_len = mask.len()?;
        let self_len = self.len_with_dict_provider(provider)?;
        if mask_len != self_len {
            return Err(py_args_assertion());
        }
        let mut keeps = mask.iter()?;
        let mut kept_args = Vec::new();
        for value in self.args.iter() {
            let mask_value = keeps
                .next()
                .ok_or_else(py_args_positional_stop)?
                .map_err(py_args_positional_error)?;
            let keep = truthy(mask_value).map_err(py_args_positional_error)?;
            if keep {
                kept_args.push(value.clone());
            }
        }
        let mut kept_kwargs = Vec::new();
        for item in provider.items()? {
            let (key, value) = item?;
            let keep = truthy(keeps.next().ok_or_else(py_args_stop)??)?;
            if keep {
                insert_protocol_output(&mut kept_kwargs, key, value)?;
            }
        }
        Ok(PyArgsProtocol::from_parts(kept_args, kept_kwargs))
    }

    fn filter_with_mask_and_dict_provider_typed<M, P, D, F>(
        &self,
        mask: &P,
        provider: &D,
        mut truthy: F,
    ) -> Result<Self, SourceError>
    where
        P: PyArgsMaskProvider<M>,
        D: PyArgsDictProvider<K, V>,
        F: FnMut(M) -> Result<bool, SourceError>,
    {
        let mask_len = mask.len()?;
        let self_len = self.len_with_dict_provider(provider)?;
        if mask_len != self_len {
            return Err(py_args_assertion());
        }
        let mut keeps = mask.iter()?;
        let mut kept_args = Vec::new();
        for value in self.args.iter() {
            let mask_value = keeps
                .next()
                .ok_or_else(py_args_positional_stop)?
                .map_err(py_args_positional_error)?;
            let keep = truthy(mask_value).map_err(py_args_positional_error)?;
            if keep {
                kept_args.push(value.clone());
            }
        }
        let mut kept_kwargs = IndexMap::new();
        for item in provider.items()? {
            let (key, value) = item?;
            let keep = truthy(keeps.next().ok_or_else(py_args_stop)??)?;
            if keep {
                kept_kwargs.insert(key, value);
            }
        }
        Ok(Self::from_typed_parts(kept_args, kept_kwargs))
    }

    /// Filter with dynamic providers and fallible output key protocols.
    pub fn filter_with_mask_and_dict_provider_protocol<M, P, D, F>(
        &self,
        mask: &P,
        provider: &D,
        mut truthy: F,
    ) -> Result<PyArgsProtocol<K, V>, SourceError>
    where
        K: HashEqProtocol,
        P: PyArgsMaskProvider<M>,
        D: PyArgsDictProvider<K, V>,
        F: FnMut(M) -> Result<bool, SourceError>,
    {
        let mask_len = mask.len()?;
        let self_len = self.len_with_dict_provider(provider)?;
        if mask_len != self_len {
            return Err(py_args_assertion());
        }
        let mut keeps = mask.iter()?;
        let mut kept_args = Vec::new();
        for value in self.args.iter() {
            let mask_value = keeps
                .next()
                .ok_or_else(py_args_positional_stop)?
                .map_err(py_args_positional_error)?;
            if truthy(mask_value).map_err(py_args_positional_error)? {
                kept_args.push(value.clone());
            }
        }
        let mut kept_kwargs = Vec::new();
        for item in provider.items()? {
            let (key, value) = item?;
            if truthy(keeps.next().ok_or_else(py_args_stop)??)? {
                insert_protocol_output(&mut kept_kwargs, key, value)?;
            }
        }
        Ok(PyArgsProtocol::from_parts(kept_args, kept_kwargs))
    }

    /// Fallible source hash/equality output path for dynamic keys.
    pub fn map_protocol<F>(&self, callback: F) -> Result<PyArgsProtocol<K, V>, SourceError>
    where
        K: HashEqProtocol,
        F: FnMut(Arc<V>) -> Result<Arc<V>, SourceError>,
    {
        self.map_protocol_with_dict_provider(&SharedPyArgsDict(self.kwargs.clone()), callback)
    }

    /// Fallible source hash/equality output path with an explicit provider.
    pub fn map_protocol_with_dict_provider<P, F>(
        &self,
        provider: &P,
        mut callback: F,
    ) -> Result<PyArgsProtocol<K, V>, SourceError>
    where
        K: HashEqProtocol,
        P: PyArgsDictProvider<K, V>,
        F: FnMut(Arc<V>) -> Result<Arc<V>, SourceError>,
    {
        let mapped_args = self.map_positional(&mut callback)?;
        let mut mapped_kwargs = Vec::new();
        for item in provider.items()? {
            let (key, value) = item?;
            let mapped = callback(value)?;
            insert_protocol_output(&mut mapped_kwargs, key, mapped)?;
        }
        Ok(PyArgsProtocol::from_parts(mapped_args, mapped_kwargs))
    }

    fn from_typed_parts(args: Vec<Arc<V>>, kwargs: IndexMap<Arc<K>, Arc<V>>) -> Self {
        Self {
            args: Arc::from(args.into_boxed_slice()),
            kwargs: Arc::new(RwLock::new(kwargs)),
        }
    }
}

fn insert_protocol_output<K, V>(
    output: &mut Vec<PyArgsProtocolEntry<K, V>>,
    key: Arc<K>,
    value: Arc<V>,
) -> Result<(), SourceError>
where
    K: HashEqProtocol,
{
    let hash = key.source_hash()?;
    for existing in output.iter_mut() {
        if existing.source_hash == hash
            && (Arc::ptr_eq(&existing.key, &key) || existing.key.source_eq(&key)?)
        {
            existing.value = value;
            return Ok(());
        }
    }
    output.push(PyArgsProtocolEntry {
        key,
        value,
        source_hash: hash,
    });
    Ok(())
}

/// Function form shared by the `py_args_map!` facade.
pub fn py_args_map<K, V, F>(args: &PyArgs<K, V>, callback: F) -> Result<PyArgs<K, V>, SourceError>
where
    K: Eq + Hash,
    F: FnMut(Arc<V>) -> Result<Arc<V>, SourceError>,
{
    args.map(callback)
}

/// Function form shared by the `py_args_map2!` facade.
pub fn py_args_map2<K, V, I, Y, F>(
    args: &PyArgs<K, V>,
    ys: I,
    callback: F,
) -> Result<PyArgs<K, V>, SourceError>
where
    K: Eq + Hash,
    I: IntoIterator<Item = Y>,
    F: FnMut(Arc<V>, Y) -> Result<Arc<V>, SourceError>,
{
    args.map2(ys, callback)
}

/// Function form shared by the `py_args_filter_with_mask!` facade.
pub fn py_args_filter_with_mask<K, V, P>(
    args: &PyArgs<K, V>,
    mask: &P,
) -> Result<PyArgs<K, V>, SourceError>
where
    K: Eq + Hash,
    P: PyArgsMaskProvider<bool>,
{
    args.filter_with_mask(mask)
}

struct SharedPyArgsDict<K, V>(PyArgsDict<K, V>);

impl<K, V> PyArgsDictProvider<K, V> for SharedPyArgsDict<K, V>
where
    K: Eq + Hash,
{
    fn len(&self) -> Result<usize, SourceError> {
        Ok(self.0.read().map_err(py_args_lock_error)?.len())
    }

    fn items(&self) -> Result<PyArgsDictIter<'_, K, V>, SourceError> {
        Ok(Box::new(SharedPyArgsItems {
            map: self.0.clone(),
            keys: None,
            index: 0,
        }))
    }
}

struct SharedPyArgsItems<K, V> {
    map: PyArgsDict<K, V>,
    keys: Option<Vec<Arc<K>>>,
    index: usize,
}

impl<K, V> Iterator for SharedPyArgsItems<K, V>
where
    K: Eq + Hash,
{
    type Item = Result<(Arc<K>, Arc<V>), SourceError>;

    fn next(&mut self) -> Option<Self::Item> {
        let map = match self.map.read() {
            Ok(map) => map,
            Err(_) => return Some(Err(py_args_lock_error(()))),
        };
        let current: Vec<Arc<K>> = map.keys().cloned().collect();
        if let Some(expected) = &self.keys {
            if expected.len() != current.len()
                || expected
                    .iter()
                    .zip(&current)
                    .any(|(left, right)| !Arc::ptr_eq(left, right))
            {
                return Some(Err(py_args_mutation_error()));
            }
        } else {
            self.keys = Some(current);
        }
        let index = self.index;
        let key = self.keys.as_ref()?.get(index)?.clone();
        let (_, value) = map.get_index(index)?;
        self.index += 1;
        Some(Ok((key, value.clone())))
    }
}

fn py_args_assertion() -> SourceError {
    SourceError::new(super::core::SourceErrorClass::AssertionError, "")
}

fn py_args_stop() -> SourceError {
    SourceError::new(super::core::SourceErrorClass::StopIteration, "")
}

fn py_args_positional_stop() -> SourceError {
    py_args_positional_error(py_args_stop())
}

fn py_args_positional_error(error: SourceError) -> SourceError {
    if error.class != super::core::SourceErrorClass::StopIteration {
        return error;
    }
    let cause = error;
    SourceError::with_cause(
        super::core::SourceErrorClass::RuntimeError,
        "generator raised StopIteration",
        cause,
    )
}

fn py_args_lock_error<E>(_error: E) -> SourceError {
    SourceError::new(
        super::core::SourceErrorClass::RuntimeError,
        "PyArgs dictionary lock poisoned",
    )
}

fn py_args_mutation_error() -> SourceError {
    SourceError::new(
        super::core::SourceErrorClass::RuntimeError,
        "dictionary changed size during iteration",
    )
}

/// Eagerly consume an iterable using source-style fallible hash/equality.
///
/// This is the dynamic equivalent of `dict.fromkeys(it).keys()`: iterator
/// failures and protocol failures are propagated, and the first object is
/// retained for each unique key.  The fallible iterator form is separate from
/// [`stable_unique`] so the static adapter keeps its existing signature.
pub fn stable_unique_fallible<I, T>(items: I) -> Result<Vec<T>, SourceError>
where
    I: IntoIterator<Item = Result<T, SourceError>>,
    T: HashEqProtocol,
{
    let mut unique = Vec::new();
    for item in items {
        let item = item?;
        let (present, hash) = probe_protocol(&unique, &item)?;
        if !present {
            unique.push(ProtocolEntry { value: item, hash });
        }
    }
    Ok(unique.into_iter().map(|entry| entry.value).collect())
}

/// Eager fallible-protocol variant for an infallible Rust iterator.
pub fn stable_unique_protocol<I, T>(items: I) -> Result<Vec<T>, SourceError>
where
    I: IntoIterator<Item = T>,
    T: HashEqProtocol,
{
    stable_unique_fallible(items.into_iter().map(Ok))
}

struct ProtocolEntry<T> {
    value: T,
    hash: u64,
}

fn probe_protocol<T>(values: &[ProtocolEntry<T>], candidate: &T) -> Result<(bool, u64), SourceError>
where
    T: HashEqProtocol,
{
    let candidate_hash = candidate.source_hash()?;
    for value in values {
        if value.hash != candidate_hash {
            continue;
        }
        if value.value.source_identity(candidate) || value.value.source_eq(candidate)? {
            return Ok((true, candidate_hash));
        }
    }
    Ok((false, candidate_hash))
}

fn probe_protocol_indices<T>(
    values: &[ProtocolEntry<T>],
    indices: &[usize],
    candidate: &T,
) -> Result<(bool, u64), SourceError>
where
    T: HashEqProtocol,
{
    let candidate_hash = candidate.source_hash()?;
    for &index in indices {
        let value = &values[index];
        if value.hash != candidate_hash {
            continue;
        }
        if value.value.source_identity(candidate) || value.value.source_eq(candidate)? {
            return Ok((true, candidate_hash));
        }
    }
    Ok((false, candidate_hash))
}

/// An insertion-ordered set backed by a hash set for membership checks.
///
/// As in the source `OrderedSet`, iteration follows first-insertion order and
/// repeated values do not add another entry.  The Rust representation is
/// homogeneous and requires infallible `Hash`/`Eq`; it does not invent a
/// dynamic Python object or callback-error model.
pub struct OrderedSet<T> {
    elts_set: HashSet<T>,
    elts_list: Vec<T>,
}

impl<T> OrderedSet<T>
where
    T: Eq + Hash + Clone,
{
    /// Construct an empty ordered set.
    pub fn new() -> Self {
        Self {
            elts_set: HashSet::new(),
            elts_list: Vec::new(),
        }
    }

    /// Add one value if it has not already been observed.
    pub fn add(&mut self, elt: T) {
        if self.elts_set.insert(elt.clone()) {
            // Keep the insertion order in a separate owned vector.  The
            // source stores the same object reference in both containers;
            // cloning is the explicit Rust value / aliasing adaptation.
            self.elts_list.push(elt);
        }
    }

    /// Add each item in encounter order.
    pub fn update<I>(&mut self, elts: I)
    where
        I: IntoIterator<Item = T>,
    {
        for elt in elts {
            self.add(elt);
        }
    }

    /// Iterate over values in first-insertion order.
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.elts_list.iter()
    }

    /// Return the number of unique values.
    pub fn len(&self) -> usize {
        self.elts_list.len()
    }

    /// Return whether no values have been inserted.
    pub fn is_empty(&self) -> bool {
        self.elts_list.is_empty()
    }

    /// Test membership using the source set semantics.
    pub fn contains(&self, elt: &T) -> bool {
        self.elts_set.contains(elt)
    }
}

/// An insertion-ordered set backed by source fallible hash/equality methods.
///
/// The ordered vector is the sole owner of each value.  This preserves the
/// source object's identity and avoids cloning an object into separate set and
/// list containers.  A value is appended only after membership's hash and
/// equality probes have succeeded, matching `OrderedSet.add` when a callback
/// raises.
pub struct OrderedSetProtocol<T> {
    // Values are owned once.  The source set and ordered list both retain
    // references to the same objects, so indices preserve that aliasing while
    // still allowing the two containers to diverge in the stateful-protocol
    // case where the second set.add probe finds an equal value.
    entries: Vec<ProtocolEntry<T>>,
    membership: Vec<usize>,
    elts_list: Vec<usize>,
}

/// Alias emphasizing that this is the fallible/dynamic variant.
pub type FallibleOrderedSet<T> = OrderedSetProtocol<T>;

impl<T> OrderedSetProtocol<T>
where
    T: HashEqProtocol,
{
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            membership: Vec::new(),
            elts_list: Vec::new(),
        }
    }

    pub fn add(&mut self, elt: T) -> Result<(), SourceError> {
        let (present, _) = probe_protocol_indices(&self.entries, &self.membership, &elt)?;
        if !present {
            // The source implementation tests membership and then calls
            // `set.add` separately.  This is a complete second probe, not
            // merely another hash: equality may run again and may fail.
            // Nothing is mutated until that probe succeeds.
            let (already_present, hash) =
                probe_protocol_indices(&self.entries, &self.membership, &elt)?;
            let index = self.entries.len();
            self.entries.push(ProtocolEntry { value: elt, hash });
            if !already_present {
                self.membership.push(index);
            }
            // This append is unconditional after the first probe's false
            // branch, matching OrderedSet.add even when the second set.add
            // probe found an equal value.
            self.elts_list.push(index);
        }
        Ok(())
    }

    pub fn update<I>(&mut self, elts: I) -> Result<(), SourceError>
    where
        I: IntoIterator<Item = Result<T, SourceError>>,
    {
        for elt in elts {
            self.add(elt?)?;
        }
        Ok(())
    }

    pub fn update_values<I>(&mut self, elts: I) -> Result<(), SourceError>
    where
        I: IntoIterator<Item = T>,
    {
        self.update(elts.into_iter().map(Ok))
    }

    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.elts_list
            .iter()
            .map(|&index| &self.entries[index].value)
    }

    pub fn len(&self) -> usize {
        self.elts_list.len()
    }

    pub fn is_empty(&self) -> bool {
        self.elts_list.is_empty()
    }

    pub fn contains(&self, elt: &T) -> Result<bool, SourceError> {
        Ok(probe_protocol_indices(&self.entries, &self.membership, elt)?.0)
    }
}

impl<T> Default for OrderedSetProtocol<T>
where
    T: HashEqProtocol,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Default for OrderedSet<T>
where
    T: Eq + Hash + Clone,
{
    fn default() -> Self {
        Self::new()
    }
}

/// Substitute values into a cloned sequence, in replacement-iterator order.
pub fn subvals<N, T, I>(list: &[T], replacements: I) -> Result<Vec<T>, UtilError>
where
    I: IntoIterator<Item = (N, T)>,
    N: PyIndex,
    T: Clone,
{
    let mut output = list.to_vec();
    for (index, value) in replacements {
        let index = sequence_index(&index, output.len()).map_err(|failure| match failure {
            IndexFailure::Overflow => UtilError::index_overflow(),
            IndexFailure::OutOfRange => UtilError::assignment_index(),
        })?;
        output[index] = value;
    }
    Ok(output)
}

/// Split a sequence using Python's `args[:n]` and `args[n:]` slice rules.
pub fn split_list<N, T>(args: &[T], sizes: &[N]) -> Vec<Vec<T>>
where
    N: PyIndex,
    T: Clone,
{
    let mut remaining = args.to_vec();
    let mut output = Vec::with_capacity(sizes.len() + 1);
    for size in sizes {
        let end = slice_endpoint(size, remaining.len());
        output.push(remaining[..end].to_vec());
        remaining = remaining[end..].to_vec();
    }
    output.push(remaining);
    output
}

/// Split a sequence and assert that all non-negative sizes consume it exactly.
pub fn split_list_checked<N, T>(args: &[T], sizes: &[N]) -> Result<Vec<Vec<T>>, UtilError>
where
    N: PyIndex,
    T: Clone,
{
    let mut total = BigInt::from(0_u8);
    for size in sizes {
        let size = size.to_bigint();
        if size.sign() == Sign::Minus {
            return Err(UtilError::assertion());
        }
        total += size;
    }
    if total != BigInt::from(args.len()) {
        return Err(UtilError::assertion());
    }
    let mut lists = split_list(args, sizes);
    // Unlike `split_list`, the checked source helper returns only the
    // requested partitions after proving that no remainder exists.
    lists.pop();
    Ok(lists)
}

/// Partition a sequence into false and true elements according to a mask.
pub fn partition_list<T>(mask: &[bool], list: &[T]) -> Result<(Vec<T>, Vec<T>), UtilError>
where
    T: Clone,
{
    if mask.len() != list.len() {
        return Err(UtilError::assertion());
    }
    let mut false_values = Vec::new();
    let mut true_values = Vec::new();
    for (&is_true, value) in mask.iter().zip(list) {
        if is_true {
            true_values.push(value.clone());
        } else {
            false_values.push(value.clone());
        }
    }
    Ok((false_values, true_values))
}

/// A statically typed equivalent of a Python union-valued merged list item.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MergeValue<T0, T1> {
    /// Value consumed from the false branch (`l0`).
    False(T0),
    /// Value consumed from the true branch (`l1`).
    True(T1),
}

/// Merge two sequences according to a boolean mask.
pub fn merge_lists<T0, T1>(
    mask: &[bool],
    false_values: &[T0],
    true_values: &[T1],
) -> Result<Vec<MergeValue<T0, T1>>, UtilError>
where
    T0: Clone,
    T1: Clone,
{
    let true_count = mask.iter().filter(|&&value| value).count();
    let false_count = mask.len() - true_count;
    if true_count != true_values.len() || false_count != false_values.len() {
        return Err(UtilError::assertion());
    }
    let mut false_iter = false_values.iter();
    let mut true_iter = true_values.iter();
    let mut output = Vec::with_capacity(mask.len());
    for &is_true in mask {
        if is_true {
            output.push(MergeValue::True(
                true_iter.next().expect("mask count was checked").clone(),
            ));
        } else {
            output.push(MergeValue::False(
                false_iter.next().expect("mask count was checked").clone(),
            ));
        }
    }
    Ok(output)
}

/// Substitute source values, consuming one base value for each `None`.
pub fn subs_list<I, T>(
    substitutions: &[Option<I>],
    source: &[T],
    base: impl IntoIterator<Item = T>,
) -> Result<Vec<T>, UtilError>
where
    I: PyIndex,
    T: Clone,
{
    let mut base = base.into_iter();
    let mut output = Vec::with_capacity(substitutions.len());
    for substitution in substitutions {
        match substitution {
            Some(index) => {
                let index =
                    sequence_index(index, source.len()).map_err(|failure| match failure {
                        IndexFailure::Overflow => UtilError::index_overflow(),
                        IndexFailure::OutOfRange => UtilError::index(),
                    })?;
                output.push(source[index].clone());
            }
            None => output.push(base.next().ok_or_else(UtilError::stop_iteration)?),
        }
    }
    if base.next().is_some() {
        return Err(UtilError::assertion());
    }
    Ok(output)
}

/// Substitute from either of two source sequences, then consume base values.
pub fn subs_list2<I1, I2, T>(
    substitutions1: &[Option<I1>],
    substitutions2: &[Option<I2>],
    source1: &[T],
    source2: &[T],
    base: impl IntoIterator<Item = T>,
) -> Result<Vec<T>, UtilError>
where
    I1: PyIndex,
    I2: PyIndex,
    T: Clone,
{
    if substitutions1.len() != substitutions2.len() {
        return Err(UtilError::assertion());
    }
    let mut base = base.into_iter();
    let mut output = Vec::with_capacity(substitutions1.len());
    for (substitution1, substitution2) in substitutions1.iter().zip(substitutions2) {
        if let Some(index) = substitution1 {
            let index = sequence_index(index, source1.len()).map_err(|failure| match failure {
                IndexFailure::Overflow => UtilError::index_overflow(),
                IndexFailure::OutOfRange => UtilError::index(),
            })?;
            output.push(source1[index].clone());
        } else if let Some(index) = substitution2 {
            let index = sequence_index(index, source2.len()).map_err(|failure| match failure {
                IndexFailure::Overflow => UtilError::index_overflow(),
                IndexFailure::OutOfRange => UtilError::index(),
            })?;
            output.push(source2[index].clone());
        } else {
            output.push(base.next().ok_or_else(UtilError::stop_iteration)?);
        }
    }
    if base.next().is_some() {
        return Err(UtilError::assertion());
    }
    Ok(output)
}

/// Concatenate nested iterables in encounter order.
pub fn concatenate<I, J, T>(sequences: I) -> Vec<T>
where
    I: IntoIterator<Item = J>,
    J: IntoIterator<Item = T>,
{
    sequences
        .into_iter()
        .flat_map(IntoIterator::into_iter)
        .collect()
}

/// Alias of [`concatenate`], matching the source `flatten = concatenate`.
pub use concatenate as flatten;

/// Split an iterator into subsequences of the requested lengths.
pub fn unflatten<N, I, T>(values: I, lengths: &[N]) -> Result<Vec<Vec<T>>, UtilError>
where
    N: PyIndex,
    I: IntoIterator<Item = T>,
{
    let mut values = values.into_iter();
    let mut output = Vec::with_capacity(lengths.len());
    for length in lengths {
        let mut remaining = length.to_bigint();
        let mut group = Vec::new();
        while remaining.sign() != Sign::Minus && remaining != BigInt::from(0_u8) {
            group.push(values.next().ok_or_else(UtilError::stop_iteration)?);
            remaining -= 1_u8;
        }
        output.push(group);
    }
    if values.next().is_some() {
        return Err(UtilError::assertion());
    }
    Ok(output)
}

/// Insert a value at a non-negative tuple position.
pub fn tuple_insert<N, T>(tuple: &[T], index: N, value: T) -> Result<Vec<T>, UtilError>
where
    N: PyIndex,
    T: Clone,
{
    let index_repr = index.source_repr();
    let index = index.to_bigint();
    let length = BigInt::from(tuple.len());
    if index.sign() == Sign::Minus || index > length {
        return Err(UtilError::tuple_assertion(&index_repr, tuple.len()));
    }
    let index = usize::try_from(&index).expect("validated tuple insertion index fits usize");
    let mut output = Vec::with_capacity(tuple.len() + 1);
    output.extend_from_slice(&tuple[..index]);
    output.push(value);
    output.extend_from_slice(&tuple[index..]);
    Ok(output)
}

/// Delete a value at a non-negative tuple position.
pub fn tuple_delete<N, T>(tuple: &[T], index: N) -> Result<Vec<T>, UtilError>
where
    N: PyIndex,
    T: Clone,
{
    let index_repr = index.source_repr();
    let index = index.to_bigint();
    let length = BigInt::from(tuple.len());
    if index.sign() == Sign::Minus || index >= length {
        return Err(UtilError::tuple_assertion(&index_repr, tuple.len()));
    }
    let index = usize::try_from(&index).expect("validated tuple deletion index fits usize");
    let mut output = Vec::with_capacity(tuple.len() - 1);
    output.extend_from_slice(&tuple[..index]);
    output.extend_from_slice(&tuple[index + 1..]);
    Ok(output)
}

/// Replace a value at a non-negative tuple position.
pub fn tuple_update<N, T>(tuple: &[T], index: N, value: T) -> Result<Vec<T>, UtilError>
where
    N: PyIndex,
    T: Clone,
{
    let index_repr = index.source_repr();
    let index = index.to_bigint();
    let length = BigInt::from(tuple.len());
    if index.sign() == Sign::Minus || index >= length {
        return Err(UtilError::tuple_assertion(&index_repr, tuple.len()));
    }
    let index = usize::try_from(&index).expect("validated tuple update index fits usize");
    let mut output = tuple.to_vec();
    output[index] = value;
    Ok(output)
}

/// Return the mathematical ceiling of `x / y` without floating-point loss.
pub fn ceil_of_ratio<X, Y>(x: X, y: Y) -> Result<BigInt, UtilError>
where
    X: PyIndex,
    Y: PyIndex,
{
    let x = x.to_bigint();
    let y = y.to_bigint();
    if y == BigInt::from(0_u8) {
        return Err(UtilError::zero_division());
    }
    let mut quotient = &x / &y;
    if &x % &y != BigInt::from(0_u8) && x.sign() == y.sign() {
        quotient += 1_u8;
    }
    Ok(quotient)
}

/// Node adapter for [`toposort`], mirroring `jaxlib_utils.topological_sort(..., "parents")`.
pub trait ToposortNode: Clone {
    type Id: Eq + Hash;

    fn toposort_id(&self) -> Self::Id;
    fn toposort_parents(&self) -> Vec<Self>;
}

/// Topologically sort reachable nodes from `end_nodes` in exact `jaxlib` order.
pub fn toposort<N: ToposortNode>(end_nodes_iterable: impl IntoIterator<Item = N>) -> Vec<N> {
    let mut end_nodes = Vec::new();
    let mut seen = HashSet::new();
    for node in end_nodes_iterable {
        if seen.insert(node.toposort_id()) {
            end_nodes.push(node);
        }
    }

    let mut sorted_nodes = Vec::new();
    if end_nodes.is_empty() {
        return sorted_nodes;
    }

    let mut stack = end_nodes.clone();
    let mut child_counts: HashMap<N::Id, usize> = HashMap::new();
    while let Some(node) = stack.pop() {
        let id = node.toposort_id();
        let count = child_counts.entry(id).or_insert(0);
        if *count == 0 {
            for parent in node.toposort_parents() {
                stack.push(parent);
            }
        }
        *child_counts
            .get_mut(&node.toposort_id())
            .expect("node inserted into child_counts") += 1;
    }

    for node in &end_nodes {
        if let Some(count) = child_counts.get_mut(&node.toposort_id()) {
            *count -= 1;
        }
    }

    let mut childless_nodes = Vec::with_capacity(end_nodes.len());
    for node in &end_nodes {
        if child_counts[&node.toposort_id()] == 0 {
            childless_nodes.push(node.clone());
        }
    }

    while let Some(node) = childless_nodes.pop() {
        let parents = node.toposort_parents();
        sorted_nodes.push(node);
        for parent in parents {
            let count = child_counts
                .get_mut(&parent.toposort_id())
                .expect("parent visited during counting");
            if *count == 1 {
                childless_nodes.push(parent);
            } else {
                *count -= 1;
            }
        }
    }

    sorted_nodes.reverse();
    sorted_nodes
}
