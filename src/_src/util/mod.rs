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

use crate::_src::config::{NativeConfigProvider, State};
use crate::_src::core::{
    CoreIrValue, ShapeDimensionInput, ShapeIndexError, SourceError, SourceErrorClass, dataclass,
};
use crate::_src::custom_api_util::{ClassIdentity, ClassToken};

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
            crate::_src::deprecations::python_repr(name)
        ),
    ))
}

/// Reject source attribute deletion with Python-compatible field spelling.
pub fn immutable_delattr(name: &str) -> Result<(), SourceError> {
    Err(SourceError::new(
        SourceErrorClass::AttributeError,
        format!(
            "cannot delete field {}",
            crate::_src::deprecations::python_repr(name)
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
            crate::_src::core::SourceErrorClass::AssertionError,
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
    pub fn source_class(&self) -> Option<crate::_src::core::SourceErrorClass> {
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

/// Format a slice using Python's tuple spelling (`()`, `(0,)`, `(0, 0)`).
pub(crate) fn python_tuple<T: fmt::Display>(items: &[T]) -> String {
    match items {
        [] => "()".to_owned(),
        [single] => format!("({single},)"),
        items => format!(
            "({})",
            items
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

mod hashable;
mod py_args;
mod wraps_axis;

pub use self::hashable::*;
pub use self::py_args::*;
pub use self::wraps_axis::*;
use self::wraps_axis::{IndexFailure, sequence_index, slice_endpoint};
