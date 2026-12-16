//! Effect values and effect-type registries.
//!
//! This is the Rust counterpart of `jax._src.effects`.  The source module is
//! deliberately small: an effect is a marker object, while the registries
//! record which effect *types* are accepted by each interpreter.  Rust does
//! not have Python's class inheritance or heterogeneous `set[Effect]` type,
//! so this module provides [`EffectValue`] as the type-erased set element and
//! [`Effect::is_instance_of`] as the explicit inheritance hook.

use std::any::{Any, TypeId};
use std::cmp::Ordering;
use std::collections::{HashSet, hash_map::DefaultHasher};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use num_bigint::BigInt;

use super::core::{GenericEffect, SourceError, SourceErrorClass, Var};
use super::custom_api_util::ClassIdentity;

/// A marker for a side effect.
///
/// The default equality policy is object identity, matching the empty Python
/// base class (`class Effect: ...`).  Implementors that are value objects can
/// override [`Effect::value_eq`] and [`Effect::value_hash`].  In particular,
/// this avoids accidentally making every unit-like effect equal merely by
/// deriving `Eq` on a marker struct.
pub trait Effect: Any + fmt::Debug + Send + Sync {
    /// Compare two values with this value's source-defined equality policy.
    /// Returning `false` retains [`EffectValue`]'s identity policy.
    fn value_eq(&self, _other: &dyn Effect) -> bool {
        false
    }

    /// Return a hash for a value-semantic effect. `None` retains identity
    /// hashing in [`EffectValue`].
    fn value_hash(&self) -> Option<u64> {
        None
    }

    /// Source equality, kept separate from Rust's collection-safe equality.
    fn source_eq(&self, other: &dyn Effect) -> bool {
        self.value_eq(other)
    }

    /// Optional source hash projection. `None` uses the concrete type ID and
    /// value hash; marker effects fall back to object identity.
    fn source_hash(&self) -> Option<u64> {
        None
    }

    /// Dynamic access for effects whose input is an integer invar position.
    ///
    /// The source models these as `JaxprInputEffect` subclasses whose `input`
    /// is a position; this exposes such an effect as its existing
    /// [`JaxprInputEffectClass`] so
    /// [`crate::_src::core::resolve_input_effects`] can resolve it without
    /// knowing the concrete type.
    fn jaxpr_input_atom_effect(&self) -> Option<&dyn JaxprInputEffectClass<Input = usize>> {
        None
    }

    /// Dynamic access for effects whose input is a Jaxpr variable.
    ///
    /// `positional_effects` and `subst_input_effects` rewrite variable inputs,
    /// so they need the same object-safe access for `Input = Var`.
    fn jaxpr_input_effect_var(&self) -> Option<&dyn JaxprInputEffectClass<Input = Var>> {
        None
    }

    /// Return whether this value is an instance of a registered effect type.
    /// Implementors representing a Python-derived class should report their
    /// base type IDs here, preserving `isinstance` rather than only exact
    /// `TypeId` matching.
    fn is_instance_of(&self, effect_type: TypeId) -> bool {
        self.type_id() == effect_type
    }
}

/// A cloneable, hashable type-erased effect value.
///
/// Cloning preserves identity for marker effects (the two values point at the
/// same allocation), while value effects such as [`ErrorEffect`] compare by
/// their fields.  Use this wrapper for heterogeneous effect collections.
pub struct EffectValue(Arc<dyn Effect>);

impl EffectValue {
    /// Erase a concrete effect without changing its equality policy.
    pub fn new<E: Effect>(effect: E) -> Self {
        Self(Arc::new(effect))
    }

    /// Borrow the underlying dynamic effect.
    pub fn as_effect(&self) -> &dyn Effect {
        self.0.as_ref()
    }

    /// Test whether this value is an instance of `E` (or a declared base).
    pub fn is_instance_of<E: Effect>(&self) -> bool {
        self.0.is_instance_of(TypeId::of::<E>())
    }

    /// Downcast a value to a concrete effect type.
    pub fn downcast_ref<E: Effect>(&self) -> Option<&E> {
        (self.0.as_ref() as &dyn Any).downcast_ref::<E>()
    }

    /// Return the source-style class-sensitive hash projection.
    ///
    /// This is separate from [`Hash`]: Python's `JaxprInputEffect`
    /// subclasses include their concrete class in `__hash__` even though
    /// inherited equality compares only `input`. Rust collections cannot
    /// safely implement that combination, so callers needing source
    /// serialization/debug compatibility can request this projection.
    pub fn source_hash(&self) -> u64 {
        if let Some(source_hash) = self.0.source_hash() {
            source_hash
        } else if let Some(value_hash) = self.0.value_hash() {
            stable_hash(&(self.0.as_ref().type_id(), value_hash))
        } else {
            stable_hash(&(Arc::as_ptr(&self.0) as *const () as usize))
        }
    }

    /// Compare values using the source equality policy.
    pub fn source_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || self.0.source_eq(other.0.as_ref())
            || other.0.source_eq(self.0.as_ref())
    }
}

impl Clone for EffectValue {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl PartialEq for EffectValue {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || self.0.value_eq(other.0.as_ref())
            || other.0.value_eq(self.0.as_ref())
    }
}

impl Eq for EffectValue {}

impl Hash for EffectValue {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if let Some(value_hash) = self.0.value_hash() {
            value_hash.hash(state);
        } else {
            // A default Effect is object-identity based.  Convert the fat
            // pointer to its data pointer before hashing its address.
            let address = Arc::as_ptr(&self.0) as *const () as usize;
            address.hash(state);
        }
    }
}

impl fmt::Debug for EffectValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl fmt::Display for EffectValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

/// Convert concrete effects into heterogeneous set elements.
pub trait IntoEffectValue {
    fn into_effect_value(self) -> EffectValue;
}

impl IntoEffectValue for EffectValue {
    fn into_effect_value(self) -> EffectValue {
        self
    }
}

impl<E: Effect> IntoEffectValue for E {
    fn into_effect_value(self) -> EffectValue {
        EffectValue::new(self)
    }
}

/// A set of registered effect classes.
///
/// The set is internally synchronized because the upstream registries are
/// process-global mutable sets.  `initial` supports the source-defined
/// registrations of [`ErrorEffect`] without requiring mutable static
/// initialization.
pub struct EffectTypeSet {
    initial: &'static [TypeId],
    effect_types: OnceLock<Mutex<HashSet<TypeId>>>,
}

impl EffectTypeSet {
    /// Create an empty registry.
    pub const fn new() -> Self {
        Self {
            initial: &[],
            effect_types: OnceLock::new(),
        }
    }

    const fn with_initial(initial: &'static [TypeId]) -> Self {
        Self {
            initial,
            effect_types: OnceLock::new(),
        }
    }

    fn types(&self) -> &Mutex<HashSet<TypeId>> {
        self.effect_types
            .get_or_init(|| Mutex::new(self.initial.iter().copied().collect()))
    }

    /// Add a concrete effect type to this registry.
    pub fn add_type<E: Effect>(&self) {
        self.add_type_id(TypeId::of::<E>());
    }

    /// Add a type ID, useful to register a base class for a derived effect.
    pub fn add_type_id(&self, effect_type: TypeId) {
        self.types()
            .lock()
            .expect("effect type registry lock poisoned")
            .insert(effect_type);
    }

    /// Test Python-like `isinstance(effect, registered_type)` membership.
    pub fn contains<E: EffectLike>(&self, effect: &E) -> bool {
        effect.matches_effect_types(self)
    }

    /// Filter a heterogeneous collection to registered effects.
    pub fn filter_in<I, E>(&self, effects: I) -> Vec<EffectValue>
    where
        I: IntoIterator<Item = E>,
        E: IntoEffectValue,
    {
        effects
            .into_iter()
            .map(IntoEffectValue::into_effect_value)
            .filter(|effect| self.contains(effect))
            .collect()
    }

    /// Filter a heterogeneous collection to unregistered effects.
    pub fn filter_not_in<I, E>(&self, effects: I) -> Vec<EffectValue>
    where
        I: IntoIterator<Item = E>,
        E: IntoEffectValue,
    {
        effects
            .into_iter()
            .map(IntoEffectValue::into_effect_value)
            .filter(|effect| !self.contains(effect))
            .collect()
    }

    /// Number of explicitly registered type IDs.
    pub fn len(&self) -> usize {
        self.types()
            .lock()
            .expect("effect type registry lock poisoned")
            .len()
    }

    /// Whether no type IDs are registered.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for EffectTypeSet {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for EffectTypeSet {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EffectTypeSet")
            .field("registered_types", &self.len())
            .finish()
    }
}

/// The effect-side of [`EffectTypeSet::contains`], implemented for concrete
/// effects and erased values alike.
pub trait EffectLike {
    fn matches_effect_types(&self, registry: &EffectTypeSet) -> bool;
}

impl<E: ?Sized + Effect> EffectLike for E {
    fn matches_effect_types(&self, registry: &EffectTypeSet) -> bool {
        let types = registry
            .types()
            .lock()
            .expect("effect type registry lock poisoned")
            .iter()
            .copied()
            .collect::<Vec<_>>();
        types
            .iter()
            .any(|effect_type| self.is_instance_of(*effect_type))
    }
}

impl EffectLike for EffectValue {
    fn matches_effect_types(&self, registry: &EffectTypeSet) -> bool {
        self.as_effect().matches_effect_types(registry)
    }
}

/// Classes of failures raised by an owner-backed symbolic dimension.
///
/// This mirrors the small error boundary needed by `core` without making
/// `effects` depend on that higher-level module.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum DimensionOwnerErrorClass {
    TypeError,
    JaxTypeError,
    ConcretizationTypeError,
    TracerIntegerConversionError,
    AttributeError,
    ProviderError,
    AssertionError,
}

impl DimensionOwnerErrorClass {
    pub const fn is_type_error(self) -> bool {
        matches!(
            self,
            Self::TypeError
                | Self::JaxTypeError
                | Self::ConcretizationTypeError
                | Self::TracerIntegerConversionError
        )
    }
}

/// A protocol failure raised by an owner-backed dimension value.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DimensionOwnerError {
    pub class: DimensionOwnerErrorClass,
    pub message: String,
}

impl DimensionOwnerError {
    pub fn new(class: DimensionOwnerErrorClass, message: impl Into<String>) -> Self {
        Self {
            class,
            message: message.into(),
        }
    }
}

impl fmt::Display for DimensionOwnerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for DimensionOwnerError {}

/// Behavior retained by an owner-backed source dimension.
///
/// The owner is deliberately typed and behavior-bearing: canonicalization may
/// return it after a failed `__index__` probe, and a later canonicalization of
/// that returned value must call these same methods again. `source_repr` is
/// diagnostics only; it never participates in equality or hashing.
pub trait DimensionOwner: Any + fmt::Debug + Send + Sync {
    fn as_any(&self) -> &dyn Any;

    fn source_index(&self) -> Result<BigInt, DimensionOwnerError>;
    fn symbolic_dimension(&self) -> Result<bool, DimensionOwnerError>;
    fn tracer_concrete_state(&self) -> Result<Option<bool>, DimensionOwnerError>;

    /// Source type markers used by the invalid-shape JIT hint.
    fn is_tracer(&self) -> bool {
        false
    }

    fn is_shaped_array(&self) -> bool {
        false
    }

    fn class_identity(&self) -> ClassIdentity {
        ClassIdentity::Native(self.type_id())
    }

    fn value_eq(&self, other: &dyn DimensionOwner) -> bool;
    fn value_hash(&self) -> u64;
    fn source_repr(&self) -> String;

    fn origin_msg(&self) -> Option<String> {
        None
    }

    /// Fallible form used when the source performs a separate origin lookup.
    /// The compatibility accessor above remains available for simple owners.
    fn origin_msg_result(&self) -> Result<Option<String>, DimensionOwnerError> {
        Ok(self.origin_msg())
    }

    /// Model the source `hasattr` lookup separately from invoking the hook.
    fn origin_msg_lookup(&self) -> Result<bool, DimensionOwnerError> {
        Ok(false)
    }

    fn shaped_array_state(&self) -> Result<bool, DimensionOwnerError> {
        Ok(self.is_shaped_array())
    }
}

/// An owned, behavior-bearing source dimension retained in [`ShapeDim`].
#[derive(Clone)]
pub struct OwnedDimensionValue(Arc<dyn DimensionOwner>);

impl OwnedDimensionValue {
    pub fn new<T>(value: T) -> Self
    where
        T: DimensionOwner + 'static,
    {
        Self(Arc::new(value))
    }

    pub fn from_arc(value: Arc<dyn DimensionOwner>) -> Self {
        Self(value)
    }

    pub fn owner(&self) -> &(dyn DimensionOwner + 'static) {
        self.0.as_ref()
    }

    /// Clone the retained owner handle without exposing a lossy projection.
    pub fn owner_arc(&self) -> Arc<dyn DimensionOwner> {
        Arc::clone(&self.0)
    }

    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub fn downcast_ref<T: DimensionOwner + 'static>(&self) -> Option<&T> {
        self.0.as_any().downcast_ref::<T>()
    }

    pub fn class_identity(&self) -> ClassIdentity {
        self.0.class_identity()
    }

    /// Source value equality is intentionally separate from pointer identity.
    pub fn source_eq(&self, other: &Self) -> bool {
        self.ptr_eq(other)
            || (self.class_identity() == other.class_identity()
                && self.0.value_eq(other.0.as_ref()))
    }
}

impl PartialEq for OwnedDimensionValue {
    fn eq(&self, other: &Self) -> bool {
        self.source_eq(other)
    }
}

impl Eq for OwnedDimensionValue {}

impl Hash for OwnedDimensionValue {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.class_identity().hash(state);
        self.0.value_hash().hash(state);
    }
}

impl fmt::Debug for OwnedDimensionValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0.source_repr())
    }
}

impl fmt::Display for OwnedDimensionValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0.source_repr())
    }
}

/// A shape dimension, including arbitrary-precision, named metadata, and
/// behavior-bearing owner dimensions.
#[derive(Clone)]
pub enum ShapeDim {
    Integer(BigInt),
    Symbolic(String),
    Owned(OwnedDimensionValue),
}

impl PartialEq for ShapeDim {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Integer(left), Self::Integer(right)) => left == right,
            (Self::Symbolic(left), Self::Symbolic(right)) => left == right,
            (Self::Owned(left), Self::Owned(right)) => left == right,
            _ => false,
        }
    }
}

impl Eq for ShapeDim {}

impl Hash for ShapeDim {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Integer(value) => {
                0_u8.hash(state);
                value.hash(state);
            }
            Self::Symbolic(value) => {
                1_u8.hash(state);
                value.hash(state);
            }
            Self::Owned(value) => {
                2_u8.hash(state);
                value.hash(state);
            }
        }
    }
}

impl fmt::Debug for ShapeDim {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Integer(value) => formatter.debug_tuple("Integer").field(value).finish(),
            Self::Symbolic(value) => formatter.debug_tuple("Symbolic").field(value).finish(),
            Self::Owned(value) => formatter.debug_tuple("Owned").field(value).finish(),
        }
    }
}

impl From<BigInt> for ShapeDim {
    fn from(value: BigInt) -> Self {
        Self::Integer(value)
    }
}

impl From<usize> for ShapeDim {
    fn from(value: usize) -> Self {
        Self::Integer(BigInt::from(value))
    }
}

impl From<u64> for ShapeDim {
    fn from(value: u64) -> Self {
        Self::Integer(BigInt::from(value))
    }
}

impl From<i64> for ShapeDim {
    fn from(value: i64) -> Self {
        Self::Integer(BigInt::from(value))
    }
}

impl From<i32> for ShapeDim {
    fn from(value: i32) -> Self {
        Self::Integer(BigInt::from(value))
    }
}

impl From<i128> for ShapeDim {
    fn from(value: i128) -> Self {
        Self::Integer(BigInt::from(value))
    }
}

impl From<u128> for ShapeDim {
    fn from(value: u128) -> Self {
        Self::Integer(BigInt::from(value))
    }
}

impl From<String> for ShapeDim {
    fn from(value: String) -> Self {
        Self::Symbolic(value)
    }
}

impl From<&str> for ShapeDim {
    fn from(value: &str) -> Self {
        Self::Symbolic(value.to_owned())
    }
}

/// A typed displayable value retained for dataclass equality/hash while its
/// string projection is used by source ordering keys.
trait TypedValue: Any + fmt::Debug + Send + Sync {
    fn value_eq(&self, other: &dyn TypedValue) -> bool;
    fn value_hash(&self) -> u64;
    fn display(&self) -> String;
}

impl<T> TypedValue for T
where
    T: Any + fmt::Debug + fmt::Display + Eq + Hash + Send + Sync,
{
    fn value_eq(&self, other: &dyn TypedValue) -> bool {
        (other as &dyn Any)
            .downcast_ref::<Self>()
            .is_some_and(|other| self == other)
    }

    fn value_hash(&self) -> u64 {
        stable_hash(&(TypeId::of::<Self>(), self))
    }

    fn display(&self) -> String {
        self.to_string()
    }
}

#[derive(Clone)]
struct DynamicTypedValue(Arc<dyn TypedValue>);

impl DynamicTypedValue {
    fn new<T>(value: T) -> Self
    where
        T: Any + fmt::Debug + fmt::Display + Eq + Hash + Send + Sync,
    {
        Self(Arc::new(value))
    }

    fn display(&self) -> String {
        self.0.display()
    }
}

impl PartialEq for DynamicTypedValue {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || self.0.value_eq(other.0.as_ref())
            || other.0.value_eq(self.0.as_ref())
    }
}

impl Eq for DynamicTypedValue {}

impl Hash for DynamicTypedValue {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.value_hash().hash(state);
    }
}

impl fmt::Debug for DynamicTypedValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.display())
    }
}

impl fmt::Display for DynamicTypedValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.display())
    }
}

/// An error-type value retaining typed equality/hash and a display projection.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ErrorType(DynamicTypedValue);

impl ErrorType {
    pub fn new<T>(value: T) -> Self
    where
        T: Any + fmt::Debug + fmt::Display + Eq + Hash + Send + Sync,
    {
        Self(DynamicTypedValue::new(value))
    }

    pub fn from_type<T: 'static>() -> Self {
        Self::new(TypeIdentity {
            type_id: TypeId::of::<T>(),
            name: std::any::type_name::<T>(),
        })
    }

    pub fn display(&self) -> String {
        self.0.display()
    }
}

#[derive(Debug, Eq, Hash, PartialEq)]
struct TypeIdentity {
    type_id: TypeId,
    name: &'static str,
}

impl fmt::Display for TypeIdentity {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name)
    }
}

/// A dtype value retaining typed equality/hash and a string ordering
/// projection.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct DtypeValue(DynamicTypedValue);

impl DtypeValue {
    pub fn new<T>(value: T) -> Self
    where
        T: Any + fmt::Debug + fmt::Display + Eq + Hash + Send + Sync,
    {
        Self(DynamicTypedValue::new(value))
    }

    pub fn display(&self) -> String {
        self.0.display()
    }
}

impl From<String> for DtypeValue {
    fn from(value: String) -> Self {
        Self::new(value)
    }
}

impl From<&str> for DtypeValue {
    fn from(value: &str) -> Self {
        Self::new(value.to_owned())
    }
}

/// Shape and dtype metadata used in an [`ErrorEffect`] ordering key.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ShapeDtype {
    pub shape: Vec<ShapeDim>,
    pub dtype: DtypeValue,
}

impl ShapeDtype {
    pub fn new<S, D>(shape: S, dtype: D) -> Self
    where
        S: IntoIterator,
        S::Item: Into<ShapeDim>,
        D: Into<DtypeValue>,
    {
        Self {
            shape: shape.into_iter().map(Into::into).collect(),
            dtype: dtype.into(),
        }
    }
}

impl<D, I> From<(I, D)> for ShapeDtype
where
    I: IntoIterator,
    I::Item: Into<ShapeDim>,
    D: Into<DtypeValue>,
{
    fn from((shape, dtype): (I, D)) -> Self {
        Self::new(shape, dtype)
    }
}

/// An effect emitted by checkify-like error checking.
#[derive(Clone, Eq, Hash, PartialEq)]
pub struct ErrorEffect {
    pub error_type: ErrorType,
    pub shape_dtypes: Vec<ShapeDtype>,
}

impl ErrorEffect {
    /// Construct an error effect from a displayable error type and metadata.
    pub fn new<E, S, I>(error_type: E, shape_dtypes: I) -> Self
    where
        E: Any + fmt::Debug + fmt::Display + Eq + Hash + Send + Sync,
        S: Into<ShapeDtype>,
        I: IntoIterator<Item = S>,
    {
        Self {
            error_type: ErrorType::new(error_type),
            shape_dtypes: shape_dtypes.into_iter().map(Into::into).collect(),
        }
    }

    /// Construct an error effect using Rust's fully-qualified type name.
    pub fn from_type<E, S, I>(shape_dtypes: I) -> Self
    where
        E: 'static,
        S: Into<ShapeDtype>,
        I: IntoIterator<Item = S>,
    {
        Self {
            error_type: ErrorType::from_type::<E>(),
            shape_dtypes: shape_dtypes.into_iter().map(Into::into).collect(),
        }
    }

    /// The exact source comparison projection. Symbolic dimensions remain
    /// provider-active: unequal symbolic values do not receive an invented
    /// lexical ordering.
    pub fn source_cmp(&self, other: &Self) -> Result<Ordering, SourceCompareError> {
        self.source_cmp_with(other, &DefaultShapeComparisonProvider)
    }

    /// Compare with an owner-provided shape comparator.
    pub fn source_cmp_with<P: ShapeComparisonProvider>(
        &self,
        other: &Self,
        provider: &P,
    ) -> Result<Ordering, SourceCompareError> {
        // The Python `unpack` helper eagerly builds the complete left key and
        // then the complete right key before tuple comparison. In particular,
        // display hooks run even when an earlier tuple component differs.
        let left = self.source_projection(provider)?;
        let right = other.source_projection(provider)?;
        let error_order = left.error_type.cmp(&right.error_type);
        if error_order != Ordering::Equal {
            return Ok(error_order);
        }
        compare_shape_dtypes(&left.shape_dtypes, &right.shape_dtypes, provider)
    }

    fn source_projection<P: ShapeComparisonProvider>(
        &self,
        provider: &P,
    ) -> Result<ErrorEffectProjection<'_>, SourceCompareError> {
        let error_type = provider.error_type_display(&self.error_type)?;
        let mut shape_dtypes = Vec::with_capacity(self.shape_dtypes.len());
        for shape_dtype in &self.shape_dtypes {
            shape_dtypes.push(ShapeDtypeProjection {
                shape: &shape_dtype.shape,
                dtype: provider.dtype_display(&shape_dtype.dtype)?,
            });
        }
        Ok(ErrorEffectProjection {
            error_type,
            shape_dtypes,
        })
    }
}

impl fmt::Debug for ErrorEffect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ErrorEffect")
            .field("error_type", &self.error_type.display())
            .field("shape_dtypes", &self.shape_dtypes)
            .finish()
    }
}

impl fmt::Display for ErrorEffect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "ErrorEffect({}, {:?})",
            self.error_type.display(),
            self.shape_dtypes
        )
    }
}

impl ErrorEffect {
    /// `functools.total_ordering`'s source-derived comparisons.
    pub fn source_eq(&self, other: &Self) -> bool {
        self == other
    }

    pub fn source_lt(&self, other: &Self) -> Result<bool, SourceCompareError> {
        self.source_lt_with(other, &DefaultShapeComparisonProvider)
    }

    pub fn source_le(&self, other: &Self) -> Result<bool, SourceCompareError> {
        self.source_le_with(other, &DefaultShapeComparisonProvider)
    }

    pub fn source_gt(&self, other: &Self) -> Result<bool, SourceCompareError> {
        self.source_gt_with(other, &DefaultShapeComparisonProvider)
    }

    pub fn source_ge(&self, other: &Self) -> Result<bool, SourceCompareError> {
        self.source_ge_with(other, &DefaultShapeComparisonProvider)
    }

    pub fn source_lt_with<P: ShapeComparisonProvider>(
        &self,
        other: &Self,
        provider: &P,
    ) -> Result<bool, SourceCompareError> {
        Ok(self.source_cmp_with(other, provider)? == Ordering::Less)
    }

    pub fn source_le_with<P: ShapeComparisonProvider>(
        &self,
        other: &Self,
        provider: &P,
    ) -> Result<bool, SourceCompareError> {
        Ok(self.source_lt_with(other, provider)? || self.source_eq(other))
    }

    pub fn source_gt_with<P: ShapeComparisonProvider>(
        &self,
        other: &Self,
        provider: &P,
    ) -> Result<bool, SourceCompareError> {
        Ok(!self.source_lt_with(other, provider)? && !self.source_eq(other))
    }

    pub fn source_ge_with<P: ShapeComparisonProvider>(
        &self,
        other: &Self,
        provider: &P,
    ) -> Result<bool, SourceCompareError> {
        Ok(!self.source_lt_with(other, provider)?)
    }
}

/// A symbolic shape comparison needs a future owner-provided comparator.
#[derive(Clone, Debug)]
pub enum SourceCompareError {
    SymbolicShapeComparisonUnavailable,
    Source(Arc<SourceError>),
}

impl SourceCompareError {
    pub fn source_class(&self) -> Option<SourceErrorClass> {
        match self {
            Self::SymbolicShapeComparisonUnavailable => None,
            Self::Source(error) => Some(error.class),
        }
    }

    pub fn cause(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::SymbolicShapeComparisonUnavailable => None,
            Self::Source(error) => error.cause(),
        }
    }
}

impl PartialEq for SourceCompareError {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::SymbolicShapeComparisonUnavailable,
                Self::SymbolicShapeComparisonUnavailable,
            ) => true,
            (Self::Source(left), Self::Source(right)) => Arc::ptr_eq(left, right),
            _ => false,
        }
    }
}

impl Eq for SourceCompareError {}

impl From<SourceError> for SourceCompareError {
    fn from(error: SourceError) -> Self {
        Self::Source(Arc::new(error))
    }
}

/// Provider contract for symbolic/future shape comparison.
pub trait ShapeComparisonProvider {
    /// Fallible source `str(error_type)` projection. The default retains the
    /// existing infallible Rust Display boundary.
    fn error_type_display(&self, value: &ErrorType) -> Result<String, SourceCompareError> {
        Ok(value.display())
    }

    /// Fallible source `str(dtype)` projection. The default retains the
    /// existing infallible Rust Display boundary.
    fn dtype_display(&self, value: &DtypeValue) -> Result<String, SourceCompareError> {
        Ok(value.display())
    }

    fn compare_shape(
        &self,
        left: &[ShapeDim],
        right: &[ShapeDim],
    ) -> Result<Ordering, SourceCompareError>;
}

struct DefaultShapeComparisonProvider;

impl ShapeComparisonProvider for DefaultShapeComparisonProvider {
    fn compare_shape(
        &self,
        left: &[ShapeDim],
        right: &[ShapeDim],
    ) -> Result<Ordering, SourceCompareError> {
        for (left, right) in left.iter().zip(right) {
            let ordering = match (left, right) {
                (ShapeDim::Integer(left), ShapeDim::Integer(right)) => left.cmp(right),
                (ShapeDim::Symbolic(left), ShapeDim::Symbolic(right)) if left == right => {
                    Ordering::Equal
                }
                (ShapeDim::Owned(left), ShapeDim::Owned(right)) if left.source_eq(right) => {
                    Ordering::Equal
                }
                _ => return Err(SourceCompareError::SymbolicShapeComparisonUnavailable),
            };
            if ordering != Ordering::Equal {
                return Ok(ordering);
            }
        }
        Ok(left.len().cmp(&right.len()))
    }
}

fn compare_shape_dtypes(
    left: &[ShapeDtypeProjection<'_>],
    right: &[ShapeDtypeProjection<'_>],
    provider: &impl ShapeComparisonProvider,
) -> Result<Ordering, SourceCompareError> {
    for (left, right) in left.iter().zip(right) {
        let shape_order = provider.compare_shape(left.shape, right.shape)?;
        if shape_order != Ordering::Equal {
            return Ok(shape_order);
        }
        let dtype_order = left.dtype.cmp(&right.dtype);
        if dtype_order != Ordering::Equal {
            return Ok(dtype_order);
        }
    }
    Ok(left.len().cmp(&right.len()))
}

struct ErrorEffectProjection<'a> {
    error_type: String,
    shape_dtypes: Vec<ShapeDtypeProjection<'a>>,
}

struct ShapeDtypeProjection<'a> {
    shape: &'a [ShapeDim],
    dtype: String,
}

/// Sort with the default source shape comparator.
pub fn source_sort(effects: &mut [ErrorEffect]) -> Result<(), SourceCompareError> {
    source_sort_with(effects, &DefaultShapeComparisonProvider)
}

/// Stable, fallible source sort using an owner-provided shape comparator.
/// Equal source keys retain their input order. If a provider reports an error,
/// the prefix of the slice already processed may have been rearranged.
pub fn source_sort_with<P: ShapeComparisonProvider>(
    effects: &mut [ErrorEffect],
    provider: &P,
) -> Result<(), SourceCompareError> {
    for index in 1..effects.len() {
        let mut position = index;
        while position > 0 {
            let ordering = effects[position - 1].source_cmp_with(&effects[position], provider)?;
            if ordering == Ordering::Greater {
                effects.swap(position - 1, position);
                position -= 1;
            } else {
                break;
            }
        }
    }
    Ok(())
}

impl Effect for ErrorEffect {
    fn value_eq(&self, other: &dyn Effect) -> bool {
        (other as &dyn Any)
            .downcast_ref::<Self>()
            .is_some_and(|other| self == other)
    }

    fn value_hash(&self) -> Option<u64> {
        Some(stable_hash(self))
    }
}

/// An effect associated with a Jaxpr input.
///
/// `I` deliberately remains generic: it can be an integer abstract-eval
/// position today or a future `core::Var` adapter once that module exists.
#[derive(Clone)]
pub struct JaxprInputEffect<I> {
    pub input: I,
}

impl<I> JaxprInputEffect<I> {
    pub fn new(input: I) -> Self {
        Self { input }
    }

    /// Replace the associated input while retaining this concrete effect
    /// class, matching the source's `self.__class__(input)` behavior.
    pub fn replace(&self, input: I) -> Self {
        Self { input }
    }
}

impl<I: fmt::Debug> fmt::Debug for JaxprInputEffect<I> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("JaxprInputEffect")
            .field(&self.input)
            .finish()
    }
}

impl<I: fmt::Debug> fmt::Display for JaxprInputEffect<I> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "JaxprInputEffect({:?})", self.input)
    }
}

impl<I: PartialEq> PartialEq for JaxprInputEffect<I> {
    fn eq(&self, other: &Self) -> bool {
        self.input == other.input
    }
}

impl<I: Eq> Eq for JaxprInputEffect<I> {}

impl<I: Hash> Hash for JaxprInputEffect<I> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        // The Python subclass hash includes the subclass, but its inherited
        // equality compares only `input`.  Hashing only the input is the safe
        // Rust-compatible adapter: equal values always hash equally.
        self.input.hash(state);
    }
}

impl<I> Effect for JaxprInputEffect<I>
where
    I: Any + Clone + Eq + Hash + fmt::Debug + Send + Sync,
{
    fn value_eq(&self, other: &dyn Effect) -> bool {
        (other as &dyn Any)
            .downcast_ref::<Self>()
            .is_some_and(|other| self.input == other.input)
    }

    fn value_hash(&self) -> Option<u64> {
        Some(stable_hash(&self.input))
    }

    fn source_hash(&self) -> Option<u64> {
        Some(stable_hash(&(TypeId::of::<Self>(), &self.input)))
    }
}

/// Protocol for concrete Jaxpr-input effect classes.
pub trait JaxprInputEffectClass: Effect {
    type Input: Any + Clone + Eq + Hash + fmt::Debug + Send + Sync;

    fn source_class_id(&self) -> TypeId;
    fn input(&self) -> &Self::Input;
    fn replace_input(&self, input: Self::Input) -> Self
    where
        Self: Sized;

    /// Resolves an integer-positioned input to the equation variable, keeping
    /// this effect's concrete source class, as `eff.replace(invar)` does.
    ///
    /// Inputs that are literals never reach this hook: the source drops those
    /// effects because `Literal` is unhashable, so only `Var` inputs are
    /// replaced. `None` means this class has no variable-input form, and
    /// `resolve_input_effects` rejects the resolution instead of guessing.
    fn with_input_var(&self, _var: &Var) -> Option<EffectValue> {
        None
    }

    /// Resolves a variable input to its invar position, keeping this effect's
    /// concrete source class, as `eff.replace(index)` does in `positional_effects`.
    ///
    /// `None` means this class cannot represent an integer input.
    fn with_input_index(&self, _index: usize) -> Option<EffectValue> {
        None
    }
}

impl<I> JaxprInputEffectClass for JaxprInputEffect<I>
where
    I: Any + Clone + Eq + Hash + fmt::Debug + Send + Sync,
{
    type Input = I;

    fn source_class_id(&self) -> TypeId {
        TypeId::of::<Self>()
    }

    fn input(&self) -> &Self::Input {
        &self.input
    }

    fn replace_input(&self, input: Self::Input) -> Self {
        self.replace(input)
    }
}

/// Concrete-class-preserving adapter for derived Jaxpr input effects.
#[derive(Clone)]
pub struct JaxprInputEffectAdapter<I> {
    pub input: I,
    source_class: TypeId,
}

impl<I: fmt::Debug> fmt::Debug for JaxprInputEffectAdapter<I> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("JaxprInputEffectAdapter")
            .field(&self.input)
            .field(&self.source_class)
            .finish()
    }
}

impl<I> JaxprInputEffectAdapter<I> {
    pub fn new<C: 'static>(input: I) -> Self {
        Self {
            input,
            source_class: TypeId::of::<C>(),
        }
    }

    pub fn replace(&self, input: I) -> Self {
        Self {
            input,
            source_class: self.source_class,
        }
    }
}

impl<I: PartialEq> PartialEq for JaxprInputEffectAdapter<I> {
    fn eq(&self, other: &Self) -> bool {
        self.input == other.input
    }
}

impl<I: Eq> Eq for JaxprInputEffectAdapter<I> {}

impl<I: Hash> Hash for JaxprInputEffectAdapter<I> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.input.hash(state);
    }
}

impl<I> Effect for JaxprInputEffectAdapter<I>
where
    I: Any + Clone + Eq + Hash + fmt::Debug + Send + Sync,
{
    fn value_eq(&self, other: &dyn Effect) -> bool {
        (other as &dyn Any)
            .downcast_ref::<Self>()
            .is_some_and(|other| self.input == other.input)
    }

    fn value_hash(&self) -> Option<u64> {
        Some(stable_hash(&self.input))
    }

    fn source_eq(&self, other: &dyn Effect) -> bool {
        self.value_eq(other)
            || (other as &dyn Any)
                .downcast_ref::<JaxprInputEffect<I>>()
                .is_some_and(|other| self.input == other.input)
    }

    fn source_hash(&self) -> Option<u64> {
        Some(stable_hash(&(self.source_class, &self.input)))
    }
}

impl<I> JaxprInputEffectClass for JaxprInputEffectAdapter<I>
where
    I: Any + Clone + Eq + Hash + fmt::Debug + Send + Sync,
{
    type Input = I;

    fn source_class_id(&self) -> TypeId {
        self.source_class
    }

    fn input(&self) -> &Self::Input {
        &self.input
    }

    fn replace_input(&self, input: Self::Input) -> Self {
        self.replace(input)
    }
}

fn stable_hash<T: Hash>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

/// Heterogeneous effects using Python's source hash buckets.
///
/// This is intentionally not a `HashSet<EffectValue>`.  JAX's
/// `JaxprInputEffect` equality can cross subclasses while its source hash
/// includes the concrete class, so a standard set would silently collapse or
/// retrieve values differently from Python.  The bucket key is the explicit
/// source hash and bucket membership uses [`EffectValue::source_eq`].
#[derive(Clone, Debug, Default)]
pub struct Effects {
    buckets: std::collections::HashMap<u64, Vec<EffectValue>>,
}

impl Effects {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert<E: IntoEffectValue>(&mut self, effect: E) -> bool {
        let effect = effect.into_effect_value();
        let bucket = self.buckets.entry(effect.source_hash()).or_default();
        if bucket.iter().any(|existing| existing.source_eq(&effect)) {
            false
        } else {
            bucket.push(effect);
            true
        }
    }

    pub fn contains<E: IntoEffectValue>(&self, effect: E) -> bool {
        let effect = effect.into_effect_value();
        self.buckets
            .get(&effect.source_hash())
            .is_some_and(|bucket| bucket.iter().any(|existing| existing.source_eq(&effect)))
    }

    pub fn len(&self) -> usize {
        self.buckets.values().map(Vec::len).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.buckets.values().all(Vec::is_empty)
    }

    pub fn iter(&self) -> impl Iterator<Item = &EffectValue> {
        self.buckets.values().flat_map(|bucket| bucket.iter())
    }
}

impl IntoIterator for Effects {
    type Item = EffectValue;
    type IntoIter = std::vec::IntoIter<EffectValue>;

    fn into_iter(self) -> Self::IntoIter {
        self.buckets
            .into_values()
            .flatten()
            .collect::<Vec<_>>()
            .into_iter()
    }
}

impl PartialEq for Effects {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().all(|effect| other.contains(effect.clone()))
    }
}

impl Eq for Effects {}

const ERROR_EFFECT_TYPE: TypeId = TypeId::of::<ErrorEffect>();
static ERROR_EFFECT_TYPES: &[TypeId] = &[ERROR_EFFECT_TYPE];
const GENERIC_EFFECT_TYPE: TypeId = TypeId::of::<GenericEffect>();
static ERROR_AND_GENERIC_EFFECT_TYPES: &[TypeId] = &[ERROR_EFFECT_TYPE, GENERIC_EFFECT_TYPE];

/// Empty effect collection, corresponding to Python's `frozenset()`.
#[allow(non_upper_case_globals)]
pub static no_effects: LazyLock<Effects> = LazyLock::new(Effects::new);

/// Effects whose execution must be token ordered.
#[allow(non_upper_case_globals)]
pub static ordered_effects: EffectTypeSet = EffectTypeSet::new();

/// Ordered effects that may be sharded across participating devices.
#[allow(non_upper_case_globals)]
pub static shardable_ordered_effects: EffectTypeSet = EffectTypeSet::new();

/// Effects with a lowering rule.
#[allow(non_upper_case_globals)]
pub static lowerable_effects: EffectTypeSet =
    EffectTypeSet::with_initial(ERROR_AND_GENERIC_EFFECT_TYPES);

/// Effects allowed through control-flow transformations.
#[allow(non_upper_case_globals)]
pub static control_flow_allowed_effects: EffectTypeSet =
    EffectTypeSet::with_initial(ERROR_AND_GENERIC_EFFECT_TYPES);

/// Effects allowed through custom derivative transformations.
#[allow(non_upper_case_globals)]
pub static custom_derivatives_allowed_effects: EffectTypeSet =
    EffectTypeSet::with_initial(ERROR_AND_GENERIC_EFFECT_TYPES);

/// Effects retained by partial evaluation.
#[allow(non_upper_case_globals)]
pub static partial_eval_kept_effects: EffectTypeSet = EffectTypeSet::new();

/// Effects allowed through rematerialization/checkpointing.
#[allow(non_upper_case_globals)]
pub static remat_allowed_effects: EffectTypeSet = EffectTypeSet::with_initial(ERROR_EFFECT_TYPES);
