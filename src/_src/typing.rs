//! Source-shaped typing protocols and metadata aliases.
//!
//! This module deliberately stops at metadata and provider protocols.  The
//! upstream `Array` class is replaced by a native `xc.Array` at runtime; no
//! Rust array storage or host-tensor implementation belongs here.

use std::borrow::Cow;
use std::error::Error;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use num_bigint::BigInt;

use super::custom_api_util::ClassToken;
pub use super::dtypes::{DType, ExtendedDType};
pub use super::effects::ShapeDim;

/// An owned source error from a protocol/provider getter.
pub type TypingError = Box<dyn Error + 'static>;

/// Source `SupportsDType`: the property can fail while resolving a provider.
pub trait SupportsDType {
    fn dtype(&self) -> Result<DType, TypingError>;
}

/// Source `SupportsShape`, allowing either borrowed or computed owned values.
pub trait SupportsShape {
    fn shape(&self) -> Result<Cow<'_, [ShapeDim]>, TypingError>;
}

/// Source `SupportsSize`, retaining Python's arbitrary-precision integer.
pub trait SupportsSize {
    fn size(&self) -> Result<BigInt, TypingError>;
}

/// Source `SupportsNdim`, retaining the source's arbitrary integer contract.
pub trait SupportsNdim {
    fn ndim(&self) -> Result<BigInt, TypingError>;
}

/// A static Rust equivalent of the source duck-typed array protocol.
pub trait DuckTypedArray: SupportsDType + SupportsShape {}

impl<T: SupportsDType + SupportsShape + ?Sized> DuckTypedArray for T {}

/// Source `DimSize`, backed by the existing arbitrary-precision/symbolic type.
pub type DimSize = ShapeDim;

/// Owned source shape values. Protocol getters use `&[ShapeDim]` or `Cow`.
pub type Shape = Vec<ShapeDim>;

/// A source dtype-like value before provider coercion.
///
/// The variants retain origin and lazy provider identity. They must not be
/// collapsed into a strong builtin dtype until the source-equivalent coercion
/// step has run.
#[derive(Clone)]
pub enum DTypeLike {
    /// A source spelling such as `"float32"`.
    Name(String),
    /// A Python/NumPy scalar class identity.
    ScalarClass(ClassToken),
    /// An already-resolved NumPy dtype value.
    NumpyDType(DType),
    /// A lazy provider object whose getter is invoked only on resolution.
    Provider(Arc<dyn SupportsDType>),
    /// Existing source-specific extended dtype metadata.
    Extended(ExtendedDType),
}

impl DTypeLike {
    pub fn name(value: impl Into<String>) -> Self {
        Self::Name(value.into())
    }

    pub const fn scalar_class(value: ClassToken) -> Self {
        Self::ScalarClass(value)
    }

    pub const fn numpy_dtype(value: DType) -> Self {
        Self::NumpyDType(value)
    }

    pub fn provider(value: Arc<dyn SupportsDType>) -> Self {
        Self::Provider(value)
    }

    pub fn extended(value: ExtendedDType) -> Self {
        Self::Extended(value)
    }

    /// Resolve only a provider variant, preserving getter errors and source.
    pub fn provider_dtype(&self) -> Result<DType, DTypeLikeError> {
        match self {
            Self::Provider(provider) => provider.dtype().map_err(DTypeLikeError::Provider),
            _ => Err(DTypeLikeError::NotProvider),
        }
    }

    /// Whether two values retain the same lazy provider object identity.
    pub fn same_provider(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Provider(left), Self::Provider(right)) => Arc::ptr_eq(left, right),
            _ => false,
        }
    }
}

/// Errors from the bounded provider-resolution seam.
#[derive(Debug)]
pub enum DTypeLikeError {
    NotProvider,
    Provider(TypingError),
}

impl fmt::Display for DTypeLikeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotProvider => formatter.write_str("dtype-like value is not a provider"),
            Self::Provider(error) => write!(formatter, "provider dtype getter failed: {error}"),
        }
    }
}

impl Error for DTypeLikeError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::NotProvider => None,
            Self::Provider(error) => Some(error.as_ref()),
        }
    }
}

/// Marker for a deprecated argument whose Python representation is exact.
///
/// Python instances retain object identity even though their representation is
/// constant. Cloning aliases the same identity; each `new` call is distinct.
#[derive(Clone)]
pub struct DeprecatedArg(Arc<()>);

impl DeprecatedArg {
    pub fn new() -> Self {
        Self(Arc::new(()))
    }

    pub fn same_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub fn repr(&self) -> &'static str {
        "Deprecated"
    }
}

impl Default for DeprecatedArg {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for DeprecatedArg {
    fn eq(&self, other: &Self) -> bool {
        self.same_identity(other)
    }
}

impl Eq for DeprecatedArg {}

impl Hash for DeprecatedArg {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.0).hash(state);
    }
}

impl fmt::Debug for DeprecatedArg {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.repr())
    }
}

impl fmt::Display for DeprecatedArg {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.repr())
    }
}

/// DLPack device type codes mirrored by the pinned source.
#[repr(i32)]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[allow(non_camel_case_types)]
pub enum DLDeviceType {
    kDLCPU = 1,
    kDLCUDA = 2,
    kDLCUDAHost = 3,
    kDLROCM = 10,
    kDLROCMHost = 11,
    kDLTPUHost = 20,
    kDLOneAPI = 14,
}

/// Error returned for a DLPack code absent from the pinned enum.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DLDeviceTypeError {
    value: BigInt,
}

impl DLDeviceTypeError {
    pub fn value(&self) -> &BigInt {
        &self.value
    }
}

/// Compatibility name for callers of the initial bounded API.
pub type UnknownDlDeviceType = DLDeviceTypeError;

impl fmt::Display for DLDeviceTypeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} is not a valid DLDeviceType", self.value)
    }
}

impl Error for DLDeviceTypeError {}

fn dl_device_type_from_bigint(value: &BigInt) -> Result<DLDeviceType, DLDeviceTypeError> {
    if value == &BigInt::from(1_i32) {
        Ok(DLDeviceType::kDLCPU)
    } else if value == &BigInt::from(2_i32) {
        Ok(DLDeviceType::kDLCUDA)
    } else if value == &BigInt::from(3_i32) {
        Ok(DLDeviceType::kDLCUDAHost)
    } else if value == &BigInt::from(10_i32) {
        Ok(DLDeviceType::kDLROCM)
    } else if value == &BigInt::from(11_i32) {
        Ok(DLDeviceType::kDLROCMHost)
    } else if value == &BigInt::from(20_i32) {
        Ok(DLDeviceType::kDLTPUHost)
    } else if value == &BigInt::from(14_i32) {
        Ok(DLDeviceType::kDLOneAPI)
    } else {
        Err(DLDeviceTypeError {
            value: value.clone(),
        })
    }
}

impl TryFrom<&BigInt> for DLDeviceType {
    type Error = DLDeviceTypeError;

    fn try_from(value: &BigInt) -> Result<Self, Self::Error> {
        dl_device_type_from_bigint(value)
    }
}

impl TryFrom<BigInt> for DLDeviceType {
    type Error = DLDeviceTypeError;

    fn try_from(value: BigInt) -> Result<Self, Self::Error> {
        Self::try_from(&value)
    }
}

impl TryFrom<i32> for DLDeviceType {
    type Error = DLDeviceTypeError;

    fn try_from(value: i32) -> Result<Self, Self::Error> {
        Self::try_from(BigInt::from(value))
    }
}
