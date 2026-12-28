//! Dtype metadata and JAX's weak/strong promotion rules.
//!
//! This module deliberately owns metadata, not array storage or numerical
//! kernels.  The configuration is passed in because the translated config
//! module is not available yet; callers must not mistake the default value for
//! a process-global "x64 is always off" setting.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::{LazyLock, Mutex, OnceLock};

use num_bigint::BigInt;

use super::core::{SourceError, SourceErrorClass};
use super::deprecations::{DeprecationError, python_repr};
pub use super::effects::{DtypeValue, ShapeDim, ShapeDtype};

/// The dtype names used by the pinned JAX source and ml_dtypes provider.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum DType {
    Bool,
    Int1,
    Int2,
    Int4,
    Int8,
    Int16,
    Int32,
    Int64,
    Uint1,
    Uint2,
    Uint4,
    Uint8,
    Uint16,
    Uint32,
    Uint64,
    Bfloat16,
    Float4E2M1Fn,
    Float6E2M3Fn,
    Float6E3M2Fn,
    Float8E3M4,
    Float8E4M3,
    Float8E4M3B11Fnuz,
    Float8E4M3Fn,
    Float8E4M3Fnuz,
    Float8E5M2,
    Float8E5M2Fnuz,
    Float8E5M3Fnu,
    Float8E8M0Fnu,
    Float16,
    Float32,
    Float64,
    Bcomplex32,
    Complex32,
    Complex64,
    Complex128,
    /// Rust metadata only; the source public category helpers do not accept
    /// this category.
    #[doc(hidden)]
    Float0,
    /// Rust metadata only; the source public category helpers do not accept
    /// this category.
    #[doc(hidden)]
    String,
}

impl DType {
    /// Parse a case-insensitive convenience spelling from the closed catalog.
    /// This is not the source `np.dtype` coercion API: structured/object
    /// dtypes and platform aliases remain an active provider boundary.
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name.to_ascii_lowercase().as_str() {
            "bool" | "bool_" => Self::Bool,
            "int1" => Self::Int1,
            "int2" => Self::Int2,
            "int4" => Self::Int4,
            "int8" => Self::Int8,
            "int16" => Self::Int16,
            "int32" => Self::Int32,
            "int64" => Self::Int64,
            "uint1" => Self::Uint1,
            "uint2" => Self::Uint2,
            "uint4" => Self::Uint4,
            "uint8" => Self::Uint8,
            "uint16" => Self::Uint16,
            "uint32" => Self::Uint32,
            "uint64" => Self::Uint64,
            "bfloat16" | "bf16" => Self::Bfloat16,
            "float4_e2m1fn" => Self::Float4E2M1Fn,
            "float6_e2m3fn" => Self::Float6E2M3Fn,
            "float6_e3m2fn" => Self::Float6E3M2Fn,
            "float8_e3m4" => Self::Float8E3M4,
            "float8_e4m3" => Self::Float8E4M3,
            "float8_e4m3b11fnuz" => Self::Float8E4M3B11Fnuz,
            "float8_e4m3fn" => Self::Float8E4M3Fn,
            "float8_e4m3fnuz" => Self::Float8E4M3Fnuz,
            "float8_e5m2" => Self::Float8E5M2,
            "float8_e5m2fnuz" => Self::Float8E5M2Fnuz,
            "float8_e5m3fnu" => Self::Float8E5M3Fnu,
            "float8_e8m0fnu" => Self::Float8E8M0Fnu,
            "float16" | "f2" => Self::Float16,
            "float32" | "f4" => Self::Float32,
            "float64" | "f8" => Self::Float64,
            "bcomplex32" => Self::Bcomplex32,
            "complex32" => Self::Complex32,
            "complex64" => Self::Complex64,
            "complex128" => Self::Complex128,
            "float0" => Self::Float0,
            "string" | "str" => Self::String,
            _ => return None,
        })
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::Int1 => "int1",
            Self::Int2 => "int2",
            Self::Int4 => "int4",
            Self::Int8 => "int8",
            Self::Int16 => "int16",
            Self::Int32 => "int32",
            Self::Int64 => "int64",
            Self::Uint1 => "uint1",
            Self::Uint2 => "uint2",
            Self::Uint4 => "uint4",
            Self::Uint8 => "uint8",
            Self::Uint16 => "uint16",
            Self::Uint32 => "uint32",
            Self::Uint64 => "uint64",
            Self::Bfloat16 => "bfloat16",
            Self::Float4E2M1Fn => "float4_e2m1fn",
            Self::Float6E2M3Fn => "float6_e2m3fn",
            Self::Float6E3M2Fn => "float6_e3m2fn",
            Self::Float8E3M4 => "float8_e3m4",
            Self::Float8E4M3 => "float8_e4m3",
            Self::Float8E4M3B11Fnuz => "float8_e4m3b11fnuz",
            Self::Float8E4M3Fn => "float8_e4m3fn",
            Self::Float8E4M3Fnuz => "float8_e4m3fnuz",
            Self::Float8E5M2 => "float8_e5m2",
            Self::Float8E5M2Fnuz => "float8_e5m2fnuz",
            Self::Float8E5M3Fnu => "float8_e5m3fnu",
            Self::Float8E8M0Fnu => "float8_e8m0fnu",
            Self::Float16 => "float16",
            Self::Float32 => "float32",
            Self::Float64 => "float64",
            Self::Bcomplex32 => "bcomplex32",
            Self::Complex32 => "complex32",
            Self::Complex64 => "complex64",
            Self::Complex128 => "complex128",
            Self::Float0 => "float0",
            Self::String => "string",
        }
    }

    pub const fn kind(self) -> DTypeKind {
        match self {
            Self::Bool => DTypeKind::Bool,
            Self::Int1
            | Self::Int2
            | Self::Int4
            | Self::Int8
            | Self::Int16
            | Self::Int32
            | Self::Int64 => DTypeKind::SignedInteger,
            Self::Uint1
            | Self::Uint2
            | Self::Uint4
            | Self::Uint8
            | Self::Uint16
            | Self::Uint32
            | Self::Uint64 => DTypeKind::UnsignedInteger,
            Self::Bfloat16
            | Self::Float4E2M1Fn
            | Self::Float6E2M3Fn
            | Self::Float6E3M2Fn
            | Self::Float8E3M4
            | Self::Float8E4M3
            | Self::Float8E4M3B11Fnuz
            | Self::Float8E4M3Fn
            | Self::Float8E4M3Fnuz
            | Self::Float8E5M2
            | Self::Float8E5M2Fnuz
            | Self::Float8E5M3Fnu
            | Self::Float8E8M0Fnu
            | Self::Float16
            | Self::Float32
            | Self::Float64 => DTypeKind::RealFloating,
            Self::Bcomplex32 | Self::Complex32 | Self::Complex64 | Self::Complex128 => {
                DTypeKind::ComplexFloating
            }
            Self::Float0 => DTypeKind::Float0,
            Self::String => DTypeKind::String,
        }
    }

    pub const fn bits(self) -> Option<u16> {
        Some(match self {
            Self::Bool => 8,
            Self::Int1 | Self::Uint1 => 1,
            Self::Int2 | Self::Uint2 => 2,
            Self::Int4 | Self::Uint4 | Self::Float4E2M1Fn => 4,
            Self::Int8 | Self::Uint8 => 8,
            Self::Int16 | Self::Uint16 | Self::Float16 | Self::Bfloat16 => 16,
            Self::Int32 | Self::Uint32 | Self::Float32 => 32,
            Self::Int64 | Self::Uint64 | Self::Float64 => 64,
            Self::Float6E2M3Fn | Self::Float6E3M2Fn => 6,
            Self::Float8E3M4
            | Self::Float8E4M3
            | Self::Float8E4M3B11Fnuz
            | Self::Float8E4M3Fn
            | Self::Float8E4M3Fnuz
            | Self::Float8E5M2
            | Self::Float8E5M2Fnuz
            | Self::Float8E5M3Fnu
            | Self::Float8E8M0Fnu => 8,
            Self::Bcomplex32 | Self::Complex32 => 32,
            Self::Complex64 => 64,
            Self::Complex128 => 128,
            Self::Float0 | Self::String => return None,
        })
    }

    pub const fn supports_inf(self) -> bool {
        !matches!(
            self,
            Self::Float8E4M3B11Fnuz
                | Self::Float8E4M3Fn
                | Self::Float8E4M3Fnuz
                | Self::Float8E5M2Fnuz
                | Self::Float8E5M3Fnu
        ) && matches!(
            self.kind(),
            DTypeKind::RealFloating | DTypeKind::ComplexFloating
        )
    }

    pub const fn is_x64(self) -> bool {
        matches!(
            self,
            Self::Int64 | Self::Uint64 | Self::Float64 | Self::Complex128
        )
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl From<DType> for DtypeValue {
    fn from(value: DType) -> Self {
        Self::new(value)
    }
}

impl From<&DType> for DtypeValue {
    fn from(value: &DType) -> Self {
        (*value).into()
    }
}

/// Dtype categories accepted by `isdtype`/`issubdtype`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum DTypeKind {
    Bool,
    SignedInteger,
    UnsignedInteger,
    Integral,
    RealFloating,
    ComplexFloating,
    Numeric,
    Float0,
    String,
}

/// Explicit x64 policy from `jax_explicit_x64_dtypes`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ExplicitX64Mode {
    Warn,
    Error,
    Allow,
}

/// Promotion policy from `jax_numpy_dtype_promotion`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum NumpyDtypePromotion {
    Standard,
    Strict,
}

/// The configuration values consumed by this module.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct DtypeConfig {
    pub enable_x64: bool,
    pub explicit_x64_dtypes: ExplicitX64Mode,
    pub numpy_dtype_promotion: NumpyDtypePromotion,
    /// Provider-visible catalog. Optional ml_dtypes entries are metadata until
    /// the provider includes them here.
    pub available_dtypes: &'static [DType],
}

pub const ALL_DTYPE_CATALOG: &[DType] = &[
    DType::Bool,
    DType::Int1,
    DType::Int2,
    DType::Int4,
    DType::Int8,
    DType::Int16,
    DType::Int32,
    DType::Int64,
    DType::Uint1,
    DType::Uint2,
    DType::Uint4,
    DType::Uint8,
    DType::Uint16,
    DType::Uint32,
    DType::Uint64,
    DType::Bfloat16,
    DType::Float4E2M1Fn,
    DType::Float6E2M3Fn,
    DType::Float6E3M2Fn,
    DType::Float8E3M4,
    DType::Float8E4M3,
    DType::Float8E4M3B11Fnuz,
    DType::Float8E4M3Fn,
    DType::Float8E4M3Fnuz,
    DType::Float8E5M2,
    DType::Float8E5M2Fnuz,
    DType::Float8E5M3Fnu,
    DType::Float8E8M0Fnu,
    DType::Float16,
    DType::Float32,
    DType::Float64,
    DType::Bcomplex32,
    DType::Complex32,
    DType::Complex64,
    DType::Complex128,
    DType::Float0,
    DType::String,
];

impl Default for DtypeConfig {
    fn default() -> Self {
        Self {
            enable_x64: false,
            explicit_x64_dtypes: ExplicitX64Mode::Warn,
            numpy_dtype_promotion: NumpyDtypePromotion::Standard,
            available_dtypes: ALL_DTYPE_CATALOG,
        }
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ExtendedDTypeRules {
    pub physical_element: DType,
    pub tangent_dtype: DType,
    pub allow_conversion: bool,
}

/// Operations supplied by a concrete source extended-dtype owner.
///
/// This is a provider seam, not a universal fallback for arbitrary Python
/// subclasses. Each owner supplies its source-defined physical/tangent rules.
pub trait ExtendedDTypeOwner {
    fn owner_type(&self) -> &'static str;
    fn physical_element(&self) -> DType;
    fn tangent_dtype(&self) -> DType;
    fn allow_conversion(&self) -> bool;
}

/// Concrete extended dtype metadata; no backend object is hidden here.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ExtendedDType {
    pub name: String,
    pub rules: ExtendedDTypeRules,
    /// Concrete owner identity, retained in equality/hash in addition to name.
    pub owner_type: &'static str,
}

impl ExtendedDType {
    pub fn new(
        name: impl Into<String>,
        physical_element: DType,
        tangent_dtype: DType,
        allow_conversion: bool,
    ) -> Self {
        Self {
            name: name.into(),
            rules: ExtendedDTypeRules {
                physical_element,
                tangent_dtype,
                allow_conversion,
            },
            owner_type: "ExtendedDType",
        }
    }

    pub fn from_primal_tangent(value: PrimalTangentDType) -> Self {
        Self {
            name: value.name,
            rules: ExtendedDTypeRules {
                physical_element: value.primal_dtype,
                tangent_dtype: value.tangent_dtype,
                allow_conversion: true,
            },
            owner_type: "PrimalTangentDType",
        }
    }
}

impl ExtendedDTypeOwner for ExtendedDType {
    fn owner_type(&self) -> &'static str {
        self.owner_type
    }

    fn physical_element(&self) -> DType {
        self.rules.physical_element
    }

    fn tangent_dtype(&self) -> DType {
        self.rules.tangent_dtype
    }

    fn allow_conversion(&self) -> bool {
        self.rules.allow_conversion
    }
}

impl fmt::Display for ExtendedDType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name)
    }
}

/// The bounded concrete extended owner currently evidenced by dtypes.py.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct PrimalTangentDType {
    pub primal_dtype: DType,
    pub tangent_dtype: DType,
    pub name: String,
}

impl PrimalTangentDType {
    pub fn new(primal_dtype: DType, tangent_dtype: DType, name: impl Into<String>) -> Self {
        Self {
            primal_dtype,
            tangent_dtype,
            name: name.into(),
        }
    }

    pub fn as_extended(&self) -> ExtendedDType {
        ExtendedDType::from_primal_tangent(self.clone())
    }
}

impl ExtendedDTypeOwner for PrimalTangentDType {
    fn owner_type(&self) -> &'static str {
        "PrimalTangentDType"
    }
    fn physical_element(&self) -> DType {
        self.primal_dtype
    }
    fn tangent_dtype(&self) -> DType {
        self.tangent_dtype
    }
    fn allow_conversion(&self) -> bool {
        true
    }
}

impl fmt::Display for PrimalTangentDType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name)
    }
}

/// Input node used by promotion.  Weak host scalars are not identified with a
/// same-layout strong dtype.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum DTypeInput {
    Strong(DType),
    /// A pre-existing array/literal dtype. Unlike an explicit dtype specifier,
    /// this value is never canonicalized merely because x64 is disabled.
    Array(ArrayDType),
    Weak(WeakScalar),
    Extended(ExtendedDType),
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ArrayDType {
    pub dtype: DType,
    pub weak_type: bool,
}

impl ArrayDType {
    pub const fn strong(dtype: DType) -> Self {
        Self {
            dtype,
            weak_type: false,
        }
    }

    pub const fn weak(dtype: DType) -> Self {
        Self {
            dtype,
            weak_type: true,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum WeakScalar {
    Int,
    Float,
    Complex,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum NdArrayScalarType {
    Bool,
    Int,
    Float,
    Complex,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DtypeError {
    InvalidDtype(String),
    Finfo(FinfoValueError),
    InvalidScalarType,
    ExplicitX64Unavailable {
        requested: DType,
        canonical: DType,
        fun_name: Option<String>,
    },
    IntegerOverflow {
        value: BigInt,
        dtype: DType,
    },
    UnsupportedPromotion(DTypeInput),
    Warning(DeprecationError),
}

impl fmt::Display for DtypeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDtype(value) => write!(f, "dtype {value:?} not understood"),
            Self::Finfo(error) => error.fmt(f),
            Self::InvalidScalarType => f.write_str("unsupported scalar type"),
            Self::ExplicitX64Unavailable {
                requested,
                canonical,
                fun_name,
            } => {
                let suffix = fun_name
                    .as_deref()
                    .map(|name| format!(" requested in {name}"))
                    .unwrap_or_default();
                write!(
                    f,
                    "Explicitly requested dtype {requested}{suffix} is not available. To enable more dtypes, set the jax_enable_x64 or allow_explicit_x64_dtypes configuration options.See https://github.com/jax-ml/jax#current-gotchas for more."
                )?;
                let _ = canonical;
                Ok(())
            }
            Self::IntegerOverflow { value, dtype } => {
                write!(f, "Python int {value} too large to convert to {dtype}")
            }
            Self::UnsupportedPromotion(value) => {
                write!(f, "{value:?} is not a valid dtype for JAX type promotion")
            }
            Self::Warning(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for DtypeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Finfo(error) => Some(error),
            Self::Warning(error) => Some(error),
            _ => None,
        }
    }
}

/// ValueError-family failure delegated from ml_dtypes.finfo/NumPy finfo.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FinfoValueError {
    pub dtype: DType,
    pub message: String,
}

impl FinfoValueError {
    pub fn for_dtype(dtype: DType) -> Self {
        let scalar_repr = match dtype {
            DType::Int1 => "<class 'ml_dtypes.int1'>",
            DType::Int2 => "<class 'ml_dtypes.int2'>",
            DType::Uint1 => "<class 'ml_dtypes.uint1'>",
            DType::Uint2 => "<class 'ml_dtypes.uint2'>",
            DType::Float0 => "<class 'numpy.void'>",
            DType::String => "<class 'str'>",
            dtype => dtype.name(),
        };
        Self {
            dtype,
            message: format!("data type {scalar_repr} not inexact"),
        }
    }
}

impl fmt::Display for FinfoValueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for FinfoValueError {}

/// Error returned by source `lattice_result_type`/`result_type` entry points.
/// Explicit dtype validation retains its dtype error and direct promotion
/// retains its separate TypePromotionError family.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DtypePromotionError {
    Dtype(DtypeError),
    Promotion(TypePromotionError),
}

impl fmt::Display for DtypePromotionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dtype(error) => error.fmt(f),
            Self::Promotion(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for DtypePromotionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Dtype(error) => Some(error),
            Self::Promotion(error) => Some(error),
        }
    }
}

impl From<DtypeError> for DtypePromotionError {
    fn from(value: DtypeError) -> Self {
        Self::Dtype(value)
    }
}

impl From<TypePromotionError> for DtypePromotionError {
    fn from(value: TypePromotionError) -> Self {
        Self::Promotion(value)
    }
}

/// Return source default widths under the supplied config.
pub const fn default_int_dtype(config: &DtypeConfig) -> DType {
    if config.enable_x64 {
        DType::Int64
    } else {
        DType::Int32
    }
}
pub const fn default_uint_dtype(config: &DtypeConfig) -> DType {
    if config.enable_x64 {
        DType::Uint64
    } else {
        DType::Uint32
    }
}
pub const fn default_float_dtype(config: &DtypeConfig) -> DType {
    if config.enable_x64 {
        DType::Float64
    } else {
        DType::Float32
    }
}
pub const fn default_complex_dtype(config: &DtypeConfig) -> DType {
    if config.enable_x64 {
        DType::Complex128
    } else {
        DType::Complex64
    }
}

pub fn jax_dtype(
    config: &DtypeConfig,
    dtype: Option<DTypeInput>,
) -> Result<DTypeInput, DtypeError> {
    match dtype {
        None => Ok(DTypeInput::Strong(default_float_dtype(config))),
        Some(value @ DTypeInput::Strong(_)) => Ok(value),
        Some(value @ DTypeInput::Array(_))
        | Some(value @ DTypeInput::Weak(_))
        | Some(value @ DTypeInput::Extended(_)) => Ok(value),
    }
}

pub fn canonicalize_dtype(config: &DtypeConfig, dtype: DType) -> DType {
    if config.enable_x64 {
        return dtype;
    }
    match dtype {
        DType::Int64 => DType::Int32,
        DType::Uint64 => DType::Uint32,
        DType::Float64 => DType::Float32,
        DType::Complex128 => DType::Complex64,
        dtype => dtype,
    }
}

pub fn canonicalize_explicit_dtype(
    config: &DtypeConfig,
    dtype: DType,
) -> Result<DType, DtypeError> {
    canonicalize_explicit_dtype_with_name(config, dtype, None)
}

pub fn canonicalize_explicit_dtype_with_name(
    config: &DtypeConfig,
    dtype: DType,
    fun_name: Option<&str>,
) -> Result<DType, DtypeError> {
    let canonical = canonicalize_dtype(config, dtype);
    if canonical == dtype
        || config.enable_x64
        || config.explicit_x64_dtypes == ExplicitX64Mode::Allow
    {
        return Ok(dtype);
    }
    if config.explicit_x64_dtypes == ExplicitX64Mode::Error {
        return Err(DtypeError::ExplicitX64Unavailable {
            requested: dtype,
            canonical,
            fun_name: fun_name.map(str::to_owned),
        });
    }
    let suffix = fun_name
        .map(|name| format!(" requested in {name}"))
        .unwrap_or_default();
    let message = format!(
        "Explicitly requested dtype {dtype}{suffix} is not available, and will be truncated to dtype {canonical}. To enable more dtypes, set the jax_enable_x64 configuration option or the JAX_ENABLE_X64 shell environment variable. See https://github.com/jax-ml/jax#current-gotchas for more."
    );
    super::deprecations::warn_with_category(&message, "UserWarning", 4_u8)
        .map_err(DtypeError::Warning)?;
    Ok(canonical)
}

pub fn itemsize_bits(dtype: DType) -> Result<u16, DtypeError> {
    dtype
        .bits()
        .ok_or_else(|| DtypeError::InvalidDtype(dtype.to_string()))
}

pub fn to_numeric_dtype(dtype: DType) -> DType {
    if dtype == DType::Bool {
        DType::Int32
    } else {
        dtype
    }
}

pub fn to_inexact_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Bool
        | DType::Int4
        | DType::Int8
        | DType::Int16
        | DType::Int32
        | DType::Uint4
        | DType::Uint8
        | DType::Uint16
        | DType::Uint32 => DType::Float32,
        DType::Int64 | DType::Uint64 => DType::Float64,
        dtype => dtype,
    }
}

pub fn to_floating_dtype(dtype: DType) -> Result<DType, DtypeError> {
    let output = match dtype {
        DType::Bool
        | DType::Int4
        | DType::Int8
        | DType::Int16
        | DType::Int32
        | DType::Uint4
        | DType::Uint8
        | DType::Uint16
        | DType::Uint32 => DType::Float32,
        DType::Int64 | DType::Uint64 => DType::Float64,
        DType::Bcomplex32 => DType::Bfloat16,
        DType::Complex32 => DType::Float16,
        DType::Complex64 => DType::Float32,
        DType::Complex128 => DType::Float64,
        DType::Bfloat16
        | DType::Float4E2M1Fn
        | DType::Float6E2M3Fn
        | DType::Float6E3M2Fn
        | DType::Float8E3M4
        | DType::Float8E4M3
        | DType::Float8E4M3B11Fnuz
        | DType::Float8E4M3Fn
        | DType::Float8E4M3Fnuz
        | DType::Float8E5M2
        | DType::Float8E5M2Fnuz
        | DType::Float8E5M3Fnu
        | DType::Float8E8M0Fnu
        | DType::Float16
        | DType::Float32
        | DType::Float64 => dtype,
        DType::Int1 | DType::Int2 | DType::Uint1 | DType::Uint2 | DType::Float0 | DType::String => {
            return Err(DtypeError::Finfo(FinfoValueError::for_dtype(dtype)));
        }
    };
    Ok(output)
}

pub fn to_complex_dtype(dtype: DType) -> DType {
    match to_inexact_dtype(dtype) {
        DType::Float64 | DType::Complex128 => DType::Complex128,
        _ => DType::Complex64,
    }
}

pub fn scalar_type_to_dtype(
    config: &DtypeConfig,
    scalar: NdArrayScalarType,
    value: Option<&BigInt>,
) -> Result<DType, DtypeError> {
    let dtype = match scalar {
        NdArrayScalarType::Bool => DType::Bool,
        NdArrayScalarType::Int => default_int_dtype(config),
        NdArrayScalarType::Float => default_float_dtype(config),
        NdArrayScalarType::Complex => default_complex_dtype(config),
    };
    if let (NdArrayScalarType::Int, Some(value)) = (scalar, value) {
        let bits = dtype.bits().unwrap_or(0);
        let min = -(BigInt::from(1_u8) << (bits - 1));
        let max = (BigInt::from(1_u8) << (bits - 1)) - 1_u8;
        if value < &min || value > &max {
            return Err(DtypeError::IntegerOverflow {
                value: value.clone(),
                dtype,
            });
        }
    }
    Ok(dtype)
}

pub fn scalar_type_of(dtype: DType) -> Result<NdArrayScalarType, DtypeError> {
    Ok(match dtype.kind() {
        DTypeKind::Bool => NdArrayScalarType::Bool,
        DTypeKind::SignedInteger | DTypeKind::UnsignedInteger => NdArrayScalarType::Int,
        DTypeKind::RealFloating => NdArrayScalarType::Float,
        DTypeKind::ComplexFloating => NdArrayScalarType::Complex,
        _ => return Err(DtypeError::InvalidDtype(dtype.to_string())),
    })
}

pub fn check_valid_dtype(dtype: DType) -> Result<(), DtypeError> {
    if matches!(
        dtype.kind(),
        DTypeKind::Bool
            | DTypeKind::SignedInteger
            | DTypeKind::UnsignedInteger
            | DTypeKind::RealFloating
            | DTypeKind::ComplexFloating
            | DTypeKind::Float0
            | DTypeKind::String
    ) {
        Ok(())
    } else {
        Err(DtypeError::InvalidDtype(dtype.to_string()))
    }
}

pub fn issubdtype(dtype: DType, parent: DTypeKind) -> bool {
    if matches!(parent, DTypeKind::Float0 | DTypeKind::String) {
        return false;
    }
    match parent {
        DTypeKind::Integral => matches!(
            dtype.kind(),
            DTypeKind::SignedInteger | DTypeKind::UnsignedInteger
        ),
        DTypeKind::Numeric => matches!(
            dtype.kind(),
            DTypeKind::SignedInteger
                | DTypeKind::UnsignedInteger
                | DTypeKind::RealFloating
                | DTypeKind::ComplexFloating
        ),
        parent => dtype.kind() == parent,
    }
}

pub fn isdtype(dtype: DType, kind: DTypeKind) -> bool {
    issubdtype(dtype, kind)
}

fn promotion_nodes() -> Vec<DTypeInput> {
    vec![
        DTypeInput::Strong(DType::Bool),
        DTypeInput::Strong(DType::Uint1),
        DTypeInput::Strong(DType::Uint2),
        DTypeInput::Strong(DType::Uint4),
        DTypeInput::Strong(DType::Uint8),
        DTypeInput::Strong(DType::Uint16),
        DTypeInput::Strong(DType::Uint32),
        DTypeInput::Strong(DType::Uint64),
        DTypeInput::Strong(DType::Int1),
        DTypeInput::Strong(DType::Int2),
        DTypeInput::Strong(DType::Int4),
        DTypeInput::Strong(DType::Int8),
        DTypeInput::Strong(DType::Int16),
        DTypeInput::Strong(DType::Int32),
        DTypeInput::Strong(DType::Int64),
        DTypeInput::Strong(DType::Bfloat16),
        DTypeInput::Strong(DType::Float4E2M1Fn),
        DTypeInput::Strong(DType::Float6E2M3Fn),
        DTypeInput::Strong(DType::Float6E3M2Fn),
        DTypeInput::Strong(DType::Float8E3M4),
        DTypeInput::Strong(DType::Float8E4M3),
        DTypeInput::Strong(DType::Float8E4M3B11Fnuz),
        DTypeInput::Strong(DType::Float8E4M3Fn),
        DTypeInput::Strong(DType::Float8E4M3Fnuz),
        DTypeInput::Strong(DType::Float8E5M2),
        DTypeInput::Strong(DType::Float8E5M2Fnuz),
        DTypeInput::Strong(DType::Float8E5M3Fnu),
        DTypeInput::Strong(DType::Float8E8M0Fnu),
        DTypeInput::Strong(DType::Float16),
        DTypeInput::Strong(DType::Float32),
        DTypeInput::Strong(DType::Float64),
        DTypeInput::Strong(DType::Bcomplex32),
        DTypeInput::Strong(DType::Complex32),
        DTypeInput::Strong(DType::Complex64),
        DTypeInput::Strong(DType::Complex128),
        DTypeInput::Weak(WeakScalar::Int),
        DTypeInput::Weak(WeakScalar::Float),
        DTypeInput::Weak(WeakScalar::Complex),
    ]
}

fn add_edge(edges: &mut HashMap<DTypeInput, Vec<DTypeInput>>, from: DTypeInput, to: &[DTypeInput]) {
    edges.insert(from, to.to_vec());
}

fn weak_scalar_for_dtype(dtype: DType) -> WeakScalar {
    match dtype.kind() {
        DTypeKind::ComplexFloating => WeakScalar::Complex,
        DTypeKind::RealFloating => WeakScalar::Float,
        _ => WeakScalar::Int,
    }
}

fn lattice_node(input: &DTypeInput) -> DTypeInput {
    match input {
        DTypeInput::Array(ArrayDType {
            dtype: DType::Bool,
            weak_type: true,
        }) => DTypeInput::Strong(DType::Bool),
        DTypeInput::Array(value) if value.weak_type => {
            DTypeInput::Weak(weak_scalar_for_dtype(value.dtype))
        }
        DTypeInput::Array(value) => DTypeInput::Strong(value.dtype),
        value => value.clone(),
    }
}

fn node_available(config: &DtypeConfig, node: &DTypeInput) -> bool {
    match node {
        DTypeInput::Strong(dtype) => config.available_dtypes.contains(dtype),
        DTypeInput::Array(value) => config.available_dtypes.contains(&value.dtype),
        DTypeInput::Weak(_) | DTypeInput::Extended(_) => true,
    }
}

fn lattice(config: &DtypeConfig) -> HashMap<DTypeInput, Vec<DTypeInput>> {
    let mut edges = HashMap::new();
    let s = DTypeInput::Strong;
    let w = DTypeInput::Weak;
    if config.numpy_dtype_promotion == NumpyDtypePromotion::Strict {
        add_edge(
            &mut edges,
            w(WeakScalar::Int),
            &[
                w(WeakScalar::Float),
                s(DType::Uint1),
                s(DType::Uint2),
                s(DType::Uint4),
                s(DType::Uint8),
                s(DType::Uint16),
                s(DType::Uint32),
                s(DType::Uint64),
                s(DType::Int1),
                s(DType::Int2),
                s(DType::Int4),
                s(DType::Int8),
                s(DType::Int16),
                s(DType::Int32),
                s(DType::Int64),
            ],
        );
        add_edge(
            &mut edges,
            w(WeakScalar::Float),
            &[
                w(WeakScalar::Complex),
                s(DType::Float4E2M1Fn),
                s(DType::Float6E2M3Fn),
                s(DType::Float6E3M2Fn),
                s(DType::Float8E3M4),
                s(DType::Float8E4M3),
                s(DType::Float8E4M3B11Fnuz),
                s(DType::Float8E4M3Fn),
                s(DType::Float8E4M3Fnuz),
                s(DType::Float8E5M2),
                s(DType::Float8E5M2Fnuz),
                s(DType::Float8E5M3Fnu),
                s(DType::Float8E8M0Fnu),
                s(DType::Bfloat16),
                s(DType::Float16),
                s(DType::Float32),
                s(DType::Float64),
            ],
        );
        add_edge(
            &mut edges,
            w(WeakScalar::Complex),
            &[
                s(DType::Bcomplex32),
                s(DType::Complex32),
                s(DType::Complex64),
                s(DType::Complex128),
            ],
        );
    } else {
        add_edge(&mut edges, s(DType::Bool), &[w(WeakScalar::Int)]);
        let mut weak_int_edges = vec![
            s(DType::Uint8),
            s(DType::Uint2),
            s(DType::Uint4),
            s(DType::Int8),
            s(DType::Int2),
            s(DType::Int4),
        ];
        if config.available_dtypes.contains(&DType::Int1) {
            weak_int_edges.push(s(DType::Int1));
        }
        if config.available_dtypes.contains(&DType::Uint1) {
            weak_int_edges.push(s(DType::Uint1));
        }
        add_edge(&mut edges, w(WeakScalar::Int), &weak_int_edges);
        add_edge(
            &mut edges,
            s(DType::Uint8),
            &[s(DType::Int16), s(DType::Uint16)],
        );
        add_edge(
            &mut edges,
            s(DType::Uint16),
            &[s(DType::Int32), s(DType::Uint32)],
        );
        let uint32_edges = if config.enable_x64 {
            vec![s(DType::Int64), s(DType::Uint64)]
        } else {
            vec![s(DType::Int32), s(DType::Uint64)]
        };
        add_edge(&mut edges, s(DType::Uint32), &uint32_edges);
        add_edge(&mut edges, s(DType::Uint64), &[w(WeakScalar::Float)]);
        add_edge(&mut edges, s(DType::Int8), &[s(DType::Int16)]);
        add_edge(&mut edges, s(DType::Int16), &[s(DType::Int32)]);
        add_edge(&mut edges, s(DType::Int32), &[s(DType::Int64)]);
        add_edge(&mut edges, s(DType::Int64), &[w(WeakScalar::Float)]);
        add_edge(
            &mut edges,
            w(WeakScalar::Float),
            &[
                s(DType::Float4E2M1Fn),
                s(DType::Float6E2M3Fn),
                s(DType::Float6E3M2Fn),
                s(DType::Float8E3M4),
                s(DType::Float8E4M3),
                s(DType::Float8E4M3B11Fnuz),
                s(DType::Float8E4M3Fn),
                s(DType::Float8E4M3Fnuz),
                s(DType::Float8E5M2),
                s(DType::Float8E5M2Fnuz),
                s(DType::Float8E5M3Fnu),
                s(DType::Float8E8M0Fnu),
                s(DType::Bfloat16),
                s(DType::Float16),
                s(DType::Float32),
                w(WeakScalar::Complex),
            ],
        );
        add_edge(&mut edges, s(DType::Bfloat16), &[s(DType::Float32)]);
        add_edge(&mut edges, s(DType::Float16), &[s(DType::Float32)]);
        add_edge(
            &mut edges,
            s(DType::Float32),
            &[s(DType::Float64), s(DType::Complex64)],
        );
        add_edge(&mut edges, s(DType::Float64), &[s(DType::Complex128)]);
        add_edge(
            &mut edges,
            w(WeakScalar::Complex),
            &[
                s(DType::Bcomplex32),
                s(DType::Complex32),
                s(DType::Complex64),
            ],
        );
        add_edge(&mut edges, s(DType::Complex64), &[s(DType::Complex128)]);
    }
    for node in promotion_nodes() {
        if node_available(config, &node) {
            edges.entry(node).or_default();
        }
    }
    for (from, targets) in &mut edges {
        if !node_available(config, from) {
            targets.clear();
        } else {
            targets.retain(|target| node_available(config, target));
        }
    }
    edges
}

fn upper_bounds(config: &DtypeConfig) -> HashMap<DTypeInput, HashSet<DTypeInput>> {
    let edges = lattice(config);
    let mut result = HashMap::new();
    for node in edges.keys() {
        let mut seen = HashSet::from([node.clone()]);
        let mut todo = vec![node.clone()];
        while let Some(current) = todo.pop() {
            for next in edges.get(&current).into_iter().flatten() {
                if seen.insert(next.clone()) {
                    todo.push(next.clone());
                }
            }
        }
        result.insert(node.clone(), seen);
    }
    result
}

/// The source LUB helper is an `lru_cache(512)`.  Keep its key at the raw
/// promotion boundary: order and duplicate nodes are significant to cache
/// identity even though the lattice calculation itself uses sets.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct LeastUpperBoundKey {
    promotion: NumpyDtypePromotion,
    enable_x64: bool,
    available_dtypes: Vec<DType>,
    nodes: Vec<DTypeInput>,
}

struct LeastUpperBoundCache {
    entries: HashMap<LeastUpperBoundKey, DTypeInput>,
    order: VecDeque<LeastUpperBoundKey>,
    #[cfg(test)]
    hits: usize,
    #[cfg(test)]
    misses: usize,
}

impl LeastUpperBoundCache {
    const CAPACITY: usize = 512;

    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            #[cfg(test)]
            hits: 0,
            #[cfg(test)]
            misses: 0,
        }
    }

    fn get(&mut self, key: &LeastUpperBoundKey) -> Option<DTypeInput> {
        let value = self.entries.get(key).cloned();
        if value.is_some() {
            #[cfg(test)]
            {
                self.hits += 1;
            }
            self.touch(key);
        } else {
            #[cfg(test)]
            {
                self.misses += 1;
            }
        }
        value
    }

    fn touch(&mut self, key: &LeastUpperBoundKey) {
        if let Some(position) = self.order.iter().position(|current| current == key) {
            self.order.remove(position);
        }
        self.order.push_back(key.clone());
    }

    fn insert(&mut self, key: LeastUpperBoundKey, value: DTypeInput) {
        let existed = self.entries.insert(key.clone(), value).is_some();
        if existed {
            self.order.retain(|current| current != &key);
        }
        self.order.push_back(key);
        while self.entries.len() > Self::CAPACITY {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.entries.remove(&oldest);
        }
    }
}

static LEAST_UPPER_BOUND_CACHE: OnceLock<Mutex<LeastUpperBoundCache>> = OnceLock::new();

fn least_upper_bound_key(config: &DtypeConfig, nodes: &[DTypeInput]) -> LeastUpperBoundKey {
    LeastUpperBoundKey {
        promotion: config.numpy_dtype_promotion,
        enable_x64: config.enable_x64,
        available_dtypes: config.available_dtypes.to_vec(),
        nodes: nodes.to_vec(),
    }
}

fn least_upper_bound(
    config: &DtypeConfig,
    nodes: &[DTypeInput],
) -> Result<DTypeInput, TypePromotionError> {
    let cache = LEAST_UPPER_BOUND_CACHE.get_or_init(|| Mutex::new(LeastUpperBoundCache::new()));
    least_upper_bound_with_cache(config, nodes, cache)
}

fn least_upper_bound_with_cache(
    config: &DtypeConfig,
    nodes: &[DTypeInput],
    cache: &Mutex<LeastUpperBoundCache>,
) -> Result<DTypeInput, TypePromotionError> {
    if nodes.is_empty() {
        return Err(TypePromotionError(
            "at least one array or dtype is required".into(),
        ));
    }
    let key = least_upper_bound_key(config, nodes);
    if let Some(value) = cache
        .lock()
        .expect("least-upper-bound cache lock poisoned")
        .get(&key)
    {
        return Ok(value);
    }

    // Compute without holding the cache lock. In particular, diagnostics are
    // formatted outside the lock so this cache never surrounds user/provider
    // callbacks if the lattice grows such an integration point.
    let bounds = upper_bounds(config);
    let mut common: Option<HashSet<DTypeInput>> = None;
    for input in nodes {
        let Some(values) = bounds.get(input) else {
            return Err(TypePromotionError(format!(
                "dtype={} is not a valid dtype for JAX type promotion.",
                source_node_repr(input)
            )));
        };
        common = Some(match common {
            None => values.clone(),
            Some(current) => current.intersection(values).cloned().collect(),
        });
    }
    let common = common
        .ok_or_else(|| TypePromotionError("at least one array or dtype is required".into()))?;
    let candidates = common
        .iter()
        .filter(|candidate| {
            common.iter().all(|other| {
                bounds
                    .get(*candidate)
                    .is_some_and(|set| set.contains(other))
            })
        })
        .cloned()
        .collect::<Vec<_>>();
    let result = if candidates.len() == 1 {
        Ok(candidates[0].clone())
    } else {
        let message = if candidates.is_empty() {
            source_promotion_error(config, nodes)
        } else {
            return Err(non_unique_lub_error(nodes, &candidates));
        };
        Err(TypePromotionError(message))
    };

    if let Ok(value) = &result {
        cache
            .lock()
            .expect("least-upper-bound cache lock poisoned")
            .insert(key, value.clone());
    }
    result
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TypePromotionError(pub String);

impl fmt::Display for TypePromotionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for TypePromotionError {}

fn source_node_repr(input: &DTypeInput) -> String {
    match input {
        DTypeInput::Strong(dtype) => format!("dtype({})", python_repr(&dtype.to_string())),
        DTypeInput::Array(value) => format!("dtype({})", python_repr(&value.dtype.to_string())),
        DTypeInput::Weak(WeakScalar::Int) => "<class 'int'>".to_owned(),
        DTypeInput::Weak(WeakScalar::Float) => "<class 'float'>".to_owned(),
        DTypeInput::Weak(WeakScalar::Complex) => "<class 'complex'>".to_owned(),
        DTypeInput::Extended(dtype) => dtype.to_string(),
    }
}

fn source_nodes_repr(inputs: &[DTypeInput]) -> String {
    let values = inputs.iter().map(source_node_repr).collect::<Vec<_>>();
    match values.as_slice() {
        [] => "()".to_owned(),
        [value] => format!("({},)", value),
        values => format!("({})", values.join(", ")),
    }
}

fn source_candidates_repr(candidates: &[DTypeInput]) -> String {
    let mut values = candidates.iter().map(source_node_repr).collect::<Vec<_>>();
    values.sort();
    format!("{{{}}}", values.join(", "))
}

fn non_unique_lub_error(nodes: &[DTypeInput], candidates: &[DTypeInput]) -> TypePromotionError {
    TypePromotionError(format!(
        "Internal Type Promotion error: {} do not have a unique least upper bound on the specified lattice; options are {}. This is an unexpected error in JAX's internal logic; please report it to the JAX maintainers.",
        source_nodes_repr(nodes),
        source_candidates_repr(candidates)
    ))
}

fn promotion_inputs_text(inputs: &[DTypeInput]) -> String {
    let values = inputs
        .iter()
        .map(|input| match input {
            DTypeInput::Strong(dtype) => dtype.to_string(),
            DTypeInput::Array(value) => value.dtype.to_string(),
            DTypeInput::Weak(WeakScalar::Int) => "<class 'int'>".to_owned(),
            DTypeInput::Weak(WeakScalar::Float) => "<class 'float'>".to_owned(),
            DTypeInput::Weak(WeakScalar::Complex) => "<class 'complex'>".to_owned(),
            DTypeInput::Extended(dtype) => dtype.to_string(),
        })
        .collect::<Vec<_>>();
    match values.as_slice() {
        [] => "()".to_owned(),
        [value] => format!("({},)", python_repr(value)),
        values => format!(
            "({})",
            values
                .iter()
                .map(|value| python_repr(value))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn source_promotion_error(config: &DtypeConfig, inputs: &[DTypeInput]) -> String {
    if config.numpy_dtype_promotion == NumpyDtypePromotion::Strict {
        return format!(
            "Input dtypes {} have no available implicit dtype promotion path when jax_numpy_dtype_promotion=strict. Try explicitly casting inputs to the desired output type, or set jax_numpy_dtype_promotion=standard.",
            promotion_inputs_text(inputs)
        );
    }
    let dtypes = inputs
        .iter()
        .filter_map(|input| match input {
            DTypeInput::Strong(dtype) => Some(*dtype),
            _ => None,
        })
        .collect::<Vec<_>>();
    let (family, width) = if dtypes.iter().any(|dtype| {
        matches!(
            dtype,
            DType::Float8E3M4
                | DType::Float8E4M3
                | DType::Float8E4M3B11Fnuz
                | DType::Float8E4M3Fn
                | DType::Float8E4M3Fnuz
                | DType::Float8E5M2
                | DType::Float8E5M2Fnuz
                | DType::Float8E5M3Fnu
                | DType::Float8E8M0Fnu
        )
    }) {
        ("floats", "8")
    } else if dtypes
        .iter()
        .any(|dtype| matches!(dtype, DType::Float6E2M3Fn | DType::Float6E3M2Fn))
    {
        ("floats", "6")
    } else if dtypes
        .iter()
        .any(|dtype| matches!(dtype, DType::Float4E2M1Fn))
    {
        ("floats", "4")
    } else if dtypes.iter().any(|dtype| {
        matches!(
            dtype,
            DType::Int1 | DType::Int2 | DType::Int4 | DType::Uint1 | DType::Uint2 | DType::Uint4
        )
    }) {
        ("integers", "1, 2 and 4")
    } else if dtypes
        .iter()
        .any(|dtype| matches!(dtype, DType::Bcomplex32 | DType::Complex32))
    {
        ("complex floats", "32")
    } else {
        return format!(
            "Input dtypes {} have no available implicit dtype promotion path. Try explicitly casting inputs to the desired output type.",
            promotion_inputs_text(inputs)
        );
    };
    if family == "integers" {
        return format!(
            "Input dtypes {} have no available implicit dtype promotion path. To avoid unintended promotion, 1-bit, 2-bit and 4-bit integers do not support implicit promotion. If you'd like your inputs to be promoted to another type, you can do so explicitly using e.g. x.astype('int32')",
            promotion_inputs_text(inputs)
        );
    }
    if family == "complex floats" {
        return format!(
            "Input dtypes {} have no available implicit dtype promotion path. To avoid unintended promotion, 32-bit complex floats do not support implicit promotion. If you'd like your inputs to be promoted to another type, you can do so explicitly using e.g. x.astype('complex64')",
            promotion_inputs_text(inputs)
        );
    }
    let detail = format!(
        "{width}-bit {family} do not support implicit promotion. If you'd like your inputs to be promoted to another type, you can do so explicitly using e.g. x.astype('float32')"
    );
    format!(
        "Input dtypes {} have no available implicit dtype promotion path. To avoid unintended promotion, {detail}",
        promotion_inputs_text(inputs)
    )
}

pub fn promote_types(
    config: &DtypeConfig,
    left: DTypeInput,
    right: DTypeInput,
) -> Result<DType, TypePromotionError> {
    let (result, _) = raw_lattice_builtin_result_type(config, &[left, right])?;
    Ok(result)
}

/// Result of source dtype promotion. Extended values retain their concrete
/// owner and value; they are not collapsed to a display-name-only dtype.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum DtypeResult {
    Builtin(DType),
    Extended(ExtendedDType),
}

impl From<DtypeResult> for DtypeValue {
    fn from(value: DtypeResult) -> Self {
        match value {
            DtypeResult::Builtin(dtype) => dtype.into(),
            DtypeResult::Extended(dtype) => DtypeValue::new(dtype),
        }
    }
}

impl DtypeResult {
    pub fn builtin(self) -> Option<DType> {
        match self {
            Self::Builtin(dtype) => Some(dtype),
            Self::Extended(_) => None,
        }
    }
}

impl From<DType> for DtypeResult {
    fn from(value: DType) -> Self {
        Self::Builtin(value)
    }
}

impl From<ExtendedDType> for DtypeResult {
    fn from(value: ExtendedDType) -> Self {
        Self::Extended(value)
    }
}

impl PartialEq<DType> for DtypeResult {
    fn eq(&self, other: &DType) -> bool {
        matches!(self, Self::Builtin(dtype) if dtype == other)
    }
}

fn rich_lattice_result_type(
    config: &DtypeConfig,
    inputs: &[DTypeInput],
) -> Result<(DtypeResult, bool), TypePromotionError> {
    if inputs.is_empty() {
        return Err(TypePromotionError(
            "at least one array or dtype is required".into(),
        ));
    }

    for input in inputs {
        let node = lattice_node(input);
        if !node_available(config, &node) {
            return Err(TypePromotionError(format!(
                "dtype={} is not a valid dtype for JAX type promotion.",
                source_node_repr(&node)
            )));
        }
    }

    // Source lattice_result_type permits identical extended values through
    // this trivial path, while unequal extended values have no LUB.
    if inputs.len() == 1 {
        return Ok((
            match &inputs[0] {
                DTypeInput::Strong(dtype) => DtypeResult::Builtin(*dtype),
                DTypeInput::Array(value) => DtypeResult::Builtin(value.dtype),
                DTypeInput::Weak(weak) => DtypeResult::Builtin(match weak {
                    WeakScalar::Int => default_int_dtype(config),
                    WeakScalar::Float => default_float_dtype(config),
                    WeakScalar::Complex => default_complex_dtype(config),
                }),
                DTypeInput::Extended(value) => DtypeResult::Extended(value.clone()),
            },
            matches!(
                inputs[0],
                DTypeInput::Weak(_)
                    | DTypeInput::Array(ArrayDType {
                        weak_type: true,
                        ..
                    })
            ),
        ));
    }
    if inputs
        .iter()
        .map(lattice_node)
        .collect::<HashSet<_>>()
        .len()
        == 1
    {
        let first = lattice_node(&inputs[0]);
        return Ok((
            match first {
                DTypeInput::Strong(dtype) => DtypeResult::Builtin(dtype),
                DTypeInput::Weak(weak) => DtypeResult::Builtin(match weak {
                    WeakScalar::Int => default_int_dtype(config),
                    WeakScalar::Float => default_float_dtype(config),
                    WeakScalar::Complex => default_complex_dtype(config),
                }),
                DTypeInput::Extended(value) => DtypeResult::Extended(value),
                DTypeInput::Array(_) => unreachable!(),
            },
            matches!(
                inputs[0],
                DTypeInput::Weak(_)
                    | DTypeInput::Array(ArrayDType {
                        weak_type: true,
                        ..
                    })
            ),
        ));
    }

    let nodes = inputs.iter().map(lattice_node).collect::<Vec<_>>();
    if nodes
        .iter()
        .any(|node| matches!(node, DTypeInput::Extended(_)))
    {
        return Err(TypePromotionError(source_promotion_error(config, inputs)));
    }
    let candidate = least_upper_bound(config, &nodes)?;
    match &candidate {
        DTypeInput::Strong(dtype) => Ok((DtypeResult::Builtin(*dtype), false)),
        DTypeInput::Weak(weak) => Ok((
            DtypeResult::Builtin(match weak {
                WeakScalar::Int => default_int_dtype(config),
                WeakScalar::Float => default_float_dtype(config),
                WeakScalar::Complex => default_complex_dtype(config),
            }),
            true,
        )),
        DTypeInput::Array(_) | DTypeInput::Extended(_) => unreachable!(),
    }
}

/// Source `lattice_result_type`: explicit dtype inputs are canonicalized at
/// this shared front door; pre-existing ArrayDType values are not.
pub fn lattice_result_type(
    config: &DtypeConfig,
    inputs: &[DTypeInput],
) -> Result<(DtypeResult, bool), DtypePromotionError> {
    let normalized = inputs
        .iter()
        .map(|input| match input {
            DTypeInput::Strong(dtype) => {
                canonicalize_explicit_dtype_with_name(config, *dtype, Some("dtype"))
                    .map(DTypeInput::Strong)
                    .map_err(DtypePromotionError::Dtype)
            }
            input => Ok(input.clone()),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let (result, weak) =
        rich_lattice_result_type(config, &normalized).map_err(DtypePromotionError::Promotion)?;
    let weak = weak && !matches!(result, DtypeResult::Builtin(DType::Bool));
    Ok((result, weak))
}

/// Builtin-only compatibility helper for callers whose result is a DType.
pub fn lattice_builtin_result_type(
    config: &DtypeConfig,
    inputs: &[DTypeInput],
) -> Result<(DType, bool), DtypePromotionError> {
    let (result, weak) = lattice_result_type(config, inputs)?;
    match result {
        DtypeResult::Builtin(dtype) => Ok((dtype, weak)),
        DtypeResult::Extended(_) => Err(DtypePromotionError::Promotion(TypePromotionError(
            "extended dtypes are only valid through result_type".into(),
        ))),
    }
}

fn raw_lattice_builtin_result_type(
    config: &DtypeConfig,
    inputs: &[DTypeInput],
) -> Result<(DType, bool), TypePromotionError> {
    let (result, weak) = rich_lattice_result_type(config, inputs)?;
    match result {
        DtypeResult::Builtin(dtype) => Ok((dtype, weak && dtype != DType::Bool)),
        DtypeResult::Extended(_) => Err(TypePromotionError(
            "extended dtypes do not participate in direct promote_types".into(),
        )),
    }
}

pub fn result_type_with_weak_flag(
    config: &DtypeConfig,
    inputs: &[DTypeInput],
) -> Result<(DtypeResult, bool), DtypePromotionError> {
    let (mut result, weak) = lattice_result_type(config, inputs)?;
    if weak && let DtypeResult::Builtin(dtype) = result {
        result = DtypeResult::Builtin(match dtype.kind() {
            DTypeKind::SignedInteger => default_int_dtype(config),
            DTypeKind::UnsignedInteger => default_uint_dtype(config),
            DTypeKind::RealFloating => default_float_dtype(config),
            DTypeKind::ComplexFloating => default_complex_dtype(config),
            _ => dtype,
        });
    }
    Ok((result, weak))
}

pub fn result_type(
    config: &DtypeConfig,
    inputs: &[DTypeInput],
) -> Result<DtypeResult, DtypePromotionError> {
    Ok(result_type_with_weak_flag(config, inputs)?.0)
}

pub fn safe_to_cast(
    config: &DtypeConfig,
    input: DTypeInput,
    output: DTypeInput,
) -> Result<bool, DtypePromotionError> {
    let input_dtype = dtype_of_safe_cast_input(config, &input)?;
    let output_dtype = dtype_of_safe_cast_input(config, &output)?;
    if input_dtype == output_dtype {
        return Ok(true);
    }
    let output_input = match &output_dtype {
        DtypeResult::Builtin(dtype) => DTypeInput::Strong(*dtype),
        DtypeResult::Extended(dtype) => DTypeInput::Extended(dtype.clone()),
    };
    Ok(result_type(config, &[input, output_input])? == output_dtype)
}

fn dtype_of_safe_cast_input(
    config: &DtypeConfig,
    input: &DTypeInput,
) -> Result<DtypeResult, DtypePromotionError> {
    match input {
        DTypeInput::Strong(dtype) => {
            canonicalize_explicit_dtype_with_name(config, *dtype, Some("dtype"))
                .map(DtypeResult::Builtin)
                .map_err(DtypePromotionError::Dtype)
        }
        DTypeInput::Array(value) => Ok(DtypeResult::Builtin(value.dtype)),
        DTypeInput::Weak(WeakScalar::Int) => Ok(DtypeResult::Builtin(default_int_dtype(config))),
        DTypeInput::Weak(WeakScalar::Float) => {
            Ok(DtypeResult::Builtin(default_float_dtype(config)))
        }
        DTypeInput::Weak(WeakScalar::Complex) => {
            Ok(DtypeResult::Builtin(default_complex_dtype(config)))
        }
        DTypeInput::Extended(value) => Ok(DtypeResult::Extended(value.clone())),
    }
}

pub trait ShortDtypeName {
    fn short_name(&self) -> String;
    fn cache_key(&self) -> DtypeResult;
}

impl ShortDtypeName for DType {
    fn short_name(&self) -> String {
        self.name()
            .to_owned()
            .replace("float", "f")
            .replace("uint", "u")
            .replace("int", "i")
            .replace("complex", "c")
    }

    fn cache_key(&self) -> DtypeResult {
        DtypeResult::Builtin(*self)
    }
}

impl ShortDtypeName for ExtendedDType {
    fn short_name(&self) -> String {
        self.to_string()
    }

    fn cache_key(&self) -> DtypeResult {
        DtypeResult::Extended(self.clone())
    }
}

impl ShortDtypeName for &DType {
    fn short_name(&self) -> String {
        (*self).short_name()
    }
    fn cache_key(&self) -> DtypeResult {
        (*self).cache_key()
    }
}

impl ShortDtypeName for &ExtendedDType {
    fn short_name(&self) -> String {
        (*self).short_name()
    }
    fn cache_key(&self) -> DtypeResult {
        (*self).cache_key()
    }
}

static SHORT_DTYPE_NAME_CACHE: OnceLock<Mutex<HashMap<DtypeResult, String>>> = OnceLock::new();

pub fn short_dtype_name<T: ShortDtypeName>(dtype: T) -> String {
    let key = dtype.cache_key();
    let cache = SHORT_DTYPE_NAME_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(value) = cache.lock().expect("dtype name cache poisoned").get(&key) {
        return value.clone();
    }
    let value = dtype.short_name();
    cache
        .lock()
        .expect("dtype name cache poisoned")
        .insert(key, value.clone());
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_names_and_effect_metadata_are_distinct() {
        assert_eq!(DType::Float8E4M3Fn.to_string(), "float8_e4m3fn");
        let value: DtypeValue = DType::Float32.into();
        let shape = ShapeDtype::new([ShapeDim::from(2_u64)], value);
        assert_eq!(shape.shape, vec![ShapeDim::from(2_u64)]);
        assert_eq!(shape.dtype.display(), "float32");
        assert_ne!(DType::Int4, DType::Int8);
    }

    #[test]
    fn canonicalization_and_explicit_x64_are_configured() {
        let x32 = DtypeConfig::default();
        assert_eq!(canonicalize_dtype(&x32, DType::Int64), DType::Int32);
        assert_eq!(
            canonicalize_explicit_dtype(&x32, DType::Int64).unwrap(),
            DType::Int32
        );
        let error = DtypeConfig {
            explicit_x64_dtypes: ExplicitX64Mode::Error,
            ..x32
        };
        assert!(matches!(
            canonicalize_explicit_dtype(&error, DType::Int64),
            Err(DtypeError::ExplicitX64Unavailable { .. })
        ));
        let x64 = DtypeConfig {
            enable_x64: true,
            ..x32
        };
        assert_eq!(canonicalize_dtype(&x64, DType::Int64), DType::Int64);
    }

    #[test]
    fn weak_and_strong_promotion_preserve_source_distinction() {
        let config = DtypeConfig::default();
        assert_eq!(
            promote_types(
                &config,
                DTypeInput::Strong(DType::Float16),
                DTypeInput::Weak(WeakScalar::Float)
            )
            .unwrap(),
            DType::Float16
        );
        assert_eq!(
            lattice_result_type(
                &config,
                &[
                    DTypeInput::Weak(WeakScalar::Int),
                    DTypeInput::Weak(WeakScalar::Float)
                ]
            )
            .unwrap(),
            (DtypeResult::Builtin(DType::Float32), true)
        );
        let strict = DtypeConfig {
            numpy_dtype_promotion: NumpyDtypePromotion::Strict,
            ..config
        };
        assert!(
            promote_types(
                &strict,
                DTypeInput::Strong(DType::Int32),
                DTypeInput::Strong(DType::Float32)
            )
            .is_err()
        );
    }

    #[test]
    fn least_upper_bound_cache_wraps_real_lub_and_preserves_key_dimensions() {
        let config = DtypeConfig::default();
        let cache = Mutex::new(LeastUpperBoundCache::new());
        let nodes = [
            DTypeInput::Strong(DType::Int32),
            DTypeInput::Strong(DType::Float32),
        ];
        assert_eq!(
            least_upper_bound_with_cache(&config, &nodes, &cache).unwrap(),
            DTypeInput::Strong(DType::Float32)
        );
        assert_eq!(
            least_upper_bound_with_cache(&config, &nodes, &cache).unwrap(),
            DTypeInput::Strong(DType::Float32)
        );
        assert_eq!(cache.lock().unwrap().hits, 1);
        assert_eq!(cache.lock().unwrap().misses, 1);

        let failure_config = DtypeConfig {
            available_dtypes: &[DType::Int32],
            ..config
        };
        let invalid_nodes = [
            DTypeInput::Strong(DType::Float32),
            DTypeInput::Strong(DType::Int32),
        ];
        assert!(least_upper_bound_with_cache(&failure_config, &invalid_nodes, &cache).is_err());
        assert!(least_upper_bound_with_cache(&failure_config, &invalid_nodes, &cache).is_err());
        assert_eq!(cache.lock().unwrap().misses, 3);
        assert_eq!(cache.lock().unwrap().entries.len(), 1);

        let first = least_upper_bound_key(&config, &nodes);
        let reversed_nodes = [
            DTypeInput::Strong(DType::Float32),
            DTypeInput::Strong(DType::Int32),
        ];
        let reversed = least_upper_bound_key(&config, &reversed_nodes);
        let duplicate_nodes = [
            DTypeInput::Strong(DType::Int32),
            DTypeInput::Strong(DType::Float32),
            DTypeInput::Strong(DType::Float32),
        ];
        let duplicate = least_upper_bound_key(&config, &duplicate_nodes);
        assert_ne!(first, reversed);
        assert_ne!(first, duplicate);
        assert_ne!(
            first,
            least_upper_bound_key(
                &DtypeConfig {
                    enable_x64: true,
                    ..config
                },
                &nodes,
            )
        );
        assert_ne!(
            first,
            least_upper_bound_key(
                &DtypeConfig {
                    numpy_dtype_promotion: NumpyDtypePromotion::Strict,
                    ..config
                },
                &nodes,
            )
        );
        assert_ne!(
            first,
            least_upper_bound_key(
                &DtypeConfig {
                    available_dtypes: &[DType::Bool, DType::Int32],
                    ..config
                },
                &nodes,
            )
        );

        // Touch the first real result before filling the cache. The second
        // real result should then be the oldest and be evicted first.
        assert!(least_upper_bound_with_cache(&config, &nodes, &cache).is_ok());
        assert!(least_upper_bound_with_cache(&config, &reversed_nodes, &cache).is_ok());
        assert!(least_upper_bound_with_cache(&config, &nodes, &cache).is_ok());
        for length in 2..=LeastUpperBoundCache::CAPACITY {
            let values = vec![DTypeInput::Strong(DType::Int32); length];
            assert!(least_upper_bound_with_cache(&config, &values, &cache).is_ok());
        }
        let hits_before = cache.lock().unwrap().hits;
        assert!(least_upper_bound_with_cache(&config, &nodes, &cache).is_ok());
        assert_eq!(cache.lock().unwrap().hits, hits_before + 1);
        let misses_before = cache.lock().unwrap().misses;
        assert!(least_upper_bound_with_cache(&config, &reversed_nodes, &cache).is_ok());
        assert_eq!(cache.lock().unwrap().misses, misses_before + 1);
    }

    #[test]
    fn promotion_input_text_matches_python_tuple_repr() {
        assert_eq!(promotion_inputs_text(&[]), "()");
        assert_eq!(
            promotion_inputs_text(&[DTypeInput::Strong(DType::Int32)]),
            "('int32',)"
        );
        assert_eq!(
            promotion_inputs_text(&[
                DTypeInput::Weak(WeakScalar::Int),
                DTypeInput::Strong(DType::Float32)
            ]),
            "(\"<class 'int'>\", 'float32')"
        );
    }

    #[test]
    fn source_promotion_errors_keep_invalid_and_non_unique_text() {
        let invalid = DtypeConfig {
            available_dtypes: &[DType::Int32],
            ..DtypeConfig::default()
        };
        let error = promote_types(
            &invalid,
            DTypeInput::Strong(DType::Float32),
            DTypeInput::Strong(DType::Int32),
        )
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            "dtype=dtype('float32') is not a valid dtype for JAX type promotion."
        );
        assert_eq!(
            non_unique_lub_error(
                &[
                    DTypeInput::Strong(DType::Int32),
                    DTypeInput::Strong(DType::Float32),
                ],
                &[
                    DTypeInput::Strong(DType::Float32),
                    DTypeInput::Strong(DType::Complex64)
                ],
            )
            .to_string(),
            "Internal Type Promotion error: (dtype('int32'), dtype('float32')) do not have a unique least upper bound on the specified lattice; options are {dtype('complex64'), dtype('float32')}. This is an unexpected error in JAX's internal logic; please report it to the JAX maintainers."
        );
    }

    #[test]
    fn real_lub_cache_concurrent_misses_are_safe() {
        let cache = std::sync::Arc::new(Mutex::new(LeastUpperBoundCache::new()));
        let config = DtypeConfig::default();
        let nodes = vec![
            DTypeInput::Strong(DType::Int32),
            DTypeInput::Strong(DType::Float32),
        ];
        let handles = (0..2)
            .map(|_| {
                let cache = std::sync::Arc::clone(&cache);
                let nodes = nodes.clone();
                std::thread::spawn(move || {
                    least_upper_bound_with_cache(&config, &nodes, &cache).unwrap()
                })
            })
            .collect::<Vec<_>>();
        for handle in handles {
            assert_eq!(handle.join().unwrap(), DTypeInput::Strong(DType::Float32));
        }
        assert_eq!(cache.lock().unwrap().entries.len(), 1);
    }
}

// ---------------------------------------------------------------------------
// Primal/tangent dtype helpers
// ---------------------------------------------------------------------------

/// A dtype that may be an extended dtype.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum DynDType {
    Builtin(DType),
    Extended(ExtendedDType),
}

/// Source `is_inexact`: floating-point (real or complex) dtypes.
pub const fn is_inexact(dtype: DType) -> bool {
    matches!(
        dtype.kind(),
        DTypeKind::RealFloating | DTypeKind::ComplexFloating
    )
}

/// Source `primal_tangent_dtype`: build the extended dtype carrying both dtypes.
pub fn primal_tangent_dtype(
    primal_dtype: DType,
    tangent_dtype: DType,
    name: Option<&str>,
) -> PrimalTangentDType {
    let name = name.map(str::to_owned).unwrap_or_else(|| {
        format!(
            "PrimalTangentDType{{{}/{}}}",
            short_dtype_name(primal_dtype),
            short_dtype_name(tangent_dtype)
        )
    });
    PrimalTangentDType::new(primal_dtype, tangent_dtype, name)
}

fn dtype_error_to_source(error: DtypeError) -> SourceError {
    let class = match &error {
        DtypeError::ExplicitX64Unavailable { .. } => SourceErrorClass::ValueError,
        DtypeError::Warning(_) => SourceErrorClass::RuntimeWarning,
        DtypeError::Finfo(_)
        | DtypeError::InvalidDtype(_)
        | DtypeError::InvalidScalarType
        | DtypeError::IntegerOverflow { .. }
        | DtypeError::UnsupportedPromotion(_) => SourceErrorClass::TypeError,
    };
    SourceError::new(class, error.to_string())
}

/// Source `check_and_canonicalize_user_dtype`.
///
/// The source also rejects array dtype arguments and resolves NumPy dtype
/// specifiers; the port's typed [`DynDType`] input cannot express those, so the
/// reachable source branches are "must be specified", extended passthrough, and
/// explicit-x64 canonicalization.
pub fn check_and_canonicalize_user_dtype(
    config: &DtypeConfig,
    dtype: Option<&DynDType>,
    fun_name: Option<&str>,
) -> Result<DynDType, SourceError> {
    let Some(dtype) = dtype else {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            "dtype must be specified.",
        ));
    };
    match dtype {
        DynDType::Extended(extended) => Ok(DynDType::Extended(extended.clone())),
        DynDType::Builtin(dtype) => {
            let canonical = canonicalize_explicit_dtype_with_name(config, *dtype, fun_name)
                .map_err(dtype_error_to_source)?;
            Ok(DynDType::Builtin(canonical))
        }
    }
}

// ---------------------------------------------------------------------------
// Weak scalar types and dtype/weak-type projection
// ---------------------------------------------------------------------------

/// Source `_registered_weak_types`.
static REGISTERED_WEAK_TYPES: LazyLock<Mutex<HashSet<std::any::TypeId>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

/// Source `_types_whose_dtype_should_not_be_canonicalized`.
static NON_CANONICALIZED_TYPES: LazyLock<Mutex<HashSet<std::any::TypeId>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

/// Source `register_weak_scalar_type`.
pub fn register_weak_scalar_type<T: 'static>() {
    REGISTERED_WEAK_TYPES
        .lock()
        .expect("weak scalar type registry lock poisoned")
        .insert(std::any::TypeId::of::<T>());
}

/// Source `register_type_whose_dtype_should_not_be_canonicalized`.
pub fn register_type_whose_dtype_should_not_be_canonicalized<T: 'static>() {
    NON_CANONICALIZED_TYPES
        .lock()
        .expect("non-canonicalized type registry lock poisoned")
        .insert(std::any::TypeId::of::<T>());
}

/// Whether a type was registered through
/// `register_type_whose_dtype_should_not_be_canonicalized`.
pub fn dtype_should_not_be_canonicalized(type_id: std::any::TypeId) -> bool {
    NON_CANONICALIZED_TYPES
        .lock()
        .expect("non-canonicalized type registry lock poisoned")
        .contains(&type_id)
}

fn default_weak_scalar_type(type_id: std::any::TypeId) -> bool {
    // Source `_weak_types = [int, float, complex]` mapped to the port's host
    // scalar representations.
    type_id == std::any::TypeId::of::<i64>()
        || type_id == std::any::TypeId::of::<i32>()
        || type_id == std::any::TypeId::of::<u64>()
        || type_id == std::any::TypeId::of::<usize>()
        || type_id == std::any::TypeId::of::<num_bigint::BigInt>()
        || type_id == std::any::TypeId::of::<f64>()
}

/// Source `is_weakly_typed`.
pub fn is_weakly_typed(value: &crate::_src::core::CoreIrValue) -> bool {
    let type_id = (&**value as &dyn std::any::Any).type_id();
    if default_weak_scalar_type(type_id)
        || REGISTERED_WEAK_TYPES
            .lock()
            .expect("weak scalar type registry lock poisoned")
            .contains(&type_id)
    {
        return true;
    }
    if let Some(aval) =
        (&**value as &dyn std::any::Any).downcast_ref::<crate::_src::core::AbstractValueRef>()
    {
        return aval.weak_type().unwrap_or(false);
    }
    if let Some(reference) =
        (&**value as &dyn std::any::Any).downcast_ref::<crate::_src::core::Ref>()
    {
        return reference.aval().weak_type().unwrap_or(false);
    }
    false
}

fn python_scalar_value_type(type_id: std::any::TypeId) -> bool {
    // Source `python_scalar_types = {bool, int, float, complex}`.
    type_id == std::any::TypeId::of::<bool>() || default_weak_scalar_type(type_id)
}

/// Source `is_weakly_typed_scalar`.
pub fn is_weakly_typed_scalar(value: &crate::_src::core::CoreIrValue) -> bool {
    if let Some(aval) =
        (&**value as &dyn std::any::Any).downcast_ref::<crate::_src::core::AbstractValueRef>()
    {
        if let Some(comparison) = aval.comparison() {
            return comparison.weak_type && comparison.shape.is_empty();
        }
        return aval.weak_type().unwrap_or(false);
    }
    python_scalar_value_type((&**value as &dyn std::any::Any).type_id())
}

/// Source `_dtype_and_weaktype`.
pub fn dtype_and_weaktype(
    value: &crate::_src::core::CoreIrValue,
) -> Result<(DType, bool), crate::_src::core::SourceError> {
    let aval = crate::_src::core::typeof_value(value)?;
    let shaped = match aval.ref_parts() {
        Some((inner, _)) => inner,
        None => aval,
    };
    let comparison = shaped.comparison().ok_or_else(|| {
        crate::_src::core::SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            "dtype_and_weaktype requires a shaped aval",
        )
    })?;
    Ok((comparison.dtype, is_weakly_typed(value)))
}
