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


mod promotion;

pub use self::promotion::*;
