//! Shape and dimension protocols from `jax._src.core`.
//!
//! This first slice intentionally stops at source-compatible dimension
//! canonicalization and memory-space conversion.  Tracers, arrays, sharding,
//! and abstract values are provider frontiers, not eager Rust fallbacks.

use std::error::Error;
use std::fmt;
use std::sync::Arc;

use num_bigint::BigInt;

use super::deprecations::python_repr;
use super::effects::{
    DimensionOwnerError, DimensionOwnerErrorClass, OwnedDimensionValue, ShapeDim,
};

/// Source error classes used by core's dynamic protocols.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SourceErrorClass {
    TypeError,
    JaxTypeError,
    ConcretizationTypeError,
    TracerIntegerConversionError,
    AttributeError,
    ProviderError,
    AssertionError,
}

impl SourceErrorClass {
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

/// An error from a source protocol, retaining its class and cause.
pub struct SourceError {
    pub class: SourceErrorClass,
    pub message: String,
    cause: Option<Arc<dyn Error + Send + Sync>>,
}

impl SourceError {
    pub fn new(class: SourceErrorClass, message: impl Into<String>) -> Self {
        Self {
            class,
            message: message.into(),
            cause: None,
        }
    }

    pub fn with_cause<E>(class: SourceErrorClass, message: impl Into<String>, cause: E) -> Self
    where
        E: Error + Send + Sync + 'static,
    {
        Self {
            class,
            message: message.into(),
            cause: Some(Arc::new(cause)),
        }
    }

    pub fn cause(&self) -> Option<&(dyn Error + 'static)> {
        self.cause
            .as_deref()
            .map(|error| error as &(dyn Error + 'static))
    }
}

impl fmt::Debug for SourceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SourceError")
            .field("class", &self.class)
            .field("message", &self.message)
            .field("cause", &self.cause.as_ref().map(ToString::to_string))
            .finish()
    }
}

impl fmt::Display for SourceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for SourceError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.cause()
    }
}

/// Errors returned by the bounded core shape/memory slice.
pub enum CoreError {
    /// The public shape failure is a plain source `TypeError`. The caught
    /// protocol error is retained as Python-like handler context, not as an
    /// explicit `Error::source()` cause (`raise` had no `from` clause).
    InvalidShape {
        message: String,
        handler_context: Option<SourceError>,
    },
    /// A non-TypeError protocol failure propagates without being normalized.
    Source(SourceError),
    InvalidMemorySpace {
        message: String,
        cause: SourceError,
    },
}

impl CoreError {
    pub fn source_class(&self) -> Option<SourceErrorClass> {
        Some(match self {
            Self::InvalidShape { .. } => SourceErrorClass::TypeError,
            Self::Source(error) => error.class,
            Self::InvalidMemorySpace { cause, .. } => cause.class,
        })
    }

    pub fn cause_class(&self) -> Option<SourceErrorClass> {
        match self {
            Self::InvalidShape { .. } => None,
            Self::Source(error) => Some(error.class),
            Self::InvalidMemorySpace { cause, .. } => Some(cause.class),
        }
    }

    pub const fn is_type_error(&self) -> bool {
        match self {
            Self::InvalidShape { .. } => true,
            Self::Source(error) => error.class.is_type_error(),
            Self::InvalidMemorySpace { .. } => false,
        }
    }

    pub fn handler_context_class(&self) -> Option<SourceErrorClass> {
        match self {
            Self::InvalidShape {
                handler_context: Some(error),
                ..
            } => Some(error.class),
            _ => None,
        }
    }
}

impl From<SourceError> for CoreError {
    fn from(error: SourceError) -> Self {
        Self::Source(error)
    }
}

impl fmt::Debug for CoreError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape {
                message,
                handler_context,
            } => formatter
                .debug_struct("InvalidShape")
                .field("message", message)
                .field("handler_context", handler_context)
                .finish(),
            Self::Source(error) => formatter.debug_tuple("Source").field(error).finish(),
            Self::InvalidMemorySpace { message, cause } => formatter
                .debug_struct("InvalidMemorySpace")
                .field("message", message)
                .field("cause", cause)
                .finish(),
        }
    }
}

impl fmt::Display for CoreError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape { message, .. } | Self::InvalidMemorySpace { message, .. } => {
                formatter.write_str(message)
            }
            Self::Source(error) => error.fmt(formatter),
        }
    }
}

impl Error for CoreError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidShape { .. } => None,
            Self::Source(error) => Some(error),
            Self::InvalidMemorySpace { cause, .. } => Some(cause),
        }
    }
}

/// Result of the source `operator.index` protocol.
pub enum ShapeIndexError {
    TypeError(SourceError),
    NonTypeError(SourceError),
}

impl ShapeIndexError {
    pub fn type_error(message: impl Into<String>) -> Self {
        Self::TypeError(SourceError::new(SourceErrorClass::TypeError, message))
    }

    pub fn non_type_error(class: SourceErrorClass, message: impl Into<String>) -> Self {
        Self::NonTypeError(SourceError::new(class, message))
    }
}

/// Source dimension protocol. Implementors retain the original value when a
/// later `is_dim` probe accepts it; they must not project it through display.
pub trait ShapeDimensionInput {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError>;

    /// Equivalent to probing `dimension_as_value`; probe failures propagate.
    fn symbolic_dimension(&self) -> Result<bool, SourceError>;

    /// `Some(false)` is the source non-concrete-tracer fast path. Probe errors
    /// propagate here, while later index errors are swallowed by
    /// `is_constant_dim`, matching the Python helper's boundaries.
    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError>;

    /// Source type markers used by the invalid-shape JIT hint. A
    /// non-concrete state alone is insufficient: JAX also checks `Tracer`
    /// and `ShapedArray`.
    fn is_tracer(&self) -> bool {
        false
    }

    fn is_shaped_array(&self) -> bool {
        false
    }

    fn shaped_array_state(&self) -> Result<bool, SourceError> {
        Ok(self.is_shaped_array())
    }

    /// Return the original owner-backed dimension, not the result of a second
    /// index probe.
    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError>;

    fn source_repr(&self) -> String;

    fn origin_msg(&self) -> Option<String> {
        None
    }

    /// Fallible form used by invalid-shape diagnostics. AttributeError is
    /// handled by the caller as an absent source hook.
    fn origin_msg_result(&self) -> Result<Option<String>, SourceError> {
        Ok(self.origin_msg())
    }

    /// Model the source `hasattr` lookup separately from invoking the hook.
    fn origin_msg_lookup(&self) -> Result<bool, SourceError> {
        Ok(false)
    }
}

fn source_error_from_owner(error: DimensionOwnerError) -> SourceError {
    let class = match error.class {
        DimensionOwnerErrorClass::TypeError => SourceErrorClass::TypeError,
        DimensionOwnerErrorClass::JaxTypeError => SourceErrorClass::JaxTypeError,
        DimensionOwnerErrorClass::ConcretizationTypeError => {
            SourceErrorClass::ConcretizationTypeError
        }
        DimensionOwnerErrorClass::TracerIntegerConversionError => {
            SourceErrorClass::TracerIntegerConversionError
        }
        DimensionOwnerErrorClass::AttributeError => SourceErrorClass::AttributeError,
        DimensionOwnerErrorClass::ProviderError => SourceErrorClass::ProviderError,
        DimensionOwnerErrorClass::AssertionError => SourceErrorClass::AssertionError,
    };
    SourceError::new(class, error.message)
}

impl ShapeDimensionInput for OwnedDimensionValue {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        self.owner().source_index().map_err(|error| {
            let source_error = source_error_from_owner(error);
            if source_error.class.is_type_error() {
                ShapeIndexError::TypeError(source_error)
            } else {
                ShapeIndexError::NonTypeError(source_error)
            }
        })
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        self.owner()
            .symbolic_dimension()
            .map_err(source_error_from_owner)
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        self.owner()
            .tracer_concrete_state()
            .map_err(source_error_from_owner)
    }

    fn is_tracer(&self) -> bool {
        self.owner().is_tracer()
    }

    fn is_shaped_array(&self) -> bool {
        self.owner().is_shaped_array()
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Ok(ShapeDim::Owned(self.clone()))
    }

    fn source_repr(&self) -> String {
        self.owner().source_repr()
    }

    fn origin_msg(&self) -> Option<String> {
        self.owner().origin_msg()
    }

    fn origin_msg_result(&self) -> Result<Option<String>, SourceError> {
        self.owner()
            .origin_msg_result()
            .map_err(source_error_from_owner)
    }

    fn origin_msg_lookup(&self) -> Result<bool, SourceError> {
        self.owner()
            .origin_msg_lookup()
            .map_err(source_error_from_owner)
    }

    fn shaped_array_state(&self) -> Result<bool, SourceError> {
        self.owner()
            .shaped_array_state()
            .map_err(source_error_from_owner)
    }
}

/// Source shape protocol. The callback is allowed to stop iteration at the
/// first error, and a second call is allowed for source diagnostics.
pub trait ShapeArgument {
    fn visit_dimensions(
        &self,
        visit: &mut dyn FnMut(
            &dyn ShapeDimensionInput,
        ) -> Result<ShapeVisitControl, ShapeInputError>,
    ) -> Result<(), ShapeInputError>;

    fn source_repr(&self) -> String;
}

/// Control returned by a shape visitor. `Stop` is successful short-circuiting
/// and cannot be confused with an input/provider error.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShapeVisitControl {
    Continue,
    Stop,
}

pub enum ShapeInputError {
    TypeError(SourceError),
    NonTypeError(SourceError),
    Core(CoreError),
}

impl fmt::Debug for ShapeInputError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TypeError(error) => formatter.debug_tuple("TypeError").field(error).finish(),
            Self::NonTypeError(error) => {
                formatter.debug_tuple("NonTypeError").field(error).finish()
            }
            Self::Core(error) => formatter.debug_tuple("Core").field(error).finish(),
        }
    }
}

fn source_shape_repr<D: ShapeDimensionInput>(values: &[D]) -> String {
    let mut result = String::from("[");
    for (index, value) in values.iter().enumerate() {
        if index != 0 {
            result.push_str(", ");
        }
        result.push_str(&value.source_repr());
    }
    result.push(']');
    result
}

impl<D> ShapeArgument for [D]
where
    D: ShapeDimensionInput,
{
    fn visit_dimensions(
        &self,
        visit: &mut dyn FnMut(
            &dyn ShapeDimensionInput,
        ) -> Result<ShapeVisitControl, ShapeInputError>,
    ) -> Result<(), ShapeInputError> {
        for value in self {
            if visit(value)? == ShapeVisitControl::Stop {
                break;
            }
        }
        Ok(())
    }

    fn source_repr(&self) -> String {
        source_shape_repr(self)
    }
}

impl<D> ShapeArgument for Vec<D>
where
    D: ShapeDimensionInput,
{
    fn visit_dimensions(
        &self,
        visit: &mut dyn FnMut(
            &dyn ShapeDimensionInput,
        ) -> Result<ShapeVisitControl, ShapeInputError>,
    ) -> Result<(), ShapeInputError> {
        self.as_slice().visit_dimensions(visit)
    }

    fn source_repr(&self) -> String {
        source_shape_repr(self)
    }
}

impl<D, const N: usize> ShapeArgument for [D; N]
where
    D: ShapeDimensionInput,
{
    fn visit_dimensions(
        &self,
        visit: &mut dyn FnMut(
            &dyn ShapeDimensionInput,
        ) -> Result<ShapeVisitControl, ShapeInputError>,
    ) -> Result<(), ShapeInputError> {
        self.as_slice().visit_dimensions(visit)
    }

    fn source_repr(&self) -> String {
        source_shape_repr(self)
    }
}

macro_rules! impl_integer_dimension {
    ($($ty:ty),* $(,)?) => {
        $(
            impl ShapeDimensionInput for $ty {
                fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
                    Ok(BigInt::from(*self))
                }

                fn symbolic_dimension(&self) -> Result<bool, SourceError> {
                    Ok(false)
                }

                fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
                    Ok(None)
                }

                fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
                    Ok(ShapeDim::Integer(BigInt::from(*self)))
                }

                fn source_repr(&self) -> String {
                    self.to_string()
                }
            }

            impl ShapeArgument for $ty {
                fn visit_dimensions(
                    &self,
                    visit: &mut dyn FnMut(&dyn ShapeDimensionInput) -> Result<ShapeVisitControl, ShapeInputError>,
                ) -> Result<(), ShapeInputError> {
                    visit(self).map(|_| ())
                }

                fn source_repr(&self) -> String {
                    self.to_string()
                }
            }
        )*
    };
}

impl_integer_dimension!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

impl ShapeDimensionInput for bool {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        Ok(BigInt::from(u8::from(*self)))
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        Ok(false)
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        Ok(None)
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Ok(ShapeDim::Integer(BigInt::from(u8::from(*self))))
    }

    fn source_repr(&self) -> String {
        if *self { "True" } else { "False" }.to_owned()
    }
}

impl ShapeArgument for bool {
    fn visit_dimensions(
        &self,
        visit: &mut dyn FnMut(
            &dyn ShapeDimensionInput,
        ) -> Result<ShapeVisitControl, ShapeInputError>,
    ) -> Result<(), ShapeInputError> {
        visit(self).map(|_| ())
    }

    fn source_repr(&self) -> String {
        if *self { "True" } else { "False" }.to_owned()
    }
}

impl ShapeDimensionInput for BigInt {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        Ok(self.clone())
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        Ok(false)
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        Ok(None)
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Ok(ShapeDim::Integer(self.clone()))
    }

    fn source_repr(&self) -> String {
        self.to_string()
    }
}

impl ShapeArgument for BigInt {
    fn visit_dimensions(
        &self,
        visit: &mut dyn FnMut(
            &dyn ShapeDimensionInput,
        ) -> Result<ShapeVisitControl, ShapeInputError>,
    ) -> Result<(), ShapeInputError> {
        visit(self).map(|_| ())
    }

    fn source_repr(&self) -> String {
        self.to_string()
    }
}

macro_rules! impl_non_integer_dimension {
    ($($ty:ty),* $(,)?) => {
        $(
            impl ShapeDimensionInput for $ty {
                fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
                    Err(ShapeIndexError::type_error(
                        "'float' object cannot be interpreted as an integer",
                    ))
                }

                fn symbolic_dimension(&self) -> Result<bool, SourceError> {
                    Ok(false)
                }

                fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
                    Ok(None)
                }

                fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
                    Err(SourceError::new(
                        SourceErrorClass::ProviderError,
                        "non-integer dimension has no canonical shape value",
                    ))
                }

                fn source_repr(&self) -> String {
                    python_float_repr(
                        format!("{self:?}"),
                        self.is_nan(),
                        self.is_infinite(),
                        self.is_sign_negative(),
                        *self == 0.0,
                    )
                }
            }
        )*
    };
}

impl_non_integer_dimension!(f32, f64);

fn python_float_repr(
    rendered: String,
    is_nan: bool,
    is_infinite: bool,
    is_negative: bool,
    is_zero: bool,
) -> String {
    if is_nan {
        return "nan".to_owned();
    }
    if is_infinite {
        return if is_negative {
            "-inf".to_owned()
        } else {
            "inf".to_owned()
        };
    }
    if is_zero && is_negative {
        return "-0.0".to_owned();
    }
    let Some(marker) = rendered.find(['e', 'E']) else {
        return if rendered.contains('.') {
            rendered
        } else {
            format!("{rendered}.0")
        };
    };
    let (mantissa, exponent) = rendered.split_at(marker);
    let exponent = exponent[1..].parse::<i32>().unwrap_or(0);
    if !(..=-5).contains(&exponent) && exponent < 16 {
        return expand_float_mantissa(mantissa, exponent);
    }
    let exponent_sign = if exponent < 0 { '-' } else { '+' };
    let exponent_abs = exponent.unsigned_abs();
    format!("{mantissa}e{exponent_sign}{exponent_abs:02}",)
}

fn expand_float_mantissa(mantissa: &str, exponent: i32) -> String {
    let negative = mantissa.starts_with('-');
    let unsigned = mantissa.strip_prefix(['-', '+']).unwrap_or(mantissa);
    let decimal = unsigned.find('.');
    let digits = unsigned.replace('.', "");
    let decimal_position = decimal.unwrap_or(unsigned.len()) as i32 + exponent;
    let mut result = if decimal_position <= 0 {
        format!("0.{}{}", "0".repeat((-decimal_position) as usize), digits)
    } else if decimal_position as usize >= digits.len() {
        format!(
            "{}{}",
            digits,
            "0".repeat(decimal_position as usize - digits.len())
        )
    } else {
        let position = decimal_position as usize;
        format!("{}.{}", &digits[..position], &digits[position..])
    };
    if !result.contains('.') {
        result.push_str(".0");
    }
    if negative {
        result.insert(0, '-');
    }
    result
}

impl ShapeDimensionInput for String {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        Err(ShapeIndexError::type_error(
            "'str' object cannot be interpreted as an integer",
        ))
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        Ok(false)
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        Ok(None)
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "string is metadata, not a symbolic dimension owner",
        ))
    }

    fn source_repr(&self) -> String {
        python_repr(self)
    }
}

impl ShapeDimensionInput for &str {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        Err(ShapeIndexError::type_error(
            "'str' object cannot be interpreted as an integer",
        ))
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        Ok(false)
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        Ok(None)
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "string is metadata, not a symbolic dimension owner",
        ))
    }

    fn source_repr(&self) -> String {
        python_repr(self)
    }
}

impl ShapeDimensionInput for ShapeDim {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        match self {
            Self::Integer(value) => Ok(value.clone()),
            Self::Symbolic(_) => Err(ShapeIndexError::type_error(
                "symbolic dimension is not concretely indexable",
            )),
            Self::Owned(value) => value.source_index(),
        }
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        match self {
            Self::Symbolic(_) => Ok(true),
            Self::Owned(value) => value.symbolic_dimension(),
            Self::Integer(_) => Ok(false),
        }
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        match self {
            Self::Owned(value) => value.tracer_concrete_state(),
            _ => Ok(None),
        }
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Ok(self.clone())
    }

    fn source_repr(&self) -> String {
        format!("{self:?}")
    }
}

fn canonicalize_dimension_inner(
    dimension: &dyn ShapeDimensionInput,
) -> Result<ShapeDim, DimensionFailure> {
    match dimension.source_index() {
        Ok(value) => Ok(ShapeDim::Integer(value)),
        Err(ShapeIndexError::NonTypeError(error)) => Err(DimensionFailure::Source(error)),
        Err(ShapeIndexError::TypeError(error)) => match is_dim(dimension) {
            Ok(true) => dimension.as_shape_dim().map_err(|error| {
                if error.class.is_type_error() {
                    DimensionFailure::Type(error)
                } else {
                    DimensionFailure::Source(error)
                }
            }),
            Ok(false) => Err(DimensionFailure::Type(error)),
            Err(CoreError::Source(source)) if source.class.is_type_error() => {
                Err(DimensionFailure::Type(source))
            }
            Err(core) => Err(DimensionFailure::Core(core)),
        },
    }
}

enum DimensionFailure {
    Type(SourceError),
    Source(SourceError),
    Core(CoreError),
}

fn source_error_from_core(error: CoreError) -> SourceError {
    match error {
        CoreError::Source(source) => source,
        other => SourceError::new(SourceErrorClass::TypeError, other.to_string()),
    }
}

/// Source `is_symbolic_dim`: probe `dimension_as_value` and preserve failures.
pub fn is_symbolic_dim<D: ShapeDimensionInput + ?Sized>(value: &D) -> Result<bool, CoreError> {
    match value.symbolic_dimension() {
        Ok(result) => Ok(result),
        Err(error) if error.class == SourceErrorClass::AttributeError => Ok(false),
        Err(error) => Err(CoreError::from(error)),
    }
}

/// Source `is_constant_dim`: non-concrete tracers are false; all later probe
/// failures are swallowed by the predicate.
pub fn is_constant_dim<D: ShapeDimensionInput + ?Sized>(value: &D) -> Result<bool, CoreError> {
    if value.is_tracer()
        && let Some(false) = value.tracer_concrete_state().map_err(CoreError::from)?
    {
        return Ok(false);
    }
    Ok(value.source_index().is_ok())
}

/// Source `is_dim`: symbolic probe first, then constant probe.
pub fn is_dim<D: ShapeDimensionInput + ?Sized>(value: &D) -> Result<bool, CoreError> {
    if is_symbolic_dim(value)? {
        return Ok(true);
    }
    is_constant_dim(value)
}

fn invalid_shape<T, S: ShapeArgument + ?Sized>(
    shape: &S,
    context: &str,
    cause: SourceError,
) -> Result<T, CoreError> {
    let mut message = format!(
        "Shapes must be 1D sequences of concrete values of integer type, got {}.",
        shape.source_repr()
    );
    if !context.is_empty() {
        message.push_str(&format!(" {context}."));
    }

    let mut nonconcrete_tracer = false;
    let first_pass = shape.visit_dimensions(&mut |dimension| {
        if dimension.is_tracer()
            && dimension
                .shaped_array_state()
                .map_err(|error| ShapeInputError::Core(CoreError::from(error)))?
            && matches!(
                dimension
                    .tracer_concrete_state()
                    .map_err(|error| ShapeInputError::Core(CoreError::from(error)))?,
                Some(false)
            )
        {
            nonconcrete_tracer = true;
            return Ok(ShapeVisitControl::Stop);
        }
        Ok(ShapeVisitControl::Continue)
    });
    match first_pass {
        Ok(()) => {}
        Err(ShapeInputError::Core(error)) => return Err(error),
        Err(ShapeInputError::TypeError(error) | ShapeInputError::NonTypeError(error)) => {
            return Err(CoreError::Source(error));
        }
    }
    if nonconcrete_tracer {
        message.push_str(
            "\nIf using `jit`, try using `static_argnums` or applying `jit` to smaller subfunctions.",
        );
        let origin_result = shape.visit_dimensions(&mut |dimension| {
            if !dimension.is_tracer() {
                return Ok(ShapeVisitControl::Continue);
            }
            match dimension.origin_msg_lookup() {
                Ok(false)
                | Err(SourceError {
                    class: SourceErrorClass::AttributeError,
                    ..
                }) => {}
                Ok(true) => match dimension.origin_msg_result() {
                    Ok(Some(origin)) => message.push_str(&origin),
                    Ok(None) => {}
                    Err(error) => {
                        return Err(ShapeInputError::Core(CoreError::Source(error)));
                    }
                },
                Err(error) => return Err(ShapeInputError::Core(CoreError::Source(error))),
            }
            Ok(ShapeVisitControl::Continue)
        });
        match origin_result {
            Ok(()) => {}
            Err(ShapeInputError::Core(error)) => return Err(error),
            Err(ShapeInputError::TypeError(error) | ShapeInputError::NonTypeError(error)) => {
                return Err(CoreError::Source(error));
            }
        }
    }

    Err(CoreError::InvalidShape {
        message,
        handler_context: Some(cause),
    })
}

/// Canonicalize a user-provided shape while preserving source iteration and
/// error boundaries.
pub fn canonicalize_shape<S: ShapeArgument + ?Sized>(
    shape: &S,
    context: &str,
) -> Result<Vec<ShapeDim>, CoreError> {
    let mut output = Vec::new();
    let result = shape.visit_dimensions(&mut |dimension| match canonicalize_dimension_inner(
        dimension,
    ) {
        Ok(value) => {
            output.push(value);
            Ok(ShapeVisitControl::Continue)
        }
        Err(DimensionFailure::Type(error)) => Err(ShapeInputError::TypeError(error)),
        Err(DimensionFailure::Source(error)) if error.class.is_type_error() => {
            Err(ShapeInputError::TypeError(error))
        }
        Err(DimensionFailure::Source(error)) => Err(ShapeInputError::NonTypeError(error)),
        Err(DimensionFailure::Core(error)) if error.is_type_error() => {
            Err(ShapeInputError::TypeError(source_error_from_core(error)))
        }
        Err(DimensionFailure::Core(error)) => Err(ShapeInputError::Core(error)),
    });
    match result {
        Ok(()) => Ok(output),
        Err(ShapeInputError::TypeError(error)) => invalid_shape(shape, context, error),
        Err(ShapeInputError::NonTypeError(error)) if error.class.is_type_error() => {
            invalid_shape(shape, context, error)
        }
        Err(ShapeInputError::NonTypeError(error)) => Err(CoreError::Source(error)),
        Err(ShapeInputError::Core(error)) if error.is_type_error() => {
            invalid_shape(shape, context, source_error_from_core(error))
        }
        Err(ShapeInputError::Core(error)) => Err(error),
    }
}

/// Canonicalize one dimension using the same source helper as shape values.
pub fn canonicalize_dim<D: ShapeDimensionInput>(
    dimension: &D,
    context: &str,
) -> Result<ShapeDim, CoreError> {
    let shape = OneDimension { dimension };
    match canonicalize_dimension_inner(dimension) {
        Ok(value) => Ok(value),
        Err(DimensionFailure::Type(error)) => invalid_shape(&shape, context, error),
        Err(DimensionFailure::Source(error)) if error.class.is_type_error() => {
            invalid_shape(&shape, context, error)
        }
        Err(DimensionFailure::Source(error)) => Err(CoreError::Source(error)),
        Err(DimensionFailure::Core(error)) if error.is_type_error() => {
            invalid_shape(&shape, context, source_error_from_core(error))
        }
        Err(DimensionFailure::Core(error)) => Err(error),
    }
}

struct OneDimension<'a> {
    dimension: &'a dyn ShapeDimensionInput,
}

impl ShapeArgument for OneDimension<'_> {
    fn visit_dimensions(
        &self,
        visit: &mut dyn FnMut(
            &dyn ShapeDimensionInput,
        ) -> Result<ShapeVisitControl, ShapeInputError>,
    ) -> Result<(), ShapeInputError> {
        visit(self.dimension).map(|_| ())
    }

    fn source_repr(&self) -> String {
        format!("({},)", self.dimension.source_repr())
    }
}

/// The source `MemorySpace` enum. Standard variants are singleton identities;
/// their hash is discriminant identity, not a name-string projection.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum MemorySpace {
    Device,
    Host,
    Any,
}

/// Provider-owned memory-kind values may be non-string, as in the source's
/// dynamically typed custom `memory_kind` attribute.
pub trait MemoryKindValue: Clone {
    fn device() -> Self;
    fn host() -> Self;
}

impl MemoryKindValue for String {
    fn device() -> Self {
        "device".to_owned()
    }

    fn host() -> Self {
        "pinned_host".to_owned()
    }
}

/// Source custom-memory-space protocol. `has_memory_kind` and
/// `memory_kind` are separate to preserve Python's `hasattr` then `getattr`
/// access boundary.
pub trait MemorySpaceValue {
    type Kind: MemoryKindValue;

    fn standard_space(&self) -> Option<MemorySpace>;
    fn has_memory_kind(&self) -> Result<bool, SourceError>;
    fn memory_kind(&self) -> Result<Self::Kind, SourceError>;
    fn source_repr(&self) -> String;
}

impl MemorySpaceValue for MemorySpace {
    type Kind = String;

    fn standard_space(&self) -> Option<MemorySpace> {
        Some(*self)
    }

    fn has_memory_kind(&self) -> Result<bool, SourceError> {
        Ok(false)
    }

    fn memory_kind(&self) -> Result<Self::Kind, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::AttributeError,
            "standard memory space has no custom memory_kind",
        ))
    }

    fn source_repr(&self) -> String {
        format!("MemorySpace.{self:?}")
    }
}

/// Convert an XLA memory-kind string using the exact source default.
pub fn mem_kind_to_space(mem_kind: Option<&str>) -> MemorySpace {
    if mem_kind == Some("pinned_host") {
        MemorySpace::Host
    } else {
        MemorySpace::Device
    }
}

/// Convert a standard or custom memory space to its provider-owned kind.
pub fn mem_space_to_kind<S: MemorySpaceValue>(memory_space: &S) -> Result<S::Kind, CoreError> {
    match memory_space.standard_space() {
        Some(MemorySpace::Device) => Ok(S::Kind::device()),
        Some(MemorySpace::Host) => Ok(S::Kind::host()),
        Some(MemorySpace::Any) => Err(invalid_memory_space(memory_space)),
        None => match memory_space.has_memory_kind() {
            Ok(true) => memory_space.memory_kind().map_err(CoreError::from),
            Ok(false)
            | Err(SourceError {
                class: SourceErrorClass::AttributeError,
                ..
            }) => Err(invalid_memory_space(memory_space)),
            Err(error) => Err(CoreError::Source(error)),
        },
    }
}

fn invalid_memory_space<S: MemorySpaceValue>(memory_space: &S) -> CoreError {
    let message = format!("unreachable: {}", memory_space.source_repr());
    CoreError::InvalidMemorySpace {
        message: message.clone(),
        cause: SourceError::new(SourceErrorClass::AssertionError, message),
    }
}
