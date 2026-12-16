//! Source `jax._src.errors`: JAX-specific error classes.
//!
//! Python models these as exception classes. The port keeps the observable
//! class and message: every constructor returns a [`SourceError`] whose
//! [`SourceErrorClass`] matches the nearest source base class and whose message
//! carries the exact text, including the source error-page link appended by
//! `_JAXErrorMixin`.

use crate::_src::core::{AbstractValueRef, SourceError, SourceErrorClass};

/// Source `_JAXErrorMixin._error_page`.
const ERROR_PAGE: &str = "https://docs.jax.dev/en/latest/101/errors.html";
/// Source `_JAXErrorMixin._module_name`.
const MODULE_NAME: &str = "jax.errors";

/// Per-tracer diagnostics embedded in the source error messages.
///
/// Python reads them straight off the tracer (`tracer._error_repr()`,
/// `tracer._origin_msg()`, `str(tracer)`). Rust tracers are not a single
/// class, so each ported tracer supplies its own text.
pub trait TracerErrorInfo {
    /// Source `Tracer._error_repr`.
    fn error_repr(&self) -> Result<String, SourceError>;

    /// Source `Tracer._origin_msg`; the core default is empty.
    fn origin_msg(&self) -> String {
        String::new()
    }

    /// Source `str(tracer)`, used by the boolean-index diagnostic.
    fn source_repr(&self) -> Result<String, SourceError>;
}

/// Source `Tracer._error_repr` for a tracer that has an abstract value.
pub fn traced_array_error_repr(aval: &AbstractValueRef) -> Result<String, SourceError> {
    Ok(format!(
        "traced array with shape {}",
        aval.str_short(false, false)?
    ))
}

/// Source `_JAXErrorMixin.__init__`: append the class error-page link.
fn with_error_page(class_name: &str, message: String) -> String {
    format!("{message}\nSee {ERROR_PAGE}#{MODULE_NAME}.{class_name}")
}

/// Source `JAXIndexError`.
pub fn jax_index_error(message: impl Into<String>) -> SourceError {
    SourceError::new(
        SourceErrorClass::JaxIndexError,
        with_error_page("JAXIndexError", message.into()),
    )
}

fn jax_type_error(class_name: &str, message: String) -> SourceError {
    SourceError::new(
        SourceErrorClass::JaxTypeError,
        with_error_page(class_name, message),
    )
}

/// Source `ConcretizationTypeError(tracer, context="")`.
pub fn concretization_type_error(tracer: &dyn TracerErrorInfo, context: &str) -> SourceError {
    let error_repr = match tracer.error_repr() {
        Ok(repr) => repr,
        Err(error) => return error,
    };
    let message = format!(
        "Abstract tracer value encountered where concrete value is expected: \
         {error_repr}\n{context}{}\n",
        tracer.origin_msg()
    );
    SourceError::new(
        SourceErrorClass::ConcretizationTypeError,
        with_error_page("ConcretizationTypeError", message),
    )
}

/// Source `NonConcreteBooleanIndexError(tracer)`.
pub fn non_concrete_boolean_index_error(tracer: &dyn TracerErrorInfo) -> SourceError {
    let source_repr = match tracer.source_repr() {
        Ok(repr) => repr,
        Err(error) => return error,
    };
    SourceError::new(
        SourceErrorClass::IndexError,
        with_error_page(
            "NonConcreteBooleanIndexError",
            format!("Array boolean indices must be concrete; got {source_repr}\n"),
        ),
    )
}

/// Source `TracerArrayConversionError(tracer)`.
pub fn tracer_array_conversion_error(tracer: &dyn TracerErrorInfo) -> SourceError {
    let error_repr = match tracer.error_repr() {
        Ok(repr) => repr,
        Err(error) => return error,
    };
    jax_type_error(
        "TracerArrayConversionError",
        format!(
            "The numpy.ndarray conversion method __array__() was called on \
             {error_repr}{}",
            tracer.origin_msg()
        ),
    )
}

/// Source `TracerIntegerConversionError(tracer)`.
pub fn tracer_integer_conversion_error(tracer: &dyn TracerErrorInfo) -> SourceError {
    let error_repr = match tracer.error_repr() {
        Ok(repr) => repr,
        Err(error) => return error,
    };
    SourceError::new(
        SourceErrorClass::TracerIntegerConversionError,
        with_error_page(
            "TracerIntegerConversionError",
            format!(
                "The __index__() method was called on {error_repr}{}",
                tracer.origin_msg()
            ),
        ),
    )
}

/// Source `TracerBoolConversionError(tracer)`.
pub fn tracer_bool_conversion_error(tracer: &dyn TracerErrorInfo) -> SourceError {
    let error_repr = match tracer.error_repr() {
        Ok(repr) => repr,
        Err(error) => return error,
    };
    SourceError::new(
        SourceErrorClass::ConcretizationTypeError,
        with_error_page(
            "TracerBoolConversionError",
            format!(
                "Attempted boolean conversion of {error_repr}.{}",
                tracer.origin_msg()
            ),
        ),
    )
}

/// Source `UnexpectedTracerError(msg)`.
pub fn unexpected_tracer_error(message: impl Into<String>) -> SourceError {
    SourceError::new(
        SourceErrorClass::UnexpectedTracerError,
        with_error_page("UnexpectedTracerError", message.into()),
    )
}

/// Source `KeyReuseError(msg)`.
pub fn key_reuse_error(message: impl Into<String>) -> SourceError {
    jax_type_error("KeyReuseError", message.into())
}
