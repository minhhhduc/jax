//! Public `jax.errors` namespace re-exporting `jax._src.errors`.

use crate::_src::core::{CoreIrError, SourceErrorClass};

pub use crate::_src::errors::*;

#[allow(non_upper_case_globals)]
pub const InconclusiveDimensionOperation: SourceErrorClass =
    SourceErrorClass::InconclusiveDimensionOperation;
#[allow(non_upper_case_globals)]
pub const JaxprTypeError: SourceErrorClass = SourceErrorClass::JaxprTypeError;
#[allow(non_upper_case_globals)]
pub const JAXTypeError: SourceErrorClass = SourceErrorClass::JaxTypeError;
#[allow(non_upper_case_globals)]
pub const JAXIndexError: SourceErrorClass = SourceErrorClass::JaxIndexError;
#[allow(non_upper_case_globals)]
pub const ConcretizationTypeError: SourceErrorClass = SourceErrorClass::ConcretizationTypeError;
#[allow(non_upper_case_globals)]
pub const NonConcreteBooleanIndexError: SourceErrorClass = SourceErrorClass::IndexError;
#[allow(non_upper_case_globals)]
pub const TracerArrayConversionError: SourceErrorClass = SourceErrorClass::JaxTypeError;
#[allow(non_upper_case_globals)]
pub const TracerBoolConversionError: SourceErrorClass =
    SourceErrorClass::ConcretizationTypeError;
#[allow(non_upper_case_globals)]
pub const TracerIntegerConversionError: SourceErrorClass =
    SourceErrorClass::TracerIntegerConversionError;
#[allow(non_upper_case_globals)]
pub const UnexpectedTracerError: SourceErrorClass = SourceErrorClass::UnexpectedTracerError;
#[allow(non_upper_case_globals)]
pub const KeyReuseError: SourceErrorClass = SourceErrorClass::JaxTypeError;

pub const ERRORS_PUBLIC_EXPORTS: &[&str] = &[
    "InconclusiveDimensionOperation",
    "JaxprTypeError",
    "JAXTypeError",
    "JAXIndexError",
    "ConcretizationTypeError",
    "NonConcreteBooleanIndexError",
    "TracerArrayConversionError",
    "TracerBoolConversionError",
    "TracerIntegerConversionError",
    "UnexpectedTracerError",
    "KeyReuseError",
    "JaxRuntimeError",
];

pub fn has_errors_export(name: &str) -> bool {
    ERRORS_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
