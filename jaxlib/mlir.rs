//! Opaque MLIR handles shared by the `jaxlib.mlir._mlir_libs` contracts.

pub mod _mlir_libs;

use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Context {
    pub allow_unregistered_dialects: bool,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DialectRegistry {
    pub registered: Vec<String>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Type {
    pub spelling: String,
}

impl Type {
    pub fn new(spelling: impl Into<String>) -> Self {
        Self {
            spelling: spelling.into(),
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Attribute {
    pub spelling: String,
}

impl Attribute {
    pub fn new(spelling: impl Into<String>) -> Self {
        Self {
            spelling: spelling.into(),
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Value {
    pub type_: Type,
    pub literal: Option<String>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Location {
    pub spelling: String,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Operation {
    pub name: String,
    pub attributes: BTreeMap<String, Attribute>,
    pub debug_locations: Vec<u8>,
    pub communication: (bool, bool),
    pub arg_attributes: Vec<(usize, String, Attribute)>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Module {
    pub text: String,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Traceback {
    pub spelling: String,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DenseI32ArrayAttr {
    pub values: Vec<i32>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DenseI64ArrayAttr {
    pub values: Vec<i64>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ArrayAttr {
    pub values: Vec<Attribute>,
}

pub type TypeId = u64;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeBoundaryError {
    pub operation: &'static str,
    pub message: String,
}

impl NativeBoundaryError {
    pub fn unsupported(operation: &'static str) -> Self {
        Self {
            operation,
            message: "native MLIR provider is unavailable".to_owned(),
        }
    }

    pub fn invalid(operation: &'static str, message: impl Into<String>) -> Self {
        Self {
            operation,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for NativeBoundaryError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}: {}", self.operation, self.message)
    }
}

impl std::error::Error for NativeBoundaryError {}
