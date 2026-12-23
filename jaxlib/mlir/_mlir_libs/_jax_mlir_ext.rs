//! Contracts for the upstream MLIR dialect registration extension.

use crate::mlir::{
    Context, DialectRegistry, Location, NativeBoundaryError, Operation, Traceback, Type, Value,
};

#[derive(Clone, Debug, PartialEq)]
pub enum ConstantValue {
    Integer(i64),
    Float(f64),
    Bool(bool),
}

impl From<i64> for ConstantValue {
    fn from(value: i64) -> Self {
        Self::Integer(value)
    }
}

impl From<f64> for ConstantValue {
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

impl From<bool> for ConstantValue {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

pub fn register_dialects(
    registry: &mut DialectRegistry,
    register_pipelines: bool,
) -> Result<(), NativeBoundaryError> {
    registry.registered.push("upstream".to_owned());
    if register_pipelines {
        registry.registered.push("pipelines".to_owned());
    }
    Ok(())
}

pub fn enter_multi_threaded_execution(_context: &Context) {}

pub fn exit_multi_threaded_execution(_context: &Context) {}

/// Build the value descriptors for an inlined single-block call.
pub fn inlined_func_call(
    _callee: &Operation,
    args: &[Value],
    _loc: Option<Location>,
) -> Vec<Value> {
    args.to_vec()
}

pub fn arith_constant(
    value: impl Into<ConstantValue>,
    type_: Type,
) -> Value {
    let literal = match value.into() {
        ConstantValue::Integer(value) => value.to_string(),
        ConstantValue::Float(value) => value.to_string(),
        ConstantValue::Bool(value) => value.to_string(),
    };
    Value {
        type_,
        literal: Some(literal),
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TracebackToLocationCache {
    pub frame_limit: usize,
    pub context: Option<Context>,
}

impl TracebackToLocationCache {
    pub fn new<F>(
        _code_to_filename: F,
        frame_limit: usize,
        context: Option<Context>,
    ) -> Self {
        Self {
            frame_limit,
            context,
        }
    }

    pub fn get(&self, traceback: &Traceback) -> Location {
        Location {
            spelling: traceback.spelling.clone(),
        }
    }
}
