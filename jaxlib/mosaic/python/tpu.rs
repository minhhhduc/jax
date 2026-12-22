//! Contract descriptors for the Mosaic TPU operation wrappers.

use super::mosaic_gpu::Block;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TraceOp {
    pub results: Vec<String>,
    pub message: String,
    pub level: i32,
    pub body: Block,
    pub loc: Option<String>,
    pub ip: Option<String>,
}

impl TraceOp {
    pub fn new(
        results: Vec<String>,
        message: impl Into<String>,
        level: i32,
        loc: Option<String>,
        ip: Option<String>,
    ) -> Self {
        Self {
            results,
            message: message.into(),
            level,
            body: Block::default(),
            loc,
            ip,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RegionOp {
    pub results: Vec<String>,
    pub body: Block,
    pub loc: Option<String>,
    pub ip: Option<String>,
}

impl RegionOp {
    pub fn new(results: Vec<String>, loc: Option<String>, ip: Option<String>) -> Self {
        Self {
            results,
            body: Block::default(),
            loc,
            ip,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VectorValue {
    pub result: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VectorLoadOp {
    pub result: String,
    pub base: String,
    pub indices: Vec<String>,
    pub strides: Vec<i64>,
    pub mask: Option<String>,
    pub loc: Option<String>,
    pub ip: Option<String>,
}

pub fn vector_load(
    result: impl Into<String>,
    base: impl Into<String>,
    indices: Vec<String>,
    strides: Option<Vec<i64>>,
    mask: Option<String>,
    loc: Option<String>,
    ip: Option<String>,
) -> VectorValue {
    let op = VectorLoadOp {
        result: result.into(),
        base: base.into(),
        indices,
        strides: strides.unwrap_or_default(),
        mask,
        loc,
        ip,
    };
    VectorValue { result: op.result }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VectorStoreOp {
    pub value_to_store: String,
    pub base: String,
    pub indices: Vec<String>,
    pub strides: Vec<i64>,
    pub add: bool,
    pub mask: Option<String>,
    pub loc: Option<String>,
    pub ip: Option<String>,
}

pub fn vector_store(
    value_to_store: impl Into<String>,
    base: impl Into<String>,
    indices: Vec<String>,
    strides: Option<Vec<i64>>,
    add: bool,
    mask: Option<String>,
    loc: Option<String>,
    ip: Option<String>,
) -> VectorStoreOp {
    VectorStoreOp {
        value_to_store: value_to_store.into(),
        base: base.into(),
        indices,
        strides: strides.unwrap_or_default(),
        add,
        mask,
        loc,
        ip,
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReinterpretCastOp {
    pub result: String,
    pub input: String,
    pub dynamic_sizes: Vec<String>,
    pub dynamic_offset: Option<String>,
    pub dynamic_strides: Option<Vec<String>>,
    pub loc: Option<String>,
    pub ip: Option<String>,
}

pub fn reinterpret_cast(
    result: impl Into<String>,
    input: impl Into<String>,
    dynamic_sizes: Option<Vec<String>>,
    dynamic_offset: Option<String>,
    dynamic_strides: Option<Vec<String>>,
    loc: Option<String>,
    ip: Option<String>,
) -> VectorValue {
    let op = ReinterpretCastOp {
        result: result.into(),
        input: input.into(),
        dynamic_sizes: dynamic_sizes.unwrap_or_default(),
        dynamic_offset,
        dynamic_strides,
        loc,
        ip,
    };
    VectorValue { result: op.result }
}
