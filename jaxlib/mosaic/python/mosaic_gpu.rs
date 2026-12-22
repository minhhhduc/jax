//! Contract descriptors for the Mosaic GPU MLIR operation wrappers.

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Block {
    pub argument_types: Vec<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AllocaScopeOp {
    pub result: Vec<String>,
    pub body: Block,
    pub loc: Option<String>,
    pub ip: Option<String>,
}

pub fn alloca_scope(
    result: Vec<String>,
    loc: Option<String>,
    ip: Option<String>,
) -> AllocaScopeOp {
    AllocaScopeOp {
        result,
        body: Block::default(),
        loc,
        ip,
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WarpMapOp {
    pub operands: Vec<String>,
    pub body: Block,
    pub loc: Option<String>,
    pub ip: Option<String>,
}

pub fn warp_map(
    operands: Vec<String>,
    loc: Option<String>,
    ip: Option<String>,
) -> WarpMapOp {
    let body = Block {
        argument_types: operands.clone(),
    };
    WarpMapOp {
        operands,
        body,
        loc,
        ip,
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RunScopedOp {
    pub buffer_types: Vec<String>,
    pub buffer_attrs: Vec<String>,
    pub results: Vec<String>,
    pub body: Block,
    pub loc: Option<String>,
    pub ip: Option<String>,
}

pub fn run_scoped(
    buffer_types: Vec<String>,
    buffer_attrs: Vec<String>,
    results: Vec<String>,
    loc: Option<String>,
    ip: Option<String>,
) -> RunScopedOp {
    let body = Block {
        argument_types: buffer_types.clone(),
    };
    RunScopedOp {
        buffer_types,
        buffer_attrs,
        results,
        body,
        loc,
        ip,
    }
}
