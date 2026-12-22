//! Frontend contracts for `jaxlib.triton`.

pub mod dialect;

pub use dialect::{
    DialectRegistration, PointerType, ReduceOp, ScanOp, TensorType, Value,
    TritonDialectError, infer_reduce_op_return_types,
};

pub const PUBLIC_EXPORTS: &[&str] = &[
    "PointerType",
    "register_dialect",
    "ReduceOp",
    "ScanOp",
];

pub fn register_dialect() -> DialectRegistration {
    DialectRegistration {
        namespace: "triton",
    }
}
