//! Contract descriptors for the Triton MLIR extension.

use crate::mlir::{Attribute, Context, Type, TypeId};

pub fn register_dialect(_context: &Context, _load: bool) {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PointerType {
    pub pointee_type: Type,
    pub address_space: i32,
    pub type_: Type,
}

impl PointerType {
    pub const STATIC_TYPEID: TypeId = 30;

    pub fn isinstance(other_type: &Type) -> bool {
        other_type.spelling.contains("triton.pointer")
    }

    pub const fn get_static_typeid() -> TypeId {
        Self::STATIC_TYPEID
    }

    pub fn get(pointee_type: Type, address_space: i32) -> Self {
        Self {
            type_: Type::new("!triton.pointer"),
            pointee_type,
            address_space,
        }
    }
}

pub fn infer_reduce_op_encoding(arg0: &Attribute, axis: i32) -> Option<Attribute> {
    (axis >= 0).then(|| arg0.clone())
}
