//! Contract descriptors for the TPU MLIR extension.

use crate::mlir::{Attribute, Context, Operation, Type, TypeId};

pub fn register_dialect(_context: &Context, _load: bool) {}

pub fn private_has_communication(operation: &Operation) -> (bool, bool) {
    operation.communication
}

pub fn private_unzip_debug_locations(operation: &Operation) -> Vec<u8> {
    operation.debug_locations.clone()
}

pub fn private_set_arg_attr(
    operation: &mut Operation,
    index: usize,
    name: impl Into<String>,
    attribute: Attribute,
) {
    operation
        .arg_attributes
        .push((index, name.into(), attribute));
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Float8EXMYType {
    pub underlying_type: Type,
    pub type_: Type,
}

impl Float8EXMYType {
    pub const STATIC_TYPEID: TypeId = 20;

    pub fn isinstance(other_type: &Type) -> bool {
        other_type.spelling.contains("float8_e")
    }

    pub fn get(exmy_type: Option<Type>, _ctx: Option<Context>) -> Self {
        let underlying_type = exmy_type.unwrap_or_else(|| Type::new("f8e4m3"));
        Self {
            type_: Type::new("!tpu.float8_exmy"),
            underlying_type,
        }
    }

    pub const fn typeid(&self) -> TypeId {
        Self::STATIC_TYPEID
    }
}
