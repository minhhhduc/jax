//! Rust contract for the generated `jax._src.export` FlatBuffers schema.
//!
//! The native/provider boundary owns byte-level FlatBuffers I/O. These exact
//! discriminants and field names keep Rust descriptors compatible with the
//! pinned generated schema without pulling a Python or pickle runtime into the
//! frontend.

pub const EXPORTED_FLATBUFFER_FILE_IDENTIFIER: &str = "JXEX";

pub const GENERATED_TABLES: &[&str] = &[
    "PyTreeDef",
    "AbstractDevice",
    "AbstractMesh",
    "PartitionSpecOneAxis",
    "PartitionSpec",
    "NamedSharding",
    "AbstractValue",
    "Sharding",
    "Effect",
    "DisabledSafetyCheck",
    "Exported",
];

pub fn has_generated_table(name: &str) -> bool {
    GENERATED_TABLES.contains(&name)
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RustTreeDefKind {
    Leaf = 0,
    None = 1,
    Tuple = 2,
    List = 3,
    Dict = 4,
    Custom = 5,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AbstractValueKind {
    ShapedArray = 0,
    AbstractToken = 1,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DTypeKind {
    Bool = 0,
    I8 = 1,
    I16 = 2,
    I32 = 3,
    I64 = 4,
    Ui8 = 5,
    Ui16 = 6,
    Ui32 = 7,
    Ui64 = 8,
    F16 = 9,
    F32 = 10,
    F64 = 11,
    C64 = 12,
    C128 = 13,
    Bf16 = 14,
    I4 = 15,
    Ui4 = 16,
    F8E4M3B11Fnuz = 17,
    F8E4M3Fn = 18,
    F8E4M3Fnuz = 19,
    F8E5M2 = 20,
    F8E5M2Fnuz = 21,
    F0 = 22,
    F8E4M3 = 23,
    F8E3M4 = 24,
    F8E8M0Fnu = 25,
    F4E2M1Fn = 26,
    KeyFry = 27,
    KeyRbg = 28,
    KeyUnsafeRbg = 29,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MemorySpaceKind {
    Missing = 0,
    Device = 1,
    Host = 2,
    Any = 3,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AxisTypeKind {
    Missing = 0,
    Auto = 1,
    Explicit = 2,
    Manual = 3,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShardingKind {
    Unspecified = 0,
    HloSharding = 1,
    NamedSharding = 2,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DisabledSafetyCheckKind {
    Platform = 0,
    CustomCall = 1,
    ShapeAssertions = 2,
}

/// Field order of the generated `Exported` table.
pub const EXPORTED_FIELDS: &[&str] = &[
    "serialization_version",
    "function_name",
    "in_tree",
    "in_avals",
    "out_tree",
    "out_avals",
    "nr_devices_short",
    "in_shardings",
    "out_shardings",
    "platforms",
    "ordered_effects",
    "unordered_effects",
    "disabled_checks",
    "mlir_module_serialized",
    "calling_convention_version",
    "module_kept_var_idx",
    "uses_global_constants",
    "vjp",
    "nr_devices",
    "unique_avals",
    "unique_abstract_meshes",
    "unique_named_shardings",
    "in_avals_idxs",
    "out_avals_idxs",
    "in_shardings_idxs",
    "out_shardings_idxs",
    "jax_version",
];
