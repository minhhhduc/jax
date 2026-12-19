//! Port of `jax/_src/pallas/primitives.py`.

pub const PALLAS_PRIMITIVE_NAMES: &[&str] = &[
    "program_id",
    "num_programs",
    "load",
    "store",
    "swap",
    "dot",
];

pub fn is_pallas_primitive(name: &str) -> bool {
    PALLAS_PRIMITIVE_NAMES.contains(&name)
}
