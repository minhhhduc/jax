//! Port of `jax/experimental/serialize_executable.py` (serialized executable wrapper).

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SerializedExecutable {
    pub bytes: Vec<u8>,
}
