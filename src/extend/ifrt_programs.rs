//! Public `jax.extend.ifrt_programs` namespace re-exporting compilation stages.

pub use crate::_src::compiler::{
    CompilerError, compile_jaxpr, compile_stablehlo, deserialize_executable, serialize_executable,
};
pub use crate::_src::stages::{Compiled, Lowered, Wrapped};
