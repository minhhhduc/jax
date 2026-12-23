//! Public `jax.extend.ifrt_programs` namespace re-exporting compilation stages.

pub use crate::_src::compiler::{
    CompilerError, compile_jaxpr, compile_stablehlo, deserialize_executable, serialize_executable,
};
pub use crate::_src::stages::{Compiled, Lowered, Wrapped};

/// Opaque handle for the native `_jax.ifrt_programs` module.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct IfrtPrograms;

#[allow(non_upper_case_globals)]
pub const ifrt_programs: IfrtPrograms = IfrtPrograms;
pub const IFRT_PROGRAMS: IfrtPrograms = ifrt_programs;

pub const IFRT_PROGRAMS_PUBLIC_EXPORTS: &[&str] = &[
    "ifrt_programs",
    "CompilerError",
    "compile_jaxpr",
    "compile_stablehlo",
    "deserialize_executable",
    "serialize_executable",
    "Compiled",
    "Lowered",
    "Wrapped",
];
