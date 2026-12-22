//! Frontend contracts for the CUDA plugin extension modules.

pub mod _hybrid;
pub mod _linalg;
pub mod _math;
pub mod _prng;
pub mod _rnn;
pub mod _solver;
pub mod _sparse;
pub mod _triton;
pub mod _versions;
pub mod cuda_plugin_extension;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Registration {
    pub target: &'static str,
    pub api_version: u32,
}

pub const fn registration(target: &'static str) -> Registration {
    Registration {
        target,
        api_version: 1,
    }
}
