//! Port of `jax/_src/pallas/triton/`.

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TritonCompilerParams {
    pub num_warps: usize,
    pub num_stages: usize,
}

impl TritonCompilerParams {
    pub fn new(num_warps: usize, num_stages: usize) -> Self {
        Self {
            num_warps,
            num_stages,
        }
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if self.num_warps == 0 || !self.num_warps.is_power_of_two() {
            return Err("num_warps must be a positive power of two");
        }
        if self.num_stages == 0 {
            return Err("num_stages must be positive");
        }
        Ok(())
    }
}

pub mod core;
pub mod lowering;
pub mod pallas_call_registration;
pub mod primitives;
