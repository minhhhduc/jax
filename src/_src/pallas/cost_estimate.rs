//! Port of `jax/_src/pallas/cost_estimate.py`.

use std::ops::Add;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CostEstimate {
    pub flops: u64,
    pub transcendentals: u64,
    pub bytes_accessed: u64,
}

impl CostEstimate {
    pub fn arithmetic_intensity(&self) -> f64 {
        if self.bytes_accessed == 0 {
            0.0
        } else {
            self.flops as f64 / self.bytes_accessed as f64
        }
    }
}

impl Add for CostEstimate {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self {
            flops: self.flops.saturating_add(rhs.flops),
            transcendentals: self.transcendentals.saturating_add(rhs.transcendentals),
            bytes_accessed: self.bytes_accessed.saturating_add(rhs.bytes_accessed),
        }
    }
}
