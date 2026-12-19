//! Port of `jax/experimental/roofline/`.

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RooflineResult {
    pub flops: u64,
    pub unshared_hbm_bytes: u64,
}

impl RooflineResult {
    pub fn arithmetic_intensity(&self) -> f64 {
        if self.unshared_hbm_bytes == 0 {
            0.0
        } else {
            self.flops as f64 / self.unshared_hbm_bytes as f64
        }
    }
}
