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

    /// Returns whether this workload is memory-bound given peak FLOP/s and byte/s bandwidth.
    pub fn is_memory_bound(&self, peak_flops_per_sec: f64, peak_bytes_per_sec: f64) -> bool {
        if peak_bytes_per_sec <= 0.0 {
            return false;
        }
        let ridge = peak_flops_per_sec / peak_bytes_per_sec;
        self.arithmetic_intensity() < ridge
    }

    /// Estimated execution time in seconds under the roofline bound.
    pub fn estimated_time_secs(&self, peak_flops_per_sec: f64, peak_bytes_per_sec: f64) -> f64 {
        let compute = if peak_flops_per_sec > 0.0 {
            self.flops as f64 / peak_flops_per_sec
        } else {
            0.0
        };
        let memory = if peak_bytes_per_sec > 0.0 {
            self.unshared_hbm_bytes as f64 / peak_bytes_per_sec
        } else {
            0.0
        };
        compute.max(memory)
    }
}

pub mod roofline;
pub mod rooflines;
