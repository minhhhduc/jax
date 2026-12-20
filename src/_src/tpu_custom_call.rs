//! Port of `jax/_src/tpu_custom_call.py` (Mosaic TPU custom call options).

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TpuCustomCallOptions {
    pub cost_estimate_flops: Option<u64>,
    pub vmem_limit_bytes: Option<u64>,
    pub has_side_effects: bool,
}

impl Default for TpuCustomCallOptions {
    fn default() -> Self {
        Self {
            cost_estimate_flops: None,
            vmem_limit_bytes: None,
            has_side_effects: false,
        }
    }
}

/// Source `OptLevel`: optimization levels for TPU custom calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OptLevel {
    /// No optimization.
    O0,
    /// Basic optimization.
    O1,
    /// Default optimization.
    O2,
    /// Aggressive optimization.
    O3,
}

impl OptLevel {
    /// The source enum value.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::O0 => "O0",
            Self::O1 => "O1",
            Self::O2 => "O2",
            Self::O3 => "O3",
        }
    }
}

impl std::fmt::Display for OptLevel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}
