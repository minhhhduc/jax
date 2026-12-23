//! Front-end contracts for `jax.experimental.roofline`.
//!
//! The JAX interpreter and primitive-specific rules remain provider-owned. This
//! module owns the stable metadata and rule-registration boundary that feeds
//! that interpreter.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, OnceLock, RwLock};

use rustfft::num_traits::ToPrimitive;

use crate::_src::core::{JaxprEqnContext, Primitive, ShapedArray};
use crate::_src::dtypes::DType;

/// A typed failure at the roofline metadata boundary.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RooflineError {
    message: String,
}

impl RooflineError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for RooflineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for RooflineError {}

/// Shape and dtype metadata consumed by a roofline rule.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RooflineShape {
    pub shape: Vec<usize>,
    pub dtype: DType,
}

impl RooflineShape {
    pub fn new(shape: impl Into<Vec<usize>>, dtype: DType) -> Result<Self, RooflineError> {
        if dtype.bits().is_none() {
            return Err(RooflineError::new(format!(
                "Expected a numeric dtype, got {}.",
                dtype.name()
            )));
        }
        Ok(Self {
            shape: shape.into(),
            dtype,
        })
    }

    /// Convert the already-validated shaped aval used by the Rust core.
    pub fn from_aval(aval: &ShapedArray) -> Result<Self, RooflineError> {
        let shape = aval
            .shape()
            .iter()
            .map(|dim| {
                dim.to_usize().ok_or_else(|| {
                    RooflineError::new(format!(
                        "Roofline shapes require concrete dimensions, got {dim}."
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::new(shape, aval.dtype())
    }

    pub fn size(&self) -> usize {
        self.shape.iter().copied().fold(1, usize::saturating_mul)
    }

    pub fn bytes(&self) -> usize {
        usize::from(self.dtype.bits().unwrap_or(0).div_ceil(8)).saturating_mul(self.size())
    }

    pub fn total_bytes(avals: &[ShapedArray]) -> Result<usize, RooflineError> {
        avals
            .iter()
            .map(Self::from_aval)
            .try_fold(0usize, |total, shape| {
                shape.map(|shape| total.saturating_add(shape.bytes()))
            })
    }
}

/// Context passed to a registered primitive rule.
#[derive(Clone, Debug)]
pub struct RooflineRuleContext {
    pub name_stack: String,
    pub primitive: Primitive,
    pub avals_in: Vec<ShapedArray>,
    pub avals_out: Vec<ShapedArray>,
    pub jaxpr_eqn_ctx: Option<JaxprEqnContext>,
    pub mesh: Option<String>,
    pub pin_lhs_in_vmem: bool,
    pub pin_rhs_in_vmem: bool,
}

/// Typed callback boundary for a primitive roofline rule.
pub type RooflineRule = Arc<
    dyn Fn(&RooflineRuleContext, &[RooflineShape], &BTreeMap<String, String>) -> RooflineResult
        + Send
        + Sync,
>;

/// Accumulated operation cost metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RooflineResult {
    pub flops: u64,
    pub unfused_flops: u64,
    pub ici_bytes: BTreeMap<String, u64>,
    pub ici_latency: BTreeMap<String, u64>,
    pub hbm_bytes: u64,
    pub peak_hbm_bytes: u64,
    pub unfused_hbm_bytes: u64,
    /// Compatibility spelling used by the earlier Rust boundary.
    pub unshared_hbm_bytes: u64,
}

impl RooflineResult {
    pub fn zeros() -> Self {
        Self::default()
    }

    pub fn arithmetic_intensity(&self) -> f64 {
        let bytes = if self.hbm_bytes == 0 {
            self.unshared_hbm_bytes
        } else {
            self.hbm_bytes
        };
        if bytes == 0 {
            0.0
        } else {
            self.flops as f64 / bytes as f64
        }
    }

    pub fn is_memory_bound(&self, peak_flops_per_sec: f64, peak_bytes_per_sec: f64) -> bool {
        if peak_bytes_per_sec <= 0.0 {
            return false;
        }
        self.arithmetic_intensity() < peak_flops_per_sec / peak_bytes_per_sec
    }

    pub fn estimated_time_secs(&self, peak_flops_per_sec: f64, peak_bytes_per_sec: f64) -> f64 {
        let compute = if peak_flops_per_sec > 0.0 {
            self.flops as f64 / peak_flops_per_sec
        } else {
            0.0
        };
        let bytes = if self.hbm_bytes == 0 {
            self.unshared_hbm_bytes
        } else {
            self.hbm_bytes
        };
        let memory = if peak_bytes_per_sec > 0.0 {
            bytes as f64 / peak_bytes_per_sec
        } else {
            0.0
        };
        compute.max(memory)
    }
}

impl std::ops::Add for RooflineResult {
    type Output = Self;

    fn add(self, other: Self) -> Self::Output {
        let mut ici_bytes = self.ici_bytes;
        for (key, value) in other.ici_bytes {
            *ici_bytes.entry(key).or_default() += value;
        }
        let mut ici_latency = self.ici_latency;
        for (key, value) in other.ici_latency {
            *ici_latency.entry(key).or_default() += value;
        }
        Self {
            flops: self.flops + other.flops,
            unfused_flops: self.unfused_flops + other.unfused_flops,
            ici_bytes,
            ici_latency,
            hbm_bytes: self.hbm_bytes + other.hbm_bytes,
            peak_hbm_bytes: self.peak_hbm_bytes.max(other.peak_hbm_bytes),
            unfused_hbm_bytes: self.unfused_hbm_bytes + other.unfused_hbm_bytes,
            unshared_hbm_bytes: self.unshared_hbm_bytes + other.unshared_hbm_bytes,
        }
    }
}

impl std::ops::Mul<f64> for RooflineResult {
    type Output = Self;

    fn mul(self, constant: f64) -> Self::Output {
        let scale = |value: u64| (value as f64 * constant) as u64;
        Self {
            flops: scale(self.flops),
            unfused_flops: scale(self.unfused_flops),
            ici_bytes: self
                .ici_bytes
                .into_iter()
                .map(|(key, value)| (key, scale(value)))
                .collect(),
            ici_latency: self
                .ici_latency
                .into_iter()
                .map(|(key, value)| (key, scale(value)))
                .collect(),
            hbm_bytes: scale(self.hbm_bytes),
            peak_hbm_bytes: scale(self.peak_hbm_bytes),
            unfused_hbm_bytes: scale(self.unfused_hbm_bytes),
            unshared_hbm_bytes: scale(self.unshared_hbm_bytes),
        }
    }
}

impl std::ops::Mul<RooflineResult> for f64 {
    type Output = RooflineResult;

    fn mul(self, result: RooflineResult) -> Self::Output {
        result * self
    }
}

static ROOFLINE_RULES: OnceLock<RwLock<BTreeMap<String, RooflineRule>>> = OnceLock::new();

fn rules() -> &'static RwLock<BTreeMap<String, RooflineRule>> {
    ROOFLINE_RULES.get_or_init(|| RwLock::new(BTreeMap::new()))
}

/// Register a rule for a primitive and return the same callback for decorator-style callers.
pub fn register_roofline(primitive: &Primitive, rule: RooflineRule) -> RooflineRule {
    let name = primitive.repr();
    rules()
        .write()
        .expect("roofline rule registry lock poisoned")
        .insert(name, Arc::clone(&rule));
    rule
}

/// Register the source-compatible zero-cost fallback for a primitive.
pub fn register_standard_roofline(primitive: &Primitive) {
    register_roofline(primitive, Arc::new(|_, _, _| RooflineResult::zeros()));
}

/// Retrieve a registered rule for the native interpreter/provider boundary.
pub fn lookup_roofline(primitive: &Primitive) -> Option<RooflineRule> {
    rules()
        .read()
        .expect("roofline rule registry lock poisoned")
        .get(&primitive.repr())
        .cloned()
}

/// Convert a dtype into the byte width used by roofline accounting.
pub fn dtype_bytes(dtype: DType) -> Result<usize, RooflineError> {
    dtype
        .bits()
        .map(|bits| usize::from(bits.div_ceil(8)))
        .ok_or_else(|| {
            RooflineError::new(format!("Expected a numeric dtype, got {}.", dtype.name()))
        })
}

/// Keep the source-facing root module name available to callers.
pub fn roofline_contract() -> &'static str {
    "jax.experimental.roofline"
}

pub mod roofline;
pub mod rooflines;
