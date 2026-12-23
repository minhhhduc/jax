//! Sharding/HLO assertion contracts; compilation and device topology stay native.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

use super::flax_models::unsupported;

pub const TEST_CLASS: &str = "ShardingTest";
pub const REQUESTED_CPU_DEVICES: usize = 8;
pub const TEST_NAMES: &[&str] = &[
    "test_jit_basic", "test_jit_variable_arg", "test_jit_closed_over_const", "test_jit_sharding_constraint",
    "test_grad_jit", "test_grad_sharding_different_mesh", "test_shmap_all_to_all",
    "test_repro_xla_bug_shmap_collective_permute", "test_shmap_collective_permute",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShardingSpec { Missing, Replicated, Partitioned }

impl ShardingSpec {
    pub fn parse(value: Option<&str>) -> Result<Self, CoreIrError> {
        match value {
            Some("missing") => Ok(Self::Missing), None => Ok(Self::Replicated), Some("P") => Ok(Self::Partitioned),
            Some(value) => Err(value_error(format!("unknown sharding spec: {value}"))),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MeshContract {
    pub axis_name: String,
    pub size: usize,
    pub axis_type: String,
}

impl MeshContract {
    pub fn new(axis_name: impl Into<String>, size: usize, axis_type: impl Into<String>) -> Result<Self, CoreIrError> {
        if size < 2 { return Err(value_error("Test requires at least 2 local devices")); }
        Ok(Self { axis_name: axis_name.into(), size, axis_type: axis_type.into() })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeviceAssignment {
    pub computation_shape: Vec<usize>,
    pub num_replicas: usize,
}

impl DeviceAssignment {
    pub fn validate(&self) -> Result<usize, CoreIrError> {
        let partitions = self.computation_shape.iter().try_fold(1usize, |total, dim| {
            total.checked_mul(*dim).ok_or_else(|| value_error("computation_shape product overflow"))
        })?;
        Ok(partitions.checked_mul(self.num_replicas).ok_or_else(|| value_error("device assignment size overflow"))?)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CountExpectation { Exact(usize), AtLeast(usize) }

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HloCheck { pub pattern: String, pub expected: CountExpectation }

pub fn check_count(actual: usize, expected: &CountExpectation) -> bool {
    match expected { CountExpectation::Exact(value) => actual == *value, CountExpectation::AtLeast(value) => actual >= *value }
}

pub fn validate_platform(platform: &str) -> Result<(), CoreIrError> {
    if platform.eq_ignore_ascii_case("gpu") { return Err(unsupported("jax2tf.tests.sharding_test GPU HLO checks")); }
    Ok(())
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

pub fn run_runtime() -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.sharding_test HLO/device runtime"))
}
