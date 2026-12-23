//! Primitive coverage policy contracts; primitive execution remains provider-owned.

use crate::_src::core::CoreIrError;

use super::{flax_models::unsupported, jax2tf_limitations};

pub const TEST_CLASS: &str = "JaxPrimitiveTest";
pub const REDUCE_PRIMITIVES: &[&str] = &["all", "any", "max", "min", "prod", "sum"];
pub const TYPE_PROMOTION_PRIMITIVES: &[&str] = &[
    "add", "subtract", "multiply", "divide", "less", "less_equal", "equal", "greater",
    "greater_equal", "not_equal", "maximum", "minimum",
];
pub const SPECIAL_CASE_TESTS: &[&str] = &[
    "test_boolean_gather", "test_gather_rank_change", "test_reduce_ops_with_numerical_input",
    "test_scatter_static", "test_reduce_ops_with_boolean_input",
];

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrimitiveHarness {
    pub group_name: String,
    pub fullname: String,
    pub dtype: String,
    pub device: String,
    pub associative_scan_reductions: bool,
}

impl PrimitiveHarness {
    pub fn limitations(&self) -> Result<usize, CoreIrError> {
        Ok(jax2tf_limitations::limitations_for_group(&self.group_name)?.len())
    }
}

pub fn validate_reduce_primitive(name: &str) -> bool { REDUCE_PRIMITIVES.contains(&name) }
pub fn validate_type_promotion_primitive(name: &str) -> bool { TYPE_PROMOTION_PRIMITIVES.contains(&name) }

pub fn skip_reason(harness: &PrimitiveHarness) -> Option<&'static str> {
    if harness.group_name == "eigh" && harness.device == "cpu" {
        Some("Equality comparisons on eigendecompositions are not stable.")
    } else if harness.device == "gpu" && harness.fullname.contains("lu") {
        Some("b/269388847: lu failures on GPU")
    } else {
        None
    }
}

pub fn run_runtime() -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.primitives_test TensorFlow primitive runtime"))
}
