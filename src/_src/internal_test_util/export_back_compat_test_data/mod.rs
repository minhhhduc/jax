//! Backward-compatible export fixture descriptors.

use std::collections::BTreeMap;

use super::export_back_compat_test_util::{CompatArray, CompatTestData};

pub mod cpu_digamma;
pub mod cpu_lgamma;
pub mod cuda_digamma;

pub(super) fn dated_fixtures(
    platform: &str,
    custom_call: &str,
    operation: &str,
) -> BTreeMap<&'static str, CompatTestData> {
    ["f32", "f64"]
        .into_iter()
        .map(|dtype| {
            (
                dtype,
                CompatTestData {
                    testdata_version: 1,
                    platform: platform.to_owned(),
                    custom_call_targets: vec![custom_call.to_owned()],
                    serialized_date: "2026-10-26".to_owned(),
                    inputs: vec![CompatArray::new([5], dtype)],
                    expected_outputs: vec![CompatArray::new([5], dtype)],
                    mlir_module_text: format!(
                        "module @jit_{operation} {{ stablehlo.custom_call @{custom_call} }}"
                    ),
                    mlir_module_serialized: Vec::new(),
                    xla_call_module_version: 10,
                    nr_devices: 1,
                },
            )
        })
        .collect()
}
