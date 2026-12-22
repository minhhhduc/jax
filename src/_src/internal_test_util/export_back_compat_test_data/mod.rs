//! Backward-compatible export fixture descriptors.

use std::collections::BTreeMap;

use super::export_back_compat_test_util::{CompatArray, CompatTestData};

pub mod cpu_digamma;
pub mod cpu_cholesky_lapack_potrf;
pub mod cpu_lgamma;
pub mod cpu_lu_lapack_getrf;
pub mod cpu_qr_lapack_geqrf;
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

pub(super) fn fixture_set(
    date: &str,
    version: u32,
    shape: &[usize],
    input_count: usize,
    output_count: usize,
    operation: &str,
    dtype_targets: &[(&'static str, &'static [&'static str])],
) -> BTreeMap<&'static str, CompatTestData> {
    dtype_targets
        .iter()
        .map(|(dtype, targets)| {
            (
                *dtype,
                CompatTestData {
                    testdata_version: 1,
                    platform: "cpu".to_owned(),
                    custom_call_targets: targets.iter().map(|target| (*target).to_owned()).collect(),
                    serialized_date: date.to_owned(),
                    inputs: (0..input_count)
                        .map(|_| CompatArray::new(shape.to_vec(), *dtype))
                        .collect(),
                    expected_outputs: (0..output_count)
                        .map(|_| CompatArray::new(shape.to_vec(), *dtype))
                        .collect(),
                    mlir_module_text: format!(
                        "module @jit_{operation} {{ stablehlo.custom_call @{} }}",
                        targets.join(", @")
                    ),
                    mlir_module_serialized: Vec::new(),
                    xla_call_module_version: version,
                    nr_devices: 1,
                },
            )
        })
        .collect()
}
