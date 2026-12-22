//! `annotate_data_placement.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::{CompatArray, CompatTestData};

fn fixture(
    platform: &str,
    date: &str,
    targets: &[&str],
    shape: &[usize],
    version: u32,
    placement: &str,
) -> CompatTestData {
    CompatTestData {
        testdata_version: 1,
        platform: platform.to_owned(),
        custom_call_targets: targets.iter().map(|target| (*target).to_owned()).collect(),
        serialized_date: date.to_owned(),
        inputs: vec![CompatArray::new(shape.to_vec(), "f32"), CompatArray::new(shape.to_vec(), "f32")],
        expected_outputs: vec![CompatArray::new(shape.to_vec(), "f32")],
        mlir_module_text: format!(
            "module @jit_func {{ mhlo.memory_kind = \"{placement}\"; stablehlo.custom_call @{} }}",
            targets.join(", @")
        ),
        mlir_module_serialized: Vec::new(),
        xla_call_module_version: version,
        nr_devices: 1,
    }
}

fn pair(
    platform: &str,
    gspmd_date: &str,
    shardy_date: &str,
    version: u32,
) -> BTreeMap<&'static str, CompatTestData> {
    pair_with_shardy_targets(
        platform,
        gspmd_date,
        shardy_date,
        version,
        &["annotate_device_placement", "xla.sdy.FuncResultSharding"],
    )
}

fn pair_with_shardy_targets(
    platform: &str,
    gspmd_date: &str,
    shardy_date: &str,
    version: u32,
    shardy_targets: &[&str],
) -> BTreeMap<&'static str, CompatTestData> {
    [
        (
            "gspmd",
            fixture(
                platform,
                gspmd_date,
                &["annotate_device_placement"],
                &[1],
                version,
                "pinned_host",
            ),
        ),
        (
            "shardy",
            fixture(
                platform,
                shardy_date,
                shardy_targets,
                &[1],
                version,
                "pinned_host",
            ),
        ),
    ]
    .into_iter()
    .collect()
}

pub fn data_2025_04_07_tpu() -> BTreeMap<&'static str, CompatTestData> {
    pair("tpu", "2025-04-07", "2025-05-28", 9)
}

pub fn data_2025_06_30_tpu() -> BTreeMap<&'static str, CompatTestData> {
    pair_with_shardy_targets(
        "tpu",
        "2025-07-01",
        "2025-06-30",
        9,
        &["annotate_device_placement"],
    )
}

pub fn data_2025_04_07_cuda() -> BTreeMap<&'static str, CompatTestData> {
    pair("cuda", "2025-04-07", "2025-05-28", 9)
}

pub fn data_2025_06_30_cuda() -> BTreeMap<&'static str, CompatTestData> {
    pair_with_shardy_targets(
        "cuda",
        "2025-04-07",
        "2025-06-30",
        9,
        &["annotate_device_placement"],
    )
}

pub fn data_2026_02_04_rocm() -> BTreeMap<&'static str, CompatTestData> {
    [(
        "shardy",
        fixture(
            "rocm",
            "2026-02-04",
            &["annotate_device_placement"],
            &[2],
            10,
            "pinned_host",
        ),
    )]
    .into_iter()
    .collect()
}

pub fn data_2026_03_24_tpu() -> BTreeMap<&'static str, CompatTestData> {
    [(
        "shardy",
        fixture(
            "tpu",
            "2026-03-24",
            &["annotate_device_placement"],
            &[1],
            10,
            "device",
        ),
    )]
    .into_iter()
    .collect()
}
