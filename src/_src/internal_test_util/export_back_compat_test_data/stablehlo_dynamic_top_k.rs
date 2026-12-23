//! `stablehlo_dynamic_top_k.py` fixture descriptors.

use super::super::export_back_compat_test_util::CompatTestData;

fn fixture(date: &str, version: u32, targets: &[&str]) -> CompatTestData {
    super::platform_fixture_descriptor(
        "cpu",
        date,
        version,
        "dynamic_top_k",
        targets,
        &[&[4, 3]],
        &["f32"],
        &[&[4, 2], &[4, 2]],
        &["f32", "i32"],
    )
}

pub fn data_2023_07_16() -> CompatTestData {
    fixture("2023-07-16", 6, &["stablehlo.dynamic_top_k"])
}

pub fn data_2023_08_11() -> CompatTestData {
    fixture(
        "2023-08-11",
        7,
        &["shape_assertion", "stablehlo.dynamic_top_k"],
    )
}
