//! `tpu_ApproxTopK.py` fixture descriptors.

use super::super::export_back_compat_test_util::CompatTestData;

fn fixture(version: u32, output_shapes: &[&[usize]], output_dtypes: &[&str]) -> CompatTestData {
    super::platform_fixture_descriptor(
        "tpu",
        if version == 4 { "2023-04-17" } else { "2023-05-16" },
        version,
        "approx_top_k",
        &["ApproxTopK"],
        &[],
        &[],
        output_shapes,
        output_dtypes,
    )
}

pub fn data_2023_04_17() -> CompatTestData {
    fixture(4, &[&[3], &[3]], &["f32", "i32"])
}

pub fn data_2023_05_16() -> CompatTestData {
    fixture(5, &[&[3], &[3], &[3], &[3]], &["f32", "i32", "f32", "i32"])
}
