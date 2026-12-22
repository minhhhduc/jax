//! `stablehlo_dynamic_approx_top_k.py` fixture descriptor.

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2024_05_30() -> CompatTestData {
    super::platform_fixture_descriptor(
        "cpu",
        "2024-05-30",
        9,
        "dynamic_approx_top_k",
        &["shape_assertion", "stablehlo.dynamic_approx_top_k"],
        &[&[24]],
        &["f32"],
        &[&[20], &[20]],
        &["f32", "i32"],
    )
}
