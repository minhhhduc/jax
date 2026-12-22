//! `mosaic_gpu_add_one.py` fixture descriptors.

use super::super::super::export_back_compat_test_util::CompatTestData;

fn fixture(date: &str, targets: &[&str], shape: &[usize]) -> CompatTestData {
    super::super::platform_fixture_descriptor(
        "cuda",
        date,
        10,
        "mosaic_gpu_add_one",
        targets,
        &[shape],
        &["f32"],
        &[shape],
        &["f32"],
    )
}

pub fn data_2026_02_18() -> CompatTestData {
    fixture("2026-02-18", &["mosaic_gpu_v2"], &[256])
}

pub fn data_2025_09_07() -> CompatTestData {
    fixture(
        "2025-09-07",
        &["AllocateBuffer", "mosaic_gpu_v2"],
        &[128],
    )
}

pub fn data_2026_06_12() -> CompatTestData {
    fixture("2026-06-12", &["mosaic_gpu_v2"], &[128])
}
