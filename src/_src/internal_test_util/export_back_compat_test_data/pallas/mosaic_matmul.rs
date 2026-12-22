//! `mosaic_matmul.py` fixture descriptor.

use super::super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2024_09_24() -> CompatTestData {
    super::super::platform_fixture_descriptor(
        "tpu",
        "2024-09-24",
        9,
        "mosaic_matmul",
        &["tpu_custom_call"],
        &[],
        &[],
        &[&[64, 16]],
        &["f32"],
    )
}
