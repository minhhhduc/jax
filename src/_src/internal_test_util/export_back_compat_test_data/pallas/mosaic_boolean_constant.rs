//! `mosaic_boolean_constant.py` fixture descriptor.

use super::super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2026_02_17() -> CompatTestData {
    super::super::platform_fixture_descriptor(
        "tpu",
        "2026-02-18",
        10,
        "mosaic_boolean_constant",
        &["tpu_custom_call"],
        &[],
        &[],
        &[&[]],
        &["f32"],
    )
}
