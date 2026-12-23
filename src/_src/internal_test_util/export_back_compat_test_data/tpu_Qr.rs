//! `tpu_Qr.py` fixture descriptor.

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2023_03_17() -> CompatTestData {
    super::platform_fixture_descriptor(
        "tpu",
        "2023-03-17",
        4,
        "qr",
        &["ProductOfElementaryHouseholderReflectors", "Qr"],
        &[],
        &[],
        &[&[3, 3], &[3, 3]],
        &["f32", "f32"],
    )
}
