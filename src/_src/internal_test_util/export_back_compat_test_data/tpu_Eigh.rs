//! `tpu_Eigh.py` fixture descriptor.

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data() -> CompatTestData {
    super::platform_fixture_descriptor(
        "tpu",
        "2023-03-16",
        4,
        "eigh",
        &["Eigh"],
        &[],
        &[],
        &[&[8, 8], &[8]],
        &["f32", "f32"],
    )
}
