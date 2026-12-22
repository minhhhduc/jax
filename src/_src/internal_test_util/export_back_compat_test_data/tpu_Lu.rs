//! `tpu_Lu.py` fixture descriptor.

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2023_03_21() -> CompatTestData {
    super::platform_fixture_descriptor(
        "tpu",
        "2023-03-21",
        4,
        "lu",
        &["LuDecomposition"],
        &[],
        &[],
        &[&[3, 3], &[3], &[3]],
        &["f32", "i32", "i32"],
    )
}
