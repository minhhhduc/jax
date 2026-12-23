//! `rocm_threefry2x32.py` fixture descriptor.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2026_02_05() -> BTreeMap<&'static str, CompatTestData> {
    [(
        "default",
        super::platform_fixture_descriptor(
            "rocm",
            "2026-02-05",
            10,
            "threefry2x32",
            &["hip_threefry2x32_ffi"],
            &[&[2]],
            &["u32"],
            &[&[2, 4]],
            &["f32"],
        ),
    )]
    .into_iter()
    .collect()
}
