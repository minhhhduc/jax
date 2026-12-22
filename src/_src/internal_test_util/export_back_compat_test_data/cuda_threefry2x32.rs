//! `cuda_threefry2x32.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2024_07_30() -> BTreeMap<&'static str, CompatTestData> {
    [(
        "default",
        super::platform_fixture_descriptor(
            "cuda",
            "2024-07-30",
            9,
            "threefry2x32",
            &["cu_threefry2x32_ffi"],
            &[&[2]],
            &["u32"],
            &[&[2, 4]],
            &["f32"],
        ),
    )]
    .into_iter()
    .collect()
}
