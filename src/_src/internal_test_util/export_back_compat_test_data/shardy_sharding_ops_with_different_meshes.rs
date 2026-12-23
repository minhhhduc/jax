//! `shardy_sharding_ops_with_different_meshes.py` fixture descriptor.

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2025_06_30() -> CompatTestData {
    let mut data = super::platform_fixture_descriptor(
        "tpu",
        "2025-06-30",
        9,
        "shardy_sharding_ops_with_different_meshes",
        &[],
        &[&[2, 4]],
        &["f32"],
        &[&[2, 4]],
        &["f32"],
    );
    data.nr_devices = 2;
    data
}
