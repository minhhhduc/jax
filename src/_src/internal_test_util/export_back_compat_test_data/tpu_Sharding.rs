//! `tpu_Sharding.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

fn fixture(date: &str, version: u32, targets: &[&str]) -> CompatTestData {
    let mut data = super::platform_fixture_descriptor(
        "tpu",
        date,
        version,
        "sharding",
        targets,
        &[&[2, 4]],
        &["f32"],
        &[&[2, 4]],
        &["f32"],
    );
    data.nr_devices = 2;
    data
}

pub fn data_2025_06_30() -> BTreeMap<&'static str, CompatTestData> {
    [
        (
            "gspmd",
            fixture(
                "2023-03-15",
                4,
                &["SPMDFullToShardShape", "SPMDShardToFullShape", "Sharding"],
            ),
        ),
        ("shardy", fixture("2025-06-30", 9, &[])),
    ]
    .into_iter()
    .collect()
}
