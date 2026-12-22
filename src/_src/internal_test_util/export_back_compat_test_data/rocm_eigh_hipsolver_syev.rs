//! `rocm_eigh_hipsolver_syev.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

fn fixture(target: &str, dtype: &str, size: usize) -> CompatTestData {
    super::platform_fixture_descriptor(
        "rocm",
        "2024-08-05",
        9,
        "eigh",
        &[target],
        &[],
        &[],
        &[&[size, size], &[size]],
        &[dtype, dtype],
    )
}

pub fn data_2024_08_05() -> BTreeMap<&'static str, CompatTestData> {
    [
        ("f32_syevj", fixture("hipsolver_syevj", "f32", 8)),
        ("f32_syevd", fixture("hipsolver_syevd", "f32", 36)),
        ("f64_syevj", fixture("hipsolver_syevj", "f64", 8)),
        ("f64_syevd", fixture("hipsolver_syevd", "f64", 36)),
    ]
    .into_iter()
    .collect()
}
