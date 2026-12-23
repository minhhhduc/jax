//! `rocm_svd_hipsolver_gesvd.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

fn fixture(target: &str, dtype: &'static str, real_dtype: &'static str) -> CompatTestData {
    super::platform_fixture_descriptor(
        "rocm",
        "2026-02-04",
        10,
        "svd",
        &[target],
        &[&[2, 4, 4]],
        &[dtype],
        &[&[2, 4, 4], &[2, 4], &[2, 4, 4]],
        &[dtype, real_dtype, dtype],
    )
}

fn family(target: &str) -> BTreeMap<&'static str, CompatTestData> {
    [
        ("f32", "f32"),
        ("f64", "f64"),
        ("c64", "f32"),
        ("c128", "f64"),
    ]
    .into_iter()
    .map(|(dtype, real_dtype)| (dtype, fixture(target, dtype, real_dtype)))
    .collect()
}

pub fn data_2026_02_04() -> BTreeMap<&'static str, BTreeMap<&'static str, CompatTestData>> {
    [
        ("jacobi", family("hipsolver_gesvdj_ffi")),
        ("qr", family("hipsolver_gesvd_ffi")),
        (
            "gesdd",
            [("f32", fixture("hipsolver_gesdd_ffi", "f32", "f32"))]
                .into_iter()
                .collect(),
        ),
    ]
    .into_iter()
    .collect()
}
