//! `rocm_tridiagonal_hipsolver_sytrd.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2026_02_04() -> BTreeMap<&'static str, CompatTestData> {
    [
        (
            "f32",
            super::platform_fixture_descriptor(
                "rocm",
                "2026-02-04",
                10,
                "tridiagonal",
                &["hipsolver_sytrd_ffi"],
                &[&[2, 4, 4]],
                &["f32"],
                &[&[2, 4, 4], &[2, 4], &[2, 3], &[2, 3]],
                &["f32", "f32", "f32", "f32"],
            ),
        ),
        (
            "f64",
            super::platform_fixture_descriptor(
                "rocm",
                "2026-02-04",
                10,
                "tridiagonal",
                &["hipsolver_sytrd_ffi"],
                &[&[2, 4, 4]],
                &["f64"],
                &[&[2, 4, 4], &[2, 4], &[2, 3], &[2, 3]],
                &["f64", "f64", "f64", "f64"],
            ),
        ),
        (
            "c64",
            super::platform_fixture_descriptor(
                "rocm",
                "2026-02-04",
                10,
                "tridiagonal",
                &["hipsolver_sytrd_ffi"],
                &[&[2, 4, 4]],
                &["c64"],
                &[&[2, 4, 4], &[2, 4], &[2, 3], &[2, 3]],
                &["c64", "f32", "f32", "c64"],
            ),
        ),
        (
            "c128",
            super::platform_fixture_descriptor(
                "rocm",
                "2026-02-04",
                10,
                "tridiagonal",
                &["hipsolver_sytrd_ffi"],
                &[&[2, 4, 4]],
                &["c128"],
                &[&[2, 4, 4], &[2, 4], &[2, 3], &[2, 3]],
                &["c128", "f64", "f64", "c128"],
            ),
        ),
    ]
    .into_iter()
    .collect()
}
