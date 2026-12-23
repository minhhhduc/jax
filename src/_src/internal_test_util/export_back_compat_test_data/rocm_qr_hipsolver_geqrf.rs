//! `rocm_qr_hipsolver_geqrf.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2026_02_04() -> BTreeMap<&'static str, CompatTestData> {
    [
        ("f32", "f32"),
        ("f64", "f64"),
        ("c64", "c64"),
        ("c128", "c128"),
    ]
    .into_iter()
    .map(|(dtype, output_dtype)| {
        (
            dtype,
            super::platform_fixture_descriptor(
                "rocm",
                "2026-02-04",
                10,
                "qr",
                &["hipsolver_geqrf_ffi", "hipsolver_orgqr_ffi"],
                &[],
                &[],
                &[&[2, 3, 3], &[2, 3, 3]],
                &[output_dtype, output_dtype],
            ),
        )
    })
    .collect()
}
