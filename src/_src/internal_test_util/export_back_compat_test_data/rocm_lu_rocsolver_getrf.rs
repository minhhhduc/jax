//! `rocm_lu_rocsolver_getrf.py` fixture descriptors.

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
    .map(|(dtype, matrix_dtype)| {
        (
            dtype,
            super::platform_fixture_descriptor(
                "rocm",
                "2026-02-04",
                10,
                "lu",
                &["hip_lu_pivots_to_permutation", "hipsolver_getrf_ffi"],
                &[],
                &[],
                &[&[3, 4], &[3], &[3]],
                &[matrix_dtype, "i32", "i32"],
            ),
        )
    })
    .collect()
}
