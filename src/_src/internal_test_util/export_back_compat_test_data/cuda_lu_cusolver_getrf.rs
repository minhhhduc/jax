//! `cuda_lu_cusolver_getrf.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2024_08_19() -> BTreeMap<&'static str, CompatTestData> {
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
                "cuda",
                "2024-08-19",
                9,
                "lu",
                &["cu_lu_pivots_to_permutation", "cusolver_getrf_ffi"],
                &[],
                &[],
                &[&[3, 4], &[3], &[3]],
                &[matrix_dtype, "i32", "i32"],
            ),
        )
    })
    .collect()
}
