//! `cuda_tridiagonal_cusolver_sytrd.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2025_01_09() -> BTreeMap<&'static str, CompatTestData> {
    [
        ("f32", "f32", "f32"),
        ("f64", "f64", "f64"),
        ("c64", "c64", "f32"),
        ("c128", "c128", "f64"),
    ]
    .into_iter()
    .map(|(dtype, matrix_dtype, real_dtype)| {
        (
            dtype,
            super::platform_fixture_descriptor(
                "cuda",
                "2025-01-09",
                9,
                "tridiagonal",
                &["cusolver_sytrd_ffi"],
                &[&[2, 4, 4]],
                &[matrix_dtype],
                &[&[2, 4, 4], &[2, 4], &[2, 3], &[2, 3]],
                &[matrix_dtype, real_dtype, real_dtype, matrix_dtype],
            ),
        )
    })
    .collect()
}
