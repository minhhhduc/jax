//! `cuda_eigh_cusolver_syev.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2024_09_30() -> BTreeMap<&'static str, CompatTestData> {
    [
        ("f32", "f32", "f32"),
        ("f64", "f64", "f64"),
        ("c64", "c64", "f32"),
        ("c128", "c128", "f64"),
    ]
    .into_iter()
    .map(|(dtype, eigenvectors_dtype, eigenvalues_dtype)| {
        (
            dtype,
            super::platform_fixture_descriptor(
                "cuda",
                "2024-09-30",
                9,
                "eigh",
                &["cusolver_syevd_ffi"],
                &[],
                &[],
                &[&[4, 4], &[4]],
                &[eigenvectors_dtype, eigenvalues_dtype],
            ),
        )
    })
    .collect()
}
