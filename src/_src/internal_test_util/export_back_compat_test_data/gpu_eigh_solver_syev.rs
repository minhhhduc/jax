//! `gpu_eigh_solver_syev.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2026_02_16() -> BTreeMap<&'static str, CompatTestData> {
    [
        ("f32", "f32", "f32"),
        ("f64", "f64", "f64"),
        ("c64", "c64", "f32"),
        ("c128", "c128", "f64"),
    ]
    .into_iter()
    .map(|(dtype, matrix_dtype, eigenvalue_dtype)| {
        (
            dtype,
            super::platform_fixture_descriptor(
                "rocm",
                "2026-02-16",
                10,
                "eigh",
                &["hipsolver_syevd_ffi"],
                &[],
                &[],
                &[&[4, 4], &[4]],
                &[matrix_dtype, eigenvalue_dtype],
            ),
        )
    })
    .collect()
}
