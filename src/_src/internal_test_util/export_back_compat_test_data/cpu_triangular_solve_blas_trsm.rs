//! `cpu_triangular_solve_blas_trsm.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2025_10_20() -> BTreeMap<&'static str, CompatTestData> {
    let fixtures = [
        ("f32", "lapack_strsm_ffi"),
        ("f64", "lapack_dtrsm_ffi"),
        ("c64", "lapack_ctrsm_ffi"),
        ("c128", "lapack_ztrsm_ffi"),
    ];
    fixtures
        .into_iter()
        .map(|(dtype, target)| {
            (
                dtype,
                super::fixture_descriptor(
                    "2025-10-20",
                    10,
                    "triangular_solve",
                    &[target],
                    &[&[4, 4], &[4, 5]],
                    &[dtype, dtype],
                    &[&[4, 5]],
                    &[dtype],
                ),
            )
        })
        .collect()
}
