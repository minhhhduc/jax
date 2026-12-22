//! `cpu_tridiagonal_solve_lapack_gtsv.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2025_01_09() -> BTreeMap<&'static str, CompatTestData> {
    let fixtures = [
        ("f32", "lapack_sgtsv_ffi"),
        ("f64", "lapack_dgtsv_ffi"),
        ("c64", "lapack_cgtsv_ffi"),
        ("c128", "lapack_zgtsv_ffi"),
    ];
    fixtures
        .into_iter()
        .map(|(dtype, target)| {
            (
                dtype,
                super::fixture_descriptor(
                    "2025-01-09",
                    9,
                    "tridiagonal_solve",
                    &[target],
                    &[&[2, 4], &[2, 4], &[2, 4], &[2, 4, 3]],
                    &[dtype, dtype, dtype, dtype],
                    &[&[2, 4, 3]],
                    &[dtype],
                ),
            )
        })
        .collect()
}
