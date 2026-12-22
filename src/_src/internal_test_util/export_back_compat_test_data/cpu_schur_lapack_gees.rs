//! `cpu_schur_lapack_gees.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2024_11_29() -> BTreeMap<&'static str, CompatTestData> {
    let fixtures = [
        ("c128", "lapack_zgees_ffi"),
        ("c64", "lapack_cgees_ffi"),
        ("f32", "lapack_sgees_ffi"),
        ("f64", "lapack_dgees_ffi"),
    ];
    fixtures
        .into_iter()
        .map(|(dtype, target)| {
            (
                dtype,
                super::fixture_descriptor(
                    "2024-12-02",
                    9,
                    "schur",
                    &[target],
                    &[&[4, 4]],
                    &[dtype],
                    &[&[4, 4], &[4, 4]],
                    &[dtype, dtype],
                ),
            )
        })
        .collect()
}
