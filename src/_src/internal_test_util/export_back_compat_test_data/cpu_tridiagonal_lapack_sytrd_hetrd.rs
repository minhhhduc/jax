//! `cpu_tridiagonal_lapack_sytrd_hetrd.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2024_12_01() -> BTreeMap<&'static str, CompatTestData> {
    [
        ("c128", "lapack_zhetrd_ffi"),
        ("c64", "lapack_chetrd_ffi"),
        ("f32", "lapack_ssytrd_ffi"),
        ("f64", "lapack_dsytrd_ffi"),
    ]
    .into_iter()
    .map(|(dtype, target)| {
        (
            dtype,
            super::fixture_descriptor(
                "2024-12-01",
                9,
                "tridiagonal",
                &[target],
                &[],
                &[],
                &[&[2, 4, 4], &[2, 4], &[2, 3], &[2, 3]],
                &[dtype, dtype, dtype, dtype],
            ),
        )
    })
    .collect()
}
