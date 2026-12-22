//! `cpu_eig_lapack_geev.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2024_08_19() -> BTreeMap<&'static str, CompatTestData> {
    [
        ("c128", "lapack_zgeev_ffi", "c128"),
        ("c64", "lapack_cgeev_ffi", "c64"),
        ("f32", "lapack_sgeev_ffi", "c64"),
        ("f64", "lapack_dgeev_ffi", "c128"),
    ]
    .into_iter()
    .map(|(dtype, target, output_dtype)| {
        (
            dtype,
            super::fixture_descriptor(
                "2024-08-19",
                9,
                "eig",
                &[target],
                &[],
                &[],
                &[&[4], &[4, 4], &[4, 4]],
                &[output_dtype, output_dtype, output_dtype],
            ),
        )
    })
    .collect()
}
