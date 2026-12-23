//! `cpu_hessenberg_lapack_gehrd.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2024_08_31() -> BTreeMap<&'static str, CompatTestData> {
    let fixtures = [
        ("c128", "lapack_zgehrd_ffi", "c128"),
        ("c64", "lapack_cgehrd_ffi", "c64"),
        ("f32", "lapack_sgehrd_ffi", "f32"),
        ("f64", "lapack_dgehrd_ffi", "f64"),
    ];
    fixtures
        .into_iter()
        .map(|(dtype, target, output_dtype)| {
            (
                dtype,
                super::fixture_descriptor(
                    "2024-08-30",
                    9,
                    "hessenberg",
                    &[target],
                    &[],
                    &[],
                    &[&[2, 4, 4], &[2, 3]],
                    &[output_dtype, output_dtype],
                ),
            )
        })
        .collect()
}
