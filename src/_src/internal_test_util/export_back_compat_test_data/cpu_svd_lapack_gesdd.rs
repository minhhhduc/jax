//! `cpu_svd_lapack_gesdd.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2024_08_13() -> BTreeMap<&'static str, CompatTestData> {
    let fixtures = [
        ("c128", ["lapack_zgesdd_ffi"].as_slice(), ["c128", "f64", "c128"].as_slice()),
        ("c64", ["lapack_cgesdd_ffi"].as_slice(), ["c64", "f32", "c64"].as_slice()),
        ("f32", ["lapack_sgesdd_ffi"].as_slice(), ["f32", "f32", "f32"].as_slice()),
        ("f64", ["lapack_dgesdd_ffi"].as_slice(), ["f64", "f64", "f64"].as_slice()),
    ];
    fixtures
        .into_iter()
        .map(|(dtype, targets, output_dtypes)| {
            (
                dtype,
                super::fixture_descriptor(
                    "2024-08-13",
                    9,
                    "svd",
                    targets,
                    &[&[2, 4, 4]],
                    &[dtype],
                    &[&[2, 4, 4], &[2, 4], &[2, 4, 4]],
                    output_dtypes,
                ),
            )
        })
        .collect()
}
