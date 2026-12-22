//! `cpu_eigh_lapack_syev.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2024_08_19() -> BTreeMap<&'static str, CompatTestData> {
    let fixtures = [
        (
            "c128",
            ["lapack_zheevd_ffi"].as_slice(),
            ["c128", "f64"].as_slice(),
        ),
        (
            "c64",
            ["lapack_cheevd_ffi"].as_slice(),
            ["c64", "f32"].as_slice(),
        ),
        (
            "f32",
            ["lapack_ssyevd_ffi"].as_slice(),
            ["f32", "f32"].as_slice(),
        ),
        (
            "f64",
            ["lapack_dsyevd_ffi"].as_slice(),
            ["f64", "f64"].as_slice(),
        ),
    ];
    fixtures
        .into_iter()
        .map(|(dtype, targets, output_dtypes)| {
            (
                dtype,
                super::fixture_descriptor(
                    "2024-08-19",
                    9,
                    "eigh",
                    targets,
                    &[],
                    &[],
                    &[&[8, 8], &[8]],
                    output_dtypes,
                ),
            )
        })
        .collect()
}
