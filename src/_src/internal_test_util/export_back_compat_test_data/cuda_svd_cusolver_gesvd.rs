//! `cuda_svd_cusolver_gesvd.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

fn family(target: &str, dtype: &'static str, real_dtype: &'static str) -> BTreeMap<&'static str, CompatTestData> {
    [(
        dtype,
        super::platform_fixture_descriptor(
            "cuda",
            "2024-10-08",
            9,
            "svd",
            &[target],
            &[&[2, 4, 4]],
            &[dtype],
            &[&[2, 4, 4], &[2, 4], &[2, 4, 4]],
            &[dtype, real_dtype, dtype],
        ),
    )]
    .into_iter()
    .collect()
}

pub fn data_2024_10_08() -> BTreeMap<&'static str, BTreeMap<&'static str, CompatTestData>> {
    [
        (
            "jacobi",
            [
                ("f32", "cusolver_gesvdj_ffi"),
                ("f64", "cusolver_gesvdj_ffi"),
                ("c64", "cusolver_gesvdj_ffi"),
                ("c128", "cusolver_gesvdj_ffi"),
            ]
            .into_iter()
            .map(|(dtype, target)| {
                let real_dtype = if dtype == "c64" { "f32" } else if dtype == "c128" { "f64" } else { dtype };
                family(target, dtype, real_dtype)
            })
            .flatten()
            .collect(),
        ),
        (
            "qr",
            [
                ("f32", "cusolver_gesvd_ffi"),
                ("f64", "cusolver_gesvd_ffi"),
                ("c64", "cusolver_gesvd_ffi"),
                ("c128", "cusolver_gesvd_ffi"),
            ]
            .into_iter()
            .map(|(dtype, target)| {
                let real_dtype = if dtype == "c64" { "f32" } else if dtype == "c128" { "f64" } else { dtype };
                family(target, dtype, real_dtype)
            })
            .flatten()
            .collect(),
        ),
    ]
    .into_iter()
    .collect()
}
