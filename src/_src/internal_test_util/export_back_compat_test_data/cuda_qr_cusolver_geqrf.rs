//! `cuda_qr_cusolver_geqrf.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2024_09_26() -> BTreeMap<&'static str, CompatTestData> {
    [
        ("f32", "cusolver_geqrf_ffi"),
        ("f64", "cusolver_geqrf_ffi"),
        ("c64", "cusolver_geqrf_ffi"),
        ("c128", "cusolver_geqrf_ffi"),
    ]
    .into_iter()
    .map(|(dtype, geqrf_target)| {
        (
            dtype,
            super::platform_fixture_descriptor(
                "cuda",
                "2024-09-26",
                9,
                "qr",
                &[geqrf_target, "cusolver_orgqr_ffi"],
                &[],
                &[],
                &[&[2, 3, 3], &[2, 3, 3]],
                &[dtype, dtype],
            ),
        )
    })
    .collect()
}
