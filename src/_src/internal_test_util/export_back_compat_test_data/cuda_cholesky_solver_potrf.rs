//! `cuda_cholesky_solver_potrf.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2025_10_15() -> BTreeMap<&'static str, CompatTestData> {
    [
        ("f32", "f32"),
        ("f64", "f64"),
        ("c64", "c64"),
        ("c128", "c128"),
    ]
    .into_iter()
    .map(|(dtype, output_dtype)| {
        (
            dtype,
            super::platform_fixture_descriptor(
                "cuda",
                "2025-10-15",
                10,
                "cholesky",
                &["cusolver_potrf_ffi"],
                &[&[4, 4]],
                &[dtype],
                &[&[4, 4]],
                &[output_dtype],
            ),
        )
    })
    .collect()
}
