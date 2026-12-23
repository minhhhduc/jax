//! `rocm_cholesky_solver_potrf.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2026_02_05() -> BTreeMap<&'static str, CompatTestData> {
    [
        ("f32", "f32", "2026-02-05"),
        ("f64", "f64", "2026-02-05"),
        ("c64", "c64", "2026-02-05"),
        ("c128", "c128", "2026-02-12"),
    ]
    .into_iter()
    .map(|(dtype, output_dtype, date)| {
        (
            dtype,
            super::platform_fixture_descriptor(
                "rocm",
                date,
                10,
                "cholesky",
                &["hipsolver_potrf_ffi"],
                &[&[4, 4]],
                &[dtype],
                &[&[4, 4]],
                &[output_dtype],
            ),
        )
    })
    .collect()
}
