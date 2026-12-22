//! `cuda_tridiagonal_solve.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2025_06_16() -> BTreeMap<&'static str, CompatTestData> {
    [("f32", "f32"), ("f64", "f64")]
        .into_iter()
        .map(|(dtype, output_dtype)| {
            (
                dtype,
                super::platform_fixture_descriptor(
                    "cuda",
                    "2025-06-16",
                    9,
                    "tridiagonal_solve",
                    &["cusparse_gtsv2_ffi"],
                    &[&[3], &[3], &[3], &[3, 1]],
                    &[dtype, dtype, dtype, dtype],
                    &[&[3, 1]],
                    &[output_dtype],
                ),
            )
        })
        .collect()
}
