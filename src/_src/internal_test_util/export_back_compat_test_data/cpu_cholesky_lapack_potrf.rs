//! `cpu_cholesky_lapack_potrf.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

const C128: &[&str] = &["lapack_zpotrf_ffi"];
const C64: &[&str] = &["lapack_cpotrf_ffi"];
const F32: &[&str] = &["lapack_spotrf_ffi"];
const F64: &[&str] = &["lapack_dpotrf_ffi"];

pub fn data_2024_05_31() -> BTreeMap<&'static str, CompatTestData> {
    super::fixture_set(
        "2024-05-31",
        9,
        &[4, 4],
        1,
        1,
        "cholesky",
        &[("c128", C128), ("c64", C64), ("f32", F32), ("f64", F64)],
    )
}
