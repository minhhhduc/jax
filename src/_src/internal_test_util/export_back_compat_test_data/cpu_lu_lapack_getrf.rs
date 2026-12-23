//! `cpu_lu_lapack_getrf.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

const C128: &[&str] = &["lapack_zgetrf_ffi"];
const C64: &[&str] = &["lapack_cgetrf_ffi"];
const F32: &[&str] = &["lapack_sgetrf_ffi"];
const F64: &[&str] = &["lapack_dgetrf_ffi"];

pub fn data_2024_05_31() -> BTreeMap<&'static str, CompatTestData> {
    super::fixture_set(
        "2024-05-31",
        9,
        &[3, 3],
        0,
        1,
        "lu",
        &[("c128", C128), ("c64", C64), ("f32", F32), ("f64", F64)],
    )
}
