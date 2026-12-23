//! `cpu_qr_lapack_geqrf.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

const C128: &[&str] = &["lapack_zgeqrf_ffi", "lapack_zungqr_ffi"];
const C64: &[&str] = &["lapack_cgeqrf_ffi", "lapack_cungqr_ffi"];
const F32: &[&str] = &["lapack_sgeqrf_ffi", "lapack_sorgqr_ffi"];
const F64: &[&str] = &["lapack_dgeqrf_ffi", "lapack_dorgqr_ffi"];

pub fn data_2025_04_02() -> BTreeMap<&'static str, CompatTestData> {
    super::fixture_set(
        "2025-04-02",
        9,
        &[3, 3],
        0,
        2,
        "qr",
        &[("c128", C128), ("c64", C64), ("f32", F32), ("f64", F64)],
    )
}
