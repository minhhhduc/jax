//! `cuda_digamma.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2026_10_26() -> BTreeMap<&'static str, CompatTestData> {
    super::dated_fixtures("cuda", "cu_digamma_ffi", "digamma")
}
