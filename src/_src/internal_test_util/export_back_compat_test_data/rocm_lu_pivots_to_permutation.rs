//! `rocm_lu_pivots_to_permutation.py` fixture descriptor.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2026_02_04() -> BTreeMap<&'static str, CompatTestData> {
    [(
        "default",
        super::platform_fixture_descriptor(
            "rocm",
            "2026-02-04",
            10,
            "lu_pivots_to_permutation",
            &["hip_lu_pivots_to_permutation"],
            &[],
            &[],
            &[&[2, 3, 8]],
            &["i32"],
        ),
    )]
    .into_iter()
    .collect()
}
