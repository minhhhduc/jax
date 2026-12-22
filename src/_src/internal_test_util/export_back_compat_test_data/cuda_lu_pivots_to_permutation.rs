//! `cuda_lu_pivots_to_permutation.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2025_04_01() -> BTreeMap<&'static str, CompatTestData> {
    [(
        "default",
        super::platform_fixture_descriptor(
            "cuda",
            "2025-04-01",
            9,
            "lu_pivots_to_permutation",
            &["cu_lu_pivots_to_permutation"],
            &[],
            &[],
            &[&[2, 3, 8]],
            &["i32"],
        ),
    )]
    .into_iter()
    .collect()
}
