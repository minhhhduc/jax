//! `tpu_stablehlo_dynamic_reduce_window.py` fixture descriptors.

use std::collections::BTreeMap;

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2023_06_17() -> BTreeMap<&'static str, CompatTestData> {
    [
        (
            "unary",
            super::platform_fixture_descriptor(
                "tpu",
                "2023-06-16",
                6,
                "dynamic_reduce_window_unary",
                &["stablehlo.dynamic_reduce_window"],
                &[&[3, 4]],
                &["f32"],
                &[&[3, 4]],
                &["f32"],
            ),
        ),
        (
            "variadic",
            super::platform_fixture_descriptor(
                "tpu",
                "2023-06-17",
                6,
                "dynamic_reduce_window_variadic",
                &["stablehlo.dynamic_reduce_window"],
                &[&[3, 4], &[3, 4]],
                &["f32", "i32"],
                &[&[2, 2], &[2, 2]],
                &["f32", "i32"],
            ),
        ),
    ]
    .into_iter()
    .collect()
}
