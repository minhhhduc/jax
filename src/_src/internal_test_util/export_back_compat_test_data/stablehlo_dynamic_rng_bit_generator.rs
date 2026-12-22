//! `stablehlo_dynamic_rng_bit_generator.py` fixture descriptor.

use super::super::export_back_compat_test_util::CompatTestData;

pub fn data_2023_06_17() -> CompatTestData {
    super::platform_fixture_descriptor(
        "cpu",
        "2023-06-17",
        6,
        "dynamic_rng_bit_generator",
        &["stablehlo.dynamic_rng_bit_generator"],
        &[&[4], &[2, 3]],
        &["u32", "f32"],
        &[&[6, 4]],
        &["u32"],
    )
}
