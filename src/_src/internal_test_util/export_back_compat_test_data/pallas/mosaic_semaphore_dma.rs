//! `mosaic_semaphore_dma.py` fixture descriptor.

use super::super::super::export_back_compat_test_util::CompatTestData;

pub fn semaphore_and_dma_2024_04_22() -> CompatTestData {
    super::super::platform_fixture_descriptor(
        "tpu",
        "2024-04-22",
        9,
        "semaphore_and_dma",
        &["tpu_custom_call"],
        &[],
        &[],
        &[&[]],
        &["f32"],
    )
}
