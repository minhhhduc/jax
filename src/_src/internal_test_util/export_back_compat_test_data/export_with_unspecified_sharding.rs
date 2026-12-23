//! `export_with_unspecified_sharding.py` serialization descriptors.

use super::super::export_back_compat_test_util::CompatSerializationFixture;

pub fn serializations() -> Vec<CompatSerializationFixture> {
    [6, 8, 11, 12]
        .into_iter()
        .map(CompatSerializationFixture::new)
        .collect()
}
