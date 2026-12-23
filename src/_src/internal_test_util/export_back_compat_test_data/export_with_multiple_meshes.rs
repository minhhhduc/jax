//! `export_with_multiple_meshes.py` serialization descriptors.

use super::super::export_back_compat_test_util::CompatSerializationFixture;

pub fn serializations() -> Vec<CompatSerializationFixture> {
    [9, 10, 11, 12]
        .into_iter()
        .map(CompatSerializationFixture::new)
        .collect()
}
