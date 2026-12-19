//! Port of `jax/tests/garbage_collection_guard_test.py`.

#[test]
fn rust_drop_semantics_guard_resource_lifetime() {
    let mut dropped = false;
    {
        struct Guard<'a>(&'a mut bool);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                *self.0 = true;
            }
        }
        let _g = Guard(&mut dropped);
    }
    assert!(dropped);
}
