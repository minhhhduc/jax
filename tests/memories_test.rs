//! Port of `jax/tests/memories_test.py`.

use jax::_src::pallas::core::MemorySpace;

#[test]
fn memory_space_variants_are_distinct() {
    assert_ne!(MemorySpace::Vmem, MemorySpace::Smem);
    assert_ne!(MemorySpace::Hbm, MemorySpace::Vmem);
}
