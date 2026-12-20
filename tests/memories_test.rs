//! Port of the memory-space assertions in `jax/tests/memories_test.py`
//! (`core.MemorySpace.Device`/`Host` appear in avals and jaxpr text) plus the
//! TPU spaces from `jax/_src/pallas/mosaic/core.py`.

use jax::_src::core::MemorySpace;
use jax::_src::pallas::mosaic::core::MemorySpace as TpuMemorySpace;

#[test]
fn core_memory_space_variants_are_distinct_and_render_as_source() {
    assert_ne!(MemorySpace::Device, MemorySpace::Host);
    assert_ne!(MemorySpace::Any, MemorySpace::Device);
    assert_eq!(MemorySpace::Device.to_string(), "MemorySpace.Device");
    assert_eq!(MemorySpace::Host.to_string(), "MemorySpace.Host");
    assert_eq!(MemorySpace::Any.to_string(), "MemorySpace.Any");
}

#[test]
fn tpu_memory_space_variants_are_distinct() {
    assert_ne!(TpuMemorySpace::Vmem, TpuMemorySpace::Smem);
    assert_ne!(TpuMemorySpace::Hbm, TpuMemorySpace::Vmem);
    assert_eq!(TpuMemorySpace::Vmem.value(), "vmem");
    assert_eq!(TpuMemorySpace::Smem.value(), "smem");
    assert_eq!(TpuMemorySpace::Hbm.value(), "hbm");
}
