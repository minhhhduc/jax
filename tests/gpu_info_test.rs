//! Port of core cases from `jax/tests/gpu_info_test.py`.
use jax::_src::gpu_info::{GpuVersion, get_gpu_names, gpu_info_from_version, gpu_version_from_device_kind};

#[test]
fn gpu_info_query_does_not_panic() {
    let _ = get_gpu_names();
}

#[test]
fn gpu_version_and_architecture_mapping_preserve_source_contract() {
    assert_eq!(
        gpu_version_from_device_kind("NVIDIA A100-SXM4-40GB"),
        Some(GpuVersion::A100)
    );
    assert_eq!(gpu_version_from_device_kind("AMD gfx942"), None);

    let info = gpu_info_from_version(GpuVersion::H100);
    assert_eq!(info.arch_name, "9.0");
    assert_eq!(info.compute_capability, 90);
    assert_eq!(info.gpu_version, Some(GpuVersion::H100));
}
