//! Port of `jax/tests/mock_gpu_test.py`.

use jax::_src::gpu_info::{
    get_gpu_names, gpu_info_from_version, gpu_version_from_device_kind, GpuVersion,
};

#[test]
fn mock_gpu_info_query_succeeds() {
    let _ = get_gpu_names();
}

#[test]
fn gpu_version_contract_prefers_longer_marketing_names() {
    assert_eq!(
        gpu_version_from_device_kind("NVIDIA A100-SXM4-40GB"),
        Some(GpuVersion::A100)
    );
    assert_eq!(
        gpu_version_from_device_kind("NVIDIA GeForce RTX 4090"),
        Some(GpuVersion::Rtx4090)
    );
    let info = gpu_info_from_version(GpuVersion::H100);
    assert_eq!(info.arch_name, "9.0");
    assert_eq!(info.compute_capability, 90);
}
