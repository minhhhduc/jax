use jaxlib::{gpu_common_utils::GPU_LIB_NOT_LINKED_ERROR_MSG, mosaic::gpu::ext};

#[test]
fn mosaic_gpu_extension_keeps_native_provider_boundary() {
    assert!(!ext::_cupti_v2_available());
    for error in [
        ext::_sync_all_devices().unwrap_err(),
        ext::_cupti_init().unwrap_err(),
        ext::_cupti_get_timings(true).unwrap_err(),
        ext::_get_ptxas_isa_version().unwrap_err(),
    ] {
        assert_eq!(error.to_string(), GPU_LIB_NOT_LINKED_ERROR_MSG);
    }
}
