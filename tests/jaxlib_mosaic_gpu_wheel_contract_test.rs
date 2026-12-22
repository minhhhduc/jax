use jaxlib::mosaic::gpu::wheel::{self, setup};

#[test]
fn mosaic_gpu_wheel_metadata_matches_setup_contract() {
    assert_eq!(wheel::__version__, "0.12.1");
    assert_eq!(setup::version_for_build(), wheel::__version__);
    assert_eq!(setup::CUDA_VERSION, 0);
    assert_eq!(setup::PROJECT_NAME, "mosaic_gpu-cuda0");
    assert_eq!(setup::PACKAGE_NAME, "mosaic_gpu.mosaic_gpu_cuda0");
    assert_eq!(setup::PACKAGE_PATTERNS[1], "mosaic_gpu.mosaic_gpu_cuda0.*");
    assert_eq!(setup::ENTRY_POINT_GROUP, "mosaic_gpu");
    assert_eq!(
        setup::ENTRY_POINT,
        "mosaic_gpu_cuda0 = mosaic_gpu.mosaic_gpu_cuda0"
    );
    assert_eq!(setup::INSTALL_REQUIRES, &[] as &[&str]);
    assert_eq!(setup::PACKAGE_DATA, &["*.so"]);
    assert!(!setup::ZIP_SAFE);
}

#[test]
fn mosaic_gpu_cuda_extra_names_match_placeholder_setup() {
    assert_eq!(
        setup::cuda_extra_requirements(),
        vec![
            "nvidia-cublas",
            "nvidia-cuda-cupti",
            "nvidia-cuda-nvcc",
            "nvidia-cuda-runtime",
            "nvidia-cudnn-cu0",
            "nvidia-cufft",
            "nvidia-cusolver",
            "nvidia-cusparse",
            "nvidia-nccl-cu0",
            "nvidia-nvjitlink",
            "nvidia-cuda-nvrtc",
            "nvidia-nvshmem-cu0",
        ]
    );
}
