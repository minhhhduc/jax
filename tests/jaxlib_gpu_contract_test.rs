use jaxlib::{
    cpu_sparse,
    gpu_common_utils::{self, GpuLibNotLinkedError, GPU_LIB_NOT_LINKED_ERROR_MSG},
    gpu_linalg, gpu_prng, gpu_rnn,
};

#[test]
fn sparse_and_gpu_registration_contracts_match_source() {
    assert!(cpu_sparse::has_cpu_sparse_export("registrations"));
    assert_eq!(cpu_sparse::cpu_registration_platforms(), &["cpu"]);
    assert_eq!(cpu_sparse::cpu_registration_api_version(), 1);

    assert_eq!(gpu_linalg::registration_platforms(), &["CUDA", "ROCM", "ONEAPI"]);
    assert_eq!(gpu_linalg::registration_api_version(), 1);
    assert!(gpu_linalg::batch_partitionable_targets().is_empty());
    assert_eq!(gpu_prng::registration_platforms(), &["CUDA", "ROCM", "ONEAPI"]);
    assert_eq!(gpu_prng::ffi_api_version("uniform_ffi"), 1);
    assert_eq!(gpu_prng::ffi_api_version("uniform"), 0);
}

#[test]
fn gpu_unlinked_error_preserves_source_message() {
    let error = gpu_common_utils::gpu_lib_not_linked_error();
    assert_eq!(error, GpuLibNotLinkedError);
    assert_eq!(error.to_string(), GPU_LIB_NOT_LINKED_ERROR_MSG);
    assert!(gpu_common_utils::has_gpu_common_export("GpuLibNotLinkedError"));
}

#[test]
fn rnn_descriptor_contract_preserves_dtype_and_call_targets() {
    assert_eq!(gpu_rnn::RnnDType::parse("float32").unwrap(), gpu_rnn::RnnDType::F32);
    assert_eq!(gpu_rnn::RnnDType::parse("complex128").unwrap(), gpu_rnn::RnnDType::C128);
    assert!(gpu_rnn::RnnDType::parse("int32").unwrap_err().contains("Unknown output type"));

    let forward = gpu_rnn::RnnCallContract {
        platform: "cu".into(),
        backward: false,
        api_version: 4,
    };
    assert_eq!(forward.target_name().unwrap(), "cudnn_rnn_ffi");
    let backward = gpu_rnn::RnnCallContract {
        platform: "hip".into(),
        backward: true,
        api_version: 4,
    };
    assert_eq!(backward.target_name().unwrap(), "hipdnn_rnn_bwd_ffi");
    assert!(gpu_rnn::has_gpu_rnn_export("cudnn_rnn_lowering"));
}
