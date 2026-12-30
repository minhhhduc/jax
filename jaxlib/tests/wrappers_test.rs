use jaxlib::cpu_sparse::CPU_SPARSE_AVAILABLE;
use jaxlib::gpu_common_utils::get_cuda_versions;
use jaxlib::gpu_linalg::GPU_LINALG_AVAILABLE;
use jaxlib::gpu_prng::GPU_PRNG_AVAILABLE;
use jaxlib::gpu_rnn::GPU_RNN_AVAILABLE;
use jaxlib::gpu_solver::GPU_SOLVER_AVAILABLE;
use jaxlib::gpu_sparse::GPU_SPARSE_AVAILABLE;
use jaxlib::gpu_triton::GPU_TRITON_AVAILABLE;
use jaxlib::lapack::LAPACK_AVAILABLE;
use jaxlib::plugin_support::PluginLibraryInfo;

#[test]
fn jaxlib_wrapper_flags_compile() {
    assert!(!CPU_SPARSE_AVAILABLE);
    assert!(get_cuda_versions().is_none());
    assert!(!GPU_LINALG_AVAILABLE);
    assert!(!GPU_PRNG_AVAILABLE);
    assert!(!GPU_RNN_AVAILABLE);
    assert!(!GPU_SOLVER_AVAILABLE);
    assert!(!GPU_SPARSE_AVAILABLE);
    assert!(!GPU_TRITON_AVAILABLE);
    assert!(!LAPACK_AVAILABLE);
    let info = PluginLibraryInfo {
        name: "pjrt_cpu".into(),
        path: "/home/revent/opt/pjrt_c_api_cpu_plugin.so".into(),
    };
    assert_eq!(info.name, "pjrt_cpu");
}
