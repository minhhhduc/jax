//! Port of core cases from `jax/tests/gpu_info_test.py`.
use jax::_src::gpu_info::get_gpu_names;

#[test]
fn gpu_info_query_does_not_panic() {
    let _ = get_gpu_names();
}
