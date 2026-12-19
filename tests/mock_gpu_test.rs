//! Port of `jax/tests/mock_gpu_test.py`.

use jax::_src::gpu_info::get_gpu_names;

#[test]
fn mock_gpu_info_query_succeeds() {
    let _ = get_gpu_names();
}
