//! Port of `jax/tests/gpu_memory_flags_test.py`.

use jax::_src::gpu_info::get_gpu_names;

#[test]
fn gpu_names_query_does_not_panic_on_cpu_host() {
    let _names = get_gpu_names();
}
