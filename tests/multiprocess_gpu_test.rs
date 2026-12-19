//! Port of `jax/tests/multiprocess_gpu_test.py`.

use jax::_src::distributed::is_initialized;

#[test]
fn multiprocess_gpu_state_check_is_callable() {
    let _ = is_initialized();
}
