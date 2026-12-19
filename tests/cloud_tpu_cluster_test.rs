//! Port of core cases from `jax/tests/cloud_tpu_cluster_test.py`.
use jax::_src::clusters::cloud_tpu_cluster::is_env_present;

#[test]
fn cloud_tpu_cluster_env_check_does_not_panic() {
    let _ = is_env_present();
}
