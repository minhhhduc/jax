use jax::_src::clusters::{cloud_tpu_cluster, k8s_cluster, mpi4py_cluster};
use jax::_src::gpu_info::get_gpu_names;

#[test]
fn cluster_env_probes_and_gpu_info_run_without_panicking() {
    let _ = k8s_cluster::is_env_present();
    assert!(k8s_cluster::coordinator_port() > 0);
    let _ = cloud_tpu_cluster::is_env_present();
    let _ = cloud_tpu_cluster::process_id();
    let _ = mpi4py_cluster::is_env_present();
    let _ = get_gpu_names();
}
