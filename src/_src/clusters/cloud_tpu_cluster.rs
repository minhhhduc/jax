//! Port of `jax/_src/clusters/cloud_tpu_cluster.py` (environment detection helpers).

/// Return whether Cloud TPU worker environment variables are present.
pub fn is_env_present() -> bool {
    std::env::var_os("TPU_WORKER_HOSTNAMES").is_some()
        || std::env::var_os("TPU_NAME").is_some()
}

/// Return the optional Cloud TPU worker ID parsed from `TPU_WORKER_ID`.
pub fn process_id() -> Option<usize> {
    std::env::var("TPU_WORKER_ID")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
}
