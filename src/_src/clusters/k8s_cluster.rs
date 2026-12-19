//! Port of `jax/_src/clusters/k8s_cluster.py` (environment detection helpers).

/// Return whether Kubernetes cluster environment variables are present.
pub fn is_env_present() -> bool {
    std::env::var_os("KUBERNETES_SERVICE_HOST").is_some()
        && std::env::var_os("KUBERNETES_SERVICE_PORT").is_some()
}

/// Read the coordinator port from `JAX_COORDINATOR_PORT` (default `1234`).
pub fn coordinator_port() -> u16 {
    std::env::var("JAX_COORDINATOR_PORT")
        .ok()
        .and_then(|v| v.parse::<u16>().ok())
        .unwrap_or(1234)
}
