//! Port of `jax/_src/clusters/mpi4py_cluster.py` (environment detection helpers).

/// Return whether MPI4Py process-rank environment variables are present.
pub fn is_env_present() -> bool {
    std::env::var_os("PMI_SIZE").is_some() || std::env::var_os("OMPI_COMM_WORLD_SIZE").is_some()
}
