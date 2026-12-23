//! Frontend contract for jax/_src/clusters/mpi4py_cluster.py.

use num_bigint::BigInt;

use super::cluster::{ClusterContext, ClusterEnv, ClusterError};

/// Preserve the source failure when the optional mpi4py/native adapter is
/// absent.
pub fn validate_adapter_available(has_provider: bool) -> Result<(), ClusterError> {
    if !has_provider {
        return Err(ClusterError::RuntimeError {
            message: "mpi4py is not available for distributed initialization.".to_owned(),
        });
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Mpi4pyCluster;

impl Mpi4pyCluster {
    fn provider<'a>(
        context: &'a dyn ClusterContext,
    ) -> Result<&'a dyn super::cluster::Mpi4pyProvider, ClusterError> {
        let provider = context.mpi4py_provider();
        validate_adapter_available(provider.is_some())?;
        Ok(provider.expect("validated mpi4py provider"))
    }
}

impl ClusterEnv for Mpi4pyCluster {
    fn name(&self) -> &'static str {
        "mpi4py"
    }

    fn source_class_name(&self) -> &'static str {
        "Mpi4pyCluster"
    }

    fn opt_in_only_method(&self) -> bool {
        true
    }

    fn is_env_present(&self, context: &dyn ClusterContext) -> bool {
        context.mpi4py_provider().is_some()
    }

    fn get_coordinator_address(
        &self,
        context: &dyn ClusterContext,
        timeout_secs: Option<BigInt>,
        override_coordinator_port: Option<&str>,
    ) -> Result<String, ClusterError> {
        Self::provider(context)?.get_coordinator_address(timeout_secs, override_coordinator_port)
    }

    fn get_process_count(&self, context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        Self::provider(context)?.get_process_count()
    }

    fn get_process_id(&self, context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        Self::provider(context)?.get_process_id()
    }

    fn get_local_process_id(
        &self,
        context: &dyn ClusterContext,
    ) -> Result<Option<BigInt>, ClusterError> {
        Self::provider(context)?.get_local_process_id()
    }
}

/// Return whether MPI4Py process-rank environment variables are present.
pub fn is_env_present() -> bool {
    std::env::var_os("PMI_SIZE").is_some() || std::env::var_os("OMPI_COMM_WORLD_SIZE").is_some()
}
