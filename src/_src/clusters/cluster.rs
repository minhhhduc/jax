//! Cluster-environment protocol and ordered distributed-parameter detection.
//!
//! The upstream module discovers subclasses through Python import order. Rust
//! uses an explicit [`ClusterRegistry`] instead, retaining that order and
//! keeping unavailable provider families explicit rather than pretending that
//! they were detected.

use std::fmt;
use std::sync::Arc;

use num_bigint::BigInt;

use crate::_src::clusters::cloud_tpu_cluster::TpuMetadataProvider;
use crate::_src::logging_config::{self, LogLevel};

/// The source class-registration order after `clusters/__init__.py` imports
/// the provider modules. The cloud TPU module defines the base class and then
/// GCE before GKE, while K8s inherits the base class's empty name.
pub const DEFAULT_CLUSTER_IMPORT_ORDER: &[&str] =
    &["ompi", "slurm", "mpi4py", "tpu", "gcetpu", "gketpu", ""];

/// Public names re-exported by the source `clusters/__init__.py`, in order.
pub const DEFAULT_CLUSTER_EXPORT_ORDER: &[&str] = &[
    "ClusterEnv",
    "OmpiCluster",
    "SlurmCluster",
    "Mpi4pyCluster",
    "GkeTpuCluster",
    "GceTpuCluster",
    "K8sCluster",
];

/// Cloud TPU status supplied by the owning cloud-TPU provider.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CloudTpuStatus {
    Present,
    Absent,
    #[default]
    Unknown,
}

/// Environment/context seam used by cluster providers.
pub trait ClusterContext {
    fn env(&self, name: &str) -> Option<String>;

    /// Optional metadata/file seam used by the Cloud TPU providers.  The
    /// default context deliberately has no HTTP, DNS, or filesystem adapter.
    fn tpu_metadata_provider(&self) -> Option<&dyn TpuMetadataProvider> {
        None
    }

    fn cloud_tpu_status(&self) -> CloudTpuStatus {
        CloudTpuStatus::Unknown
    }

    /// Optional MPI4Py-equivalent dependency used by Open MPI 5+.
    fn mpi4py_provider(&self) -> Option<&dyn Mpi4pyProvider> {
        None
    }

    fn k8s_api_provider(&self) -> Option<&dyn super::k8s_cluster::K8sApiProvider> {
        None
    }
}

/// Real process environment context. Cloud TPU detection remains unknown until
/// its provider is translated and injected.
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemClusterContext;

impl ClusterContext for SystemClusterContext {
    fn env(&self, name: &str) -> Option<String> {
        std::env::var(name).ok()
    }
}

/// Errors returned by environment providers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClusterError {
    MissingEnvironment {
        variable: &'static str,
    },
    InvalidInteger {
        variable: &'static str,
        value: String,
    },
    UnsupportedProvider {
        name: &'static str,
    },
    RuntimeError {
        message: String,
    },
}

impl fmt::Display for ClusterError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingEnvironment { variable } => {
                write!(
                    formatter,
                    "required environment variable {variable} is missing"
                )
            }
            Self::InvalidInteger { value, .. } => {
                write!(
                    formatter,
                    "invalid literal for int() with base 10: {}",
                    crate::_src::deprecations::python_repr(value)
                )
            }
            Self::UnsupportedProvider { name } => {
                write!(formatter, "cluster provider {name} is not implemented")
            }
            Self::RuntimeError { message } => formatter.write_str(message),
        }
    }
}

impl std::error::Error for ClusterError {}

/// Injected MPI4Py-equivalent operations used by Open MPI 5+.
///
/// The project does not embed Python or invent an MPI ABI; a native MPI
/// adapter can implement this boundary when one is available.
pub trait Mpi4pyProvider: Send + Sync {
    fn get_coordinator_address(
        &self,
        timeout_secs: Option<BigInt>,
        override_coordinator_port: Option<&str>,
    ) -> Result<String, ClusterError>;

    fn get_process_count(&self) -> Result<BigInt, ClusterError>;

    fn get_process_id(&self) -> Result<BigInt, ClusterError>;

    fn get_local_process_id(&self) -> Result<Option<BigInt>, ClusterError>;
}

/// Cluster-environment provider protocol.
pub trait ClusterEnv: Send + Sync {
    fn name(&self) -> &'static str;

    /// Python's `env.__name__`, used only in source-compatible diagnostics.
    fn source_class_name(&self) -> &'static str {
        self.name()
    }

    fn opt_in_only_method(&self) -> bool {
        false
    }

    fn is_env_present(&self, context: &dyn ClusterContext) -> bool;

    fn get_coordinator_address(
        &self,
        context: &dyn ClusterContext,
        timeout_secs: Option<BigInt>,
        override_coordinator_port: Option<&str>,
    ) -> Result<String, ClusterError>;

    fn get_process_count(&self, context: &dyn ClusterContext) -> Result<BigInt, ClusterError>;

    fn get_process_id(&self, context: &dyn ClusterContext) -> Result<BigInt, ClusterError>;

    fn get_local_process_id(
        &self,
        context: &dyn ClusterContext,
    ) -> Result<Option<BigInt>, ClusterError>;
}

/// Ordered registry equivalent to Python's `_cluster_types`.
#[derive(Default)]
pub struct ClusterRegistry {
    providers: Vec<Arc<dyn ClusterEnv>>,
}

pub type DistributedParams = (
    Option<String>,
    Option<BigInt>,
    Option<BigInt>,
    Option<Vec<BigInt>>,
);

impl ClusterRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register<E: ClusterEnv + 'static>(&mut self, provider: E) {
        self.providers.push(Arc::new(provider));
    }

    pub fn providers(&self) -> &[Arc<dyn ClusterEnv>] {
        &self.providers
    }

    pub fn provider_names(&self) -> Vec<&'static str> {
        self.providers
            .iter()
            .map(|provider| provider.name())
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn auto_detect_unset_distributed_params(
        &self,
        context: &dyn ClusterContext,
        coordinator_address: Option<String>,
        num_processes: Option<BigInt>,
        process_id: Option<BigInt>,
        local_device_ids: Option<Vec<BigInt>>,
        cluster_detection_method: Option<&str>,
        initialization_timeout: Option<BigInt>,
    ) -> Result<DistributedParams, ClusterError> {
        let provider = if let Some(method) = cluster_detection_method {
            let Some(provider) = self
                .providers
                .iter()
                .find(|provider| provider.name() == method)
                .cloned()
            else {
                log_error(format!(
                    "Automatic Distributed initialization can not proceed: {method} is not supported."
                ));
                return Ok((
                    coordinator_address,
                    num_processes,
                    process_id,
                    local_device_ids,
                ));
            };
            // Preserve Python's selected-method quirk: a found provider is
            // retained after a false presence check, so getters may still run.
            if !provider.is_env_present(context) {
                log_error(format!(
                    "Automatic Distributed initialization can not proceed: {method} is supported but not functional in this environment."
                ));
            }
            Some(provider)
        } else {
            self.providers
                .iter()
                .find(|provider| !provider.opt_in_only_method() && provider.is_env_present(context))
                .cloned()
        };

        let Some(provider) = provider else {
            log_debug(format!(
                "Could not find a known environment for initializing distributed JAX. Known environments: {}",
                self.providers
                    .iter()
                    .map(|provider| provider.source_class_name())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
            return Ok((
                coordinator_address,
                num_processes,
                process_id,
                local_device_ids,
            ));
        };

        log_debug(format!(
            "Initializing distributed JAX environment via {}",
            provider.source_class_name()
        ));
        let coordinator_address = if coordinator_address.is_none() {
            let override_port = context.env("JAX_COORDINATOR_PORT");
            Some(provider.get_coordinator_address(
                context,
                initialization_timeout,
                override_port.as_deref(),
            )?)
        } else {
            coordinator_address
        };
        let num_processes = if num_processes.is_none() {
            Some(provider.get_process_count(context)?)
        } else {
            num_processes
        };
        let process_id = if process_id.is_none() {
            Some(provider.get_process_id(context)?)
        } else {
            process_id
        };
        let local_device_ids =
            if local_device_ids.is_none() && context.cloud_tpu_status() == CloudTpuStatus::Absent {
                provider
                    .get_local_process_id(context)?
                    .map(|process_id| vec![process_id])
            } else {
                local_device_ids
            };

        Ok((
            coordinator_address,
            num_processes,
            process_id,
            local_device_ids,
        ))
    }
}

/// Build the currently translated portion of the source-ordered registry.
/// Unsupported source families are represented explicitly and never report a
/// successful environment presence.
pub fn default_cluster_registry() -> ClusterRegistry {
    let mut registry = ClusterRegistry::new();
    registry.register(crate::_src::clusters::ompi_cluster::OmpiCluster);
    registry.register(crate::_src::clusters::slurm_cluster::SlurmCluster);
    registry.register(crate::_src::clusters::mpi4py_cluster::Mpi4pyCluster);
    registry.register(UnsupportedClusterEnv {
        name: "tpu",
        source_class_name: "BaseTpuCluster",
    });
    registry.register(crate::_src::clusters::cloud_tpu_cluster::GceTpuCluster);
    registry.register(crate::_src::clusters::cloud_tpu_cluster::GkeTpuCluster);
    registry.register(crate::_src::clusters::k8s_cluster::K8sCluster);
    registry
}

#[derive(Clone, Copy, Debug)]
struct UnsupportedClusterEnv {
    name: &'static str,
    source_class_name: &'static str,
}

impl ClusterEnv for UnsupportedClusterEnv {
    fn name(&self) -> &'static str {
        self.name
    }

    fn source_class_name(&self) -> &'static str {
        self.source_class_name
    }

    fn is_env_present(&self, _context: &dyn ClusterContext) -> bool {
        false
    }

    fn get_coordinator_address(
        &self,
        _context: &dyn ClusterContext,
        _timeout_secs: Option<BigInt>,
        _override_coordinator_port: Option<&str>,
    ) -> Result<String, ClusterError> {
        Err(ClusterError::UnsupportedProvider { name: self.name })
    }

    fn get_process_count(&self, _context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        Err(ClusterError::UnsupportedProvider { name: self.name })
    }

    fn get_process_id(&self, _context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        Err(ClusterError::UnsupportedProvider { name: self.name })
    }

    fn get_local_process_id(
        &self,
        _context: &dyn ClusterContext,
    ) -> Result<Option<BigInt>, ClusterError> {
        Err(ClusterError::UnsupportedProvider { name: self.name })
    }
}

fn log_error(message: String) {
    let _ = logging_config::emit_log("jax._src.clusters.cluster", LogLevel::Error, 0, &message);
}

fn log_debug(message: String) {
    let _ = logging_config::emit_log("jax._src.clusters.cluster", LogLevel::Debug, 0, &message);
}
