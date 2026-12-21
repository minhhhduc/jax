//! Frontend contract for jax/_src/clusters/k8s_cluster.py.

use std::collections::BTreeMap;
use std::time::Duration;

use num_bigint::BigInt;

use super::cluster::{ClusterContext, ClusterEnv, ClusterError};

pub const COORDINATOR_PORT: &str = "55527";

/// Preserve the source `override_coordinator_port or _coordinator_port`
/// defaulting rule.
pub fn normalize_coordinator_port(override_port: Option<&str>) -> &str {
    override_port
        .filter(|port| !port.is_empty())
        .unwrap_or(COORDINATOR_PORT)
}

/// Source `get_coordinator_address` only bootstraps Kubernetes Jobs/JobSets.
pub fn validate_controller_kind(kind: &str) -> Result<(), ClusterError> {
    if kind != "Job" {
        return Err(ClusterError::RuntimeError {
            message: "In K8s, cluster automatic bootstrap only supports Job/JobSet.".to_owned(),
        });
    }
    Ok(())
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct K8sOwnerReference {
    pub kind: String,
    pub name: String,
    pub controller: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct K8sPod {
    pub name: String,
    pub labels: BTreeMap<String, String>,
    pub subdomain: Option<String>,
    pub owner_references: Vec<K8sOwnerReference>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct K8sJob {
    pub name: String,
    pub labels: BTreeMap<String, String>,
    pub parallelism: BigInt,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct K8sService {
    pub name: String,
    pub cluster_ip: Option<String>,
    pub selector: BTreeMap<String, String>,
}

/// Native/client seam for Kubernetes discovery. No Kubernetes crate or Python
/// runtime is required by the JAX frontend.
pub trait K8sApiProvider: Send + Sync {
    fn namespace(&self) -> Result<String, ClusterError>;
    fn current_pod(&self, namespace: &str) -> Result<K8sPod, ClusterError>;
    fn job(&self, namespace: &str, name: &str) -> Result<K8sJob, ClusterError>;
    fn services(&self, namespace: &str) -> Result<Vec<K8sService>, ClusterError>;

    fn wait_for_host(&self, _hostname: &str, _timeout_secs: &BigInt) -> Result<(), ClusterError> {
        Ok(())
    }
}

/// Retry a fallible provider call with the source's initial-delay plus waits.
pub fn retry<T, E, F>(mut func: F, initial_delay: Duration, waits: &[Duration]) -> Result<T, E>
where
    F: FnMut() -> Result<T, E>,
{
    for (attempt, delay) in std::iter::once(initial_delay)
        .chain(waits.iter().copied())
        .enumerate()
    {
        std::thread::sleep(delay);
        match func() {
            Ok(value) => return Ok(value),
            Err(error) if attempt == waits.len() => return Err(error),
            Err(_) => {}
        }
    }
    unreachable!("retry always executes its initial attempt")
}

#[derive(Clone, Copy, Debug, Default)]
pub struct K8sCluster;

impl K8sCluster {
    fn provider<'a>(
        context: &'a dyn ClusterContext,
    ) -> Result<&'a dyn K8sApiProvider, ClusterError> {
        context
            .k8s_api_provider()
            .ok_or(ClusterError::RuntimeError {
                message:
                    "Kubernetes environment detected, but no Kubernetes API adapter is configured."
                        .to_owned(),
            })
    }

    fn resources(
        context: &dyn ClusterContext,
    ) -> Result<(&dyn K8sApiProvider, K8sPod, K8sJob, K8sOwnerReference), ClusterError> {
        let provider = Self::provider(context)?;
        let namespace = provider.namespace()?;
        let pod = provider.current_pod(&namespace)?;
        let controller = pod
            .owner_references
            .iter()
            .find(|owner| owner.controller)
            .cloned()
            .ok_or_else(|| ClusterError::RuntimeError {
                message: format!(
                    "Cannot automatically initialize distributed workload: pod {} does not have a controller.",
                    pod.name
                ),
            })?;
        let job_name = pod
            .labels
            .get("job-name")
            .ok_or_else(|| ClusterError::RuntimeError {
                message: format!("pod {} does not have a job-name label", pod.name),
            })?;
        let job = provider.job(&namespace, job_name)?;
        Ok((provider, pod, job, controller))
    }

    pub fn get_coordinator_address(
        context: &dyn ClusterContext,
        timeout_secs: Option<BigInt>,
        override_coordinator_port: Option<&str>,
    ) -> Result<String, ClusterError> {
        let (provider, pod, job, controller) = Self::resources(context)?;
        validate_controller_kind(&controller.kind)?;

        let hostname = if let Some(jobset) = job.labels.get("jobset.sigs.k8s.io/jobset-name") {
            format!("{}-0.{jobset}", job.name)
        } else {
            let Some(subdomain) = pod.subdomain.as_deref() else {
                let namespace = provider.namespace()?;
                let service = provider.services(&namespace)?.into_iter().find(|service| {
                    service.cluster_ip.as_deref() == Some("None")
                        && service
                            .selector
                            .iter()
                            .all(|(key, value)| pod.labels.get(key) == Some(value))
                });
                let mut message =
                    "Pods within a job need a headless service in order to communicate with each other. "
                        .to_owned();
                if let Some(service) = service {
                    message.push_str(&format!(
                        "A headless service '{}' is found that targets this job, but it is not specified as the job subdomain. Please add the service as the job subdomain.",
                        service.name
                    ));
                } else {
                    message.push_str(
                        "To fix, add a headless service with clusterIP None and set its name as the job subdomain.",
                    );
                }
                return Err(ClusterError::RuntimeError { message });
            };
            format!("{}-0.{subdomain}", job.name)
        };

        if let Some(timeout_secs) = timeout_secs
            .as_ref()
            .filter(|value| **value != BigInt::from(0))
        {
            provider.wait_for_host(&hostname, timeout_secs)?;
        }
        Ok(format!(
            "{hostname}:{}",
            normalize_coordinator_port(override_coordinator_port)
        ))
    }

    pub fn get_process_count(context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        Ok(Self::resources(context)?.2.parallelism)
    }

    pub fn get_process_id(context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        let value = context
            .env("JOB_COMPLETION_INDEX")
            .ok_or_else(|| ClusterError::RuntimeError {
                message: "To enable automatic bootstrap in a K8s cluster, jobs must be indexed by setting completionMode: \"Indexed\"."
                    .to_owned(),
            })?;
        value
            .parse::<BigInt>()
            .map_err(|_| ClusterError::InvalidInteger {
                variable: "JOB_COMPLETION_INDEX",
                value,
            })
    }
}

impl ClusterEnv for K8sCluster {
    fn name(&self) -> &'static str {
        ""
    }

    fn source_class_name(&self) -> &'static str {
        "K8sCluster"
    }

    fn is_env_present(&self, context: &dyn ClusterContext) -> bool {
        is_env_present() && context.k8s_api_provider().is_some()
    }

    fn get_coordinator_address(
        &self,
        context: &dyn ClusterContext,
        timeout_secs: Option<BigInt>,
        override_coordinator_port: Option<&str>,
    ) -> Result<String, ClusterError> {
        Self::get_coordinator_address(context, timeout_secs, override_coordinator_port)
    }

    fn get_process_count(&self, context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        Self::get_process_count(context)
    }

    fn get_process_id(&self, context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        Self::get_process_id(context)
    }

    fn get_local_process_id(
        &self,
        _context: &dyn ClusterContext,
    ) -> Result<Option<BigInt>, ClusterError> {
        Ok(None)
    }
}

/// Return whether the Kubernetes service environment is present.
pub fn is_env_present() -> bool {
    std::env::var_os("KUBERNETES_SERVICE_HOST").is_some()
}

pub fn coordinator_port() -> u16 {
    COORDINATOR_PORT.parse().expect("constant coordinator port")
}
