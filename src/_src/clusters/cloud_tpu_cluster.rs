//! Front-end contract for `jax/_src/clusters/cloud_tpu_cluster.py`.
//!
//! Metadata HTTP, DNS, and TPU runtime access stay behind `TpuMetadataProvider`;
//! this module only validates and combines the values consumed by JAX.

use num_bigint::BigInt;

use super::cluster::{ClusterContext, ClusterEnv, ClusterError};
use crate::_src::cloud_tpu_init::running_in_cloud_tpu_vm;

pub const COORDINATOR_PORT: &str = "8482";
pub const METADATA_SUCCESS: u16 = 200;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TpuMetadata {
    pub text: String,
    pub status: u16,
}

/// Provider boundary for requests made by the source implementation.
pub trait TpuMetadataProvider: Send + Sync {
    fn get_metadata(&self, key: &str) -> Result<TpuMetadata, ClusterError>;

    fn read_file(&self, _path: &str) -> Result<Option<String>, ClusterError> {
        Ok(None)
    }

    fn wait_for_host(
        &self,
        _host: &str,
        _timeout_secs: Option<BigInt>,
    ) -> Result<(), ClusterError> {
        Ok(())
    }
}

/// Read a named value from the source `tpu-env` metadata payload.
pub fn get_tpu_env_value_from_metadata(
    context: &dyn ClusterContext,
    key: &str,
) -> Result<Option<String>, ClusterError> {
    let payload = context
        .tpu_metadata_provider()
        .ok_or_else(|| ClusterError::RuntimeError {
            message: "Cloud TPU metadata provider is not installed".to_owned(),
        })?
        .get_metadata("tpu-env")?
        .text;
    Ok(payload.lines().find_map(|line| {
        let (row_key, value) = line.split_once(':')?;
        (row_key.trim() == key).then(|| value.trim().trim_matches('\'').to_owned())
    }))
}

/// Prefer the process environment, then use the source TPU metadata fallback.
pub fn get_tpu_env_value(
    context: &dyn ClusterContext,
    key: &str,
) -> Result<Option<String>, ClusterError> {
    context.env(key).map_or_else(
        || get_tpu_env_value_from_metadata(context, key),
        |value| Ok(Some(value)),
    )
}

/// Return whether the source Cloud TPU worker environment is present.
pub fn is_env_present() -> bool {
    std::env::var_os("TPU_WORKER_HOSTNAMES").is_some() || std::env::var_os("TPU_NAME").is_some()
}

/// Return the optional Cloud TPU worker ID parsed from `TPU_WORKER_ID`.
pub fn process_id() -> Option<usize> {
    std::env::var("TPU_WORKER_ID")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
}

/// Abstract source provider. Concrete GCE and GKE providers supply the worker
/// list and process id; the base class itself is never an environment match.
#[derive(Clone, Copy, Debug, Default)]
pub struct BaseTpuCluster;

impl BaseTpuCluster {
    pub const NAME: &'static str = "tpu";
}

impl ClusterEnv for BaseTpuCluster {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn source_class_name(&self) -> &'static str {
        "BaseTpuCluster"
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
        Err(ClusterError::UnsupportedProvider { name: Self::NAME })
    }

    fn get_process_count(&self, _context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        Err(ClusterError::UnsupportedProvider { name: Self::NAME })
    }

    fn get_process_id(&self, _context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        Err(ClusterError::UnsupportedProvider { name: Self::NAME })
    }

    fn get_local_process_id(
        &self,
        _context: &dyn ClusterContext,
    ) -> Result<Option<BigInt>, ClusterError> {
        Err(ClusterError::UnsupportedProvider { name: Self::NAME })
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct GceTpuCluster;

impl GceTpuCluster {
    pub const NAME: &'static str = "gcetpu";

    fn running_in_cloud_tpu_vm(context: &dyn ClusterContext) -> bool {
        context.env("JAX_RUNNING_IN_CLOUD_TPU_VM").as_deref() == Some("1")
            || running_in_cloud_tpu_vm()
    }

    fn metadata(context: &dyn ClusterContext, key: &str) -> Result<TpuMetadata, ClusterError> {
        context
            .tpu_metadata_provider()
            .ok_or_else(|| ClusterError::RuntimeError {
                message: "Cloud TPU metadata provider is not installed".to_owned(),
            })?
            .get_metadata(key)
    }

    fn worker_list(context: &dyn ClusterContext) -> Result<Vec<String>, ClusterError> {
        let text = Self::metadata(context, "worker-network-endpoints")?.text;
        text.split(',')
            .map(|worker| {
                let parts: Vec<_> = worker.split(':').collect();
                match parts.as_slice() {
                    [hostname] if !hostname.is_empty() => Ok((*hostname).to_owned()),
                    [_, _, address] if !address.is_empty() => Ok((*address).to_owned()),
                    _ => Err(ClusterError::RuntimeError {
                        message: format!("unsupported worker-network-endpoints format: {worker}"),
                    }),
                }
            })
            .collect()
    }

    fn process_id_in_slice(context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        parse_integer(
            Self::metadata(context, "agent-worker-number")?.text,
            "agent-worker-number",
        )
    }

    fn num_slices(context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        parse_optional_integer(
            get_tpu_env_value(context, "MEGASCALE_NUM_SLICES")?,
            "MEGASCALE_NUM_SLICES",
            1,
        )
    }

    fn slice_id(context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        parse_optional_integer(
            get_tpu_env_value(context, "MEGASCALE_SLICE_ID")?,
            "MEGASCALE_SLICE_ID",
            0,
        )
    }
}

impl ClusterEnv for GceTpuCluster {
    fn name(&self) -> &'static str {
        Self::NAME
    }
    fn source_class_name(&self) -> &'static str {
        "GceTpuCluster"
    }

    fn is_env_present(&self, context: &dyn ClusterContext) -> bool {
        if !Self::running_in_cloud_tpu_vm(context) || context.env("TPU_SKIP_MDS_QUERY").is_some() {
            return false;
        }
        Self::metadata(context, "agent-worker-number")
            .map(|response| response.status == METADATA_SUCCESS)
            .unwrap_or(false)
    }

    fn get_coordinator_address(
        &self,
        context: &dyn ClusterContext,
        timeout_secs: Option<BigInt>,
        override_coordinator_port: Option<&str>,
    ) -> Result<String, ClusterError> {
        let host = match get_tpu_env_value(context, "MEGASCALE_COORDINATOR_ADDRESS")? {
            Some(host) => host,
            None => Self::worker_list(context)?
                .into_iter()
                .next()
                .ok_or_else(|| ClusterError::RuntimeError {
                    message: "Cloud TPU worker list is empty".to_owned(),
                })?,
        }
        .split(':')
        .next()
        .unwrap_or_default()
        .to_owned();
        if let Some(provider) = context.tpu_metadata_provider() {
            provider.wait_for_host(&host, timeout_secs)?;
        }
        Ok(format!(
            "{host}:{}",
            override_coordinator_port.unwrap_or(COORDINATOR_PORT)
        ))
    }

    fn get_process_count(&self, context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        Ok(BigInt::from(Self::worker_list(context)?.len()) * Self::num_slices(context)?)
    }

    fn get_process_id(&self, context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        Ok(Self::process_id_in_slice(context)?
            + Self::slice_id(context)? * BigInt::from(Self::worker_list(context)?.len()))
    }

    fn get_local_process_id(
        &self,
        _context: &dyn ClusterContext,
    ) -> Result<Option<BigInt>, ClusterError> {
        Ok(None)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct GkeTpuCluster;

impl GkeTpuCluster {
    pub const NAME: &'static str = "gketpu";

    fn running_in_cloud_tpu_vm(context: &dyn ClusterContext) -> bool {
        context.env("JAX_RUNNING_IN_CLOUD_TPU_VM").as_deref() == Some("1")
            || running_in_cloud_tpu_vm()
    }

    fn worker_hostnames(context: &dyn ClusterContext) -> Result<Option<String>, ClusterError> {
        if let Some(path) = context
            .env("TPU_PROCESS_ADDRESSES_PATH")
            .filter(|path| !path.is_empty())
        {
            let contents = context
                .tpu_metadata_provider()
                .ok_or_else(|| ClusterError::RuntimeError {
                    message: format!(
                        "Failed to read TPU process addresses file {path}: no file provider"
                    ),
                })?
                .read_file(&path)?
                .ok_or_else(|| ClusterError::RuntimeError {
                    message: format!("Failed to read TPU process addresses file {path}"),
                })?;
            let contents = contents.trim().to_owned();
            if contents.is_empty() {
                return Err(ClusterError::RuntimeError {
                    message: format!("TPU process addresses file is empty: {path}"),
                });
            }
            return Ok(Some(contents));
        }
        Ok(context
            .env("TPU_PROCESS_ADDRESSES")
            .or_else(|| context.env("TPU_WORKER_HOSTNAMES")))
    }

    fn worker_list(context: &dyn ClusterContext) -> Result<Vec<String>, ClusterError> {
        Self::worker_hostnames(context)?
            .map(|value| value.split(',').map(str::to_owned).collect())
            .ok_or_else(|| ClusterError::RuntimeError {
                message: "TPU worker hostnames are not set".to_owned(),
            })
    }

    fn num_slices(context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        parse_optional_integer(
            get_tpu_env_value(context, "MEGASCALE_NUM_SLICES")?,
            "MEGASCALE_NUM_SLICES",
            1,
        )
    }

    fn slice_id(context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        parse_optional_integer(
            get_tpu_env_value(context, "MEGASCALE_SLICE_ID")?,
            "MEGASCALE_SLICE_ID",
            0,
        )
    }
}

impl ClusterEnv for GkeTpuCluster {
    fn name(&self) -> &'static str {
        Self::NAME
    }
    fn source_class_name(&self) -> &'static str {
        "GkeTpuCluster"
    }

    fn is_env_present(&self, context: &dyn ClusterContext) -> bool {
        Self::running_in_cloud_tpu_vm(context)
            && Self::worker_hostnames(context).ok().flatten().is_some()
    }

    fn get_coordinator_address(
        &self,
        context: &dyn ClusterContext,
        timeout_secs: Option<BigInt>,
        override_coordinator_port: Option<&str>,
    ) -> Result<String, ClusterError> {
        let host = match get_tpu_env_value(context, "MEGASCALE_COORDINATOR_ADDRESS")? {
            Some(host) => host,
            None => Self::worker_list(context)?
                .into_iter()
                .next()
                .ok_or_else(|| ClusterError::RuntimeError {
                    message: "Cloud TPU worker list is empty".to_owned(),
                })?,
        }
        .split(':')
        .next()
        .unwrap_or_default()
        .to_owned();
        if let Some(provider) = context.tpu_metadata_provider() {
            provider.wait_for_host(&host, timeout_secs)?;
        }
        Ok(format!(
            "{host}:{}",
            override_coordinator_port.unwrap_or(COORDINATOR_PORT)
        ))
    }

    fn get_process_count(&self, context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        Ok(BigInt::from(Self::worker_list(context)?.len()) * Self::num_slices(context)?)
    }

    fn get_process_id(&self, context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        let process_id = parse_required_integer(context.env("TPU_WORKER_ID"), "TPU_WORKER_ID")?;
        Ok(process_id + Self::slice_id(context)? * BigInt::from(Self::worker_list(context)?.len()))
    }

    fn get_local_process_id(
        &self,
        _context: &dyn ClusterContext,
    ) -> Result<Option<BigInt>, ClusterError> {
        Ok(None)
    }
}

fn parse_optional_integer(
    value: Option<String>,
    variable: &'static str,
    default: u8,
) -> Result<BigInt, ClusterError> {
    value.map_or(Ok(BigInt::from(default)), |value| {
        parse_integer(value, variable)
    })
}

fn parse_required_integer(
    value: Option<String>,
    variable: &'static str,
) -> Result<BigInt, ClusterError> {
    value
        .ok_or(ClusterError::MissingEnvironment { variable })
        .and_then(|value| parse_integer(value, variable))
}

fn parse_integer(value: String, variable: &'static str) -> Result<BigInt, ClusterError> {
    value
        .trim()
        .parse::<BigInt>()
        .map_err(|_| ClusterError::InvalidInteger { variable, value })
}
