//! Bridge between JAX's internal runtime layer and `jaxlib`'s PJRT C API
//! bindings (upstream `jax/_src/xla_bridge.py`).
//!
//! This module does not fabricate a fallback backend: loading a backend
//! requires a real PJRT plugin shared library path (explicitly supplied or via
//! `JAX_PJRT_PLUGIN_PATH`). Loaded plugins are pinned for the process lifetime
//! via [`PjrtApiLoader::pin_for_process`] to avoid unsafe static C++
//! destructor teardown during dynamic unload.

use std::fmt;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use jaxlib::pjrt_client::{PjrtClient, PjrtClientError, PjrtDevice, create_pjrt_client};
use jaxlib::pjrt_loader::{PjrtApiLoader, PjrtLoaderError};
use jaxlib::pjrt_plugin::{PjrtNamedValueInput, PjrtPluginInitializeError, initialize_pjrt_plugin};

/// Environment variable naming a real PJRT plugin library path (`.so`/`.dll`/`.dylib`).
pub const PJRT_PLUGIN_PATH_ENV: &str = "JAX_PJRT_PLUGIN_PATH";

/// Errors raised while loading, initializing, or querying a PJRT backend.
#[derive(Debug)]
pub enum XlaBridgeError {
    Loader(PjrtLoaderError),
    PluginInit(PjrtPluginInitializeError),
    Client(PjrtClientError),
    InvalidGpuTopology(String),
    InvalidBackend {
        platform: String,
        available: Vec<String>,
    },
    InvalidProcessIndex(i32),
}

impl fmt::Display for XlaBridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Loader(err) => write!(f, "xla_bridge loader error: {err}"),
            Self::PluginInit(err) => write!(f, "xla_bridge plugin initialization error: {err}"),
            Self::Client(err) => write!(f, "xla_bridge client error: {err}"),
            Self::InvalidGpuTopology(_topology) => write!(
                f,
                "Mock topology must be of the form \"<number-of-slices> x <number-of-hosts-per-slice> x <number-of-devices-per-host>\""
            ),
            Self::InvalidBackend {
                platform,
                available,
            } => write!(
                f,
                "Unknown backend: '{platform}' requested, but no platforms that are instances of {platform} are present. Platforms present are: {}",
                available.join(",")
            ),
            Self::InvalidProcessIndex(index) => {
                write!(f, "Unknown process_index {index}")
            }
        }
    }
}

impl std::error::Error for XlaBridgeError {}

impl From<PjrtLoaderError> for XlaBridgeError {
    fn from(err: PjrtLoaderError) -> Self {
        Self::Loader(err)
    }
}

impl From<PjrtPluginInitializeError> for XlaBridgeError {
    fn from(err: PjrtPluginInitializeError) -> Self {
        Self::PluginInit(err)
    }
}

impl From<PjrtClientError> for XlaBridgeError {
    fn from(err: PjrtClientError) -> Self {
        Self::Client(err)
    }
}

const PLATFORM_ALIASES: [(&str, &str); 3] =
    [("cuda", "gpu"), ("rocm", "gpu"), ("oneapi", "gpu")];

/// Parse the source mock GPU topology and return its slice/host count.
pub fn get_num_nodes_from_gpu_topology(topology: &str) -> Result<usize, XlaBridgeError> {
    let mut parts = topology.splitn(3, 'x');
    let Some(slices) = parts
        .next()
        .and_then(|value| value.trim().parse::<usize>().ok())
    else {
        return Err(XlaBridgeError::InvalidGpuTopology(topology.to_owned()));
    };
    let Some(hosts_per_slice) = parts
        .next()
        .and_then(|value| value.trim().parse::<usize>().ok())
    else {
        return Err(XlaBridgeError::InvalidGpuTopology(topology.to_owned()));
    };
    let Some(devices_per_host) = parts.next() else {
        return Err(XlaBridgeError::InvalidGpuTopology(topology.to_owned()));
    };
    if devices_per_host.trim().parse::<usize>().is_err() {
        return Err(XlaBridgeError::InvalidGpuTopology(topology.to_owned()));
    }
    slices
        .checked_mul(hosts_per_slice)
        .ok_or_else(|| XlaBridgeError::InvalidGpuTopology(topology.to_owned()))
}

/// Return the source platform alias expansion, preserving registration order.
pub fn expand_platform_alias(platform: &str) -> Vec<String> {
    let expanded = PLATFORM_ALIASES
        .iter()
        .filter(|(_, alias)| *alias == platform)
        .map(|(concrete, _)| (*concrete).to_owned())
        .collect::<Vec<_>>();
    if expanded.is_empty() {
        vec![platform.to_owned()]
    } else {
        expanded
    }
}

/// Return the known platform set for the registered backend names.
pub fn known_platforms(registered: &[String]) -> BTreeSet<String> {
    let mut platforms = BTreeSet::from([
        "cpu".to_owned(),
        "tpu".to_owned(),
        "proxy".to_owned(),
    ]);
    platforms.extend(registered.iter().cloned());
    for (platform, alias) in PLATFORM_ALIASES {
        platforms.insert(platform.to_owned());
        platforms.insert(alias.to_owned());
    }
    platforms
}

pub fn is_known_platform(platform: &str, registered: &[String]) -> bool {
    known_platforms(registered).contains(platform)
}

/// Resolve a source platform alias against currently available backends.
pub fn canonicalize_platform(
    platform: &str,
    available: &[String],
) -> Result<String, XlaBridgeError> {
    let candidates = expand_platform_alias(platform);
    if candidates.len() == 1 && candidates[0] == platform {
        return Ok(platform.to_owned());
    }
    available
        .iter()
        .find(|candidate| candidates.iter().any(|value| value == *candidate))
        .cloned()
        .ok_or_else(|| XlaBridgeError::InvalidBackend {
            platform: platform.to_owned(),
            available: available.to_vec(),
        })
}

/// Owned handle keeping the PJRT API loader and its initialized client paired.
///
/// The loader is pinned for the process lifetime on creation so dropping this
/// handle destroys the client cleanly without unloading the underlying plugin.
pub struct PjrtBackend {
    pub loader: PjrtApiLoader,
    pub client: PjrtClient,
}

impl PjrtBackend {
    /// Load, pin, initialize, and instantiate a PJRT client from `path`.
    ///
    /// # Safety
    ///
    /// `path` must refer to a trusted PJRT C API plugin shared library whose
    /// exported `GetPjrtApi` table matches the compiled header ABI.
    pub unsafe fn load(path: impl AsRef<Path>) -> Result<Self, XlaBridgeError> {
        let (loader, client) = unsafe { load_pjrt_backend(path, &[])? };
        Ok(Self { loader, client })
    }

    /// Return the backend platform name reported by the client (e.g. `"cpu"`).
    pub fn platform(&self) -> Result<String, XlaBridgeError> {
        Ok(self.client.platform()?)
    }

    /// Return all devices known to this client.
    pub fn devices(&self) -> Result<Vec<PjrtDevice>, XlaBridgeError> {
        Ok(self.client.devices()?)
    }

    /// Return all addressable (local) devices for this process.
    pub fn local_devices(&self) -> Result<Vec<PjrtDevice>, XlaBridgeError> {
        Ok(self.client.addressable_devices()?)
    }

    /// Return total device count for this client.
    pub fn device_count(&self) -> Result<usize, XlaBridgeError> {
        Ok(self.client.devices()?.len())
    }

    /// Return addressable (local) device count for this process.
    pub fn local_device_count(&self) -> Result<usize, XlaBridgeError> {
        Ok(self.client.addressable_devices()?.len())
    }

    /// Return this client's process index.
    pub fn process_index(&self) -> Result<i32, XlaBridgeError> {
        Ok(self.client.process_index()?)
    }

    /// Return the number of process indices represented by this backend.
    pub fn process_count(&self) -> Result<usize, XlaBridgeError> {
        process_count(&self.client)
    }

    /// Return all process indices represented by this backend.
    pub fn process_indices(&self) -> Result<Vec<i32>, XlaBridgeError> {
        process_indices(&self.client)
    }

    /// Return devices addressable by `process_index`, defaulting to this host.
    pub fn local_devices_for_process(
        &self,
        process_index: Option<i32>,
    ) -> Result<Vec<PjrtDevice>, XlaBridgeError> {
        local_devices_for_process(&self.client, process_index)
    }

    /// PJRT backends are always backed by the PJRT C API in this port.
    pub const fn using_pjrt_c_api(&self) -> bool {
        true
    }
}

/// Read the optional PJRT plugin path from `JAX_PJRT_PLUGIN_PATH`.
pub fn default_backend_plugin_path() -> Option<PathBuf> {
    std::env::var_os(PJRT_PLUGIN_PATH_ENV)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// Load a PJRT plugin library, pin it for the process lifetime, initialize it,
/// and create a client with the supplied named options.
///
/// # Safety
///
/// `path` must refer to a trusted PJRT C API plugin shared library whose
/// exported `GetPjrtApi` table matches the compiled header ABI.
pub unsafe fn load_pjrt_backend(
    path: impl AsRef<Path>,
    options: &[PjrtNamedValueInput],
) -> Result<(PjrtApiLoader, PjrtClient), XlaBridgeError> {
    let loader = unsafe { PjrtApiLoader::load(path)? };
    loader.pin_for_process();
    let api = loader.api()?;
    unsafe { initialize_pjrt_plugin(&api)? };
    let client = unsafe { create_pjrt_client(&api, options, None)? };
    Ok((loader, client))
}

/// Return all devices known to `client`.
pub fn devices(client: &PjrtClient) -> Result<Vec<PjrtDevice>, XlaBridgeError> {
    Ok(client.devices()?)
}

/// Return all addressable (local) devices known to `client`.
pub fn local_devices(client: &PjrtClient) -> Result<Vec<PjrtDevice>, XlaBridgeError> {
    Ok(client.addressable_devices()?)
}

/// Return the total number of devices known to `client`.
pub fn device_count(client: &PjrtClient) -> Result<usize, XlaBridgeError> {
    Ok(client.devices()?.len())
}

/// Return the number of addressable (local) devices known to `client`.
pub fn local_device_count(client: &PjrtClient) -> Result<usize, XlaBridgeError> {
    Ok(client.addressable_devices()?.len())
}

/// Return the process index reported by `client`.
pub fn process_index(client: &PjrtClient) -> Result<i32, XlaBridgeError> {
    Ok(client.process_index()?)
}

/// Return the number of process indices represented by `client`.
pub fn process_count(client: &PjrtClient) -> Result<usize, XlaBridgeError> {
    let mut maximum = None;
    for device in client.devices()? {
        let index = device.process_index()?;
        if index < 0 {
            return Err(XlaBridgeError::InvalidProcessIndex(index));
        }
        maximum = Some(maximum.map_or(index, |current: i32| current.max(index)));
    }
    Ok(maximum.map_or(1, |index| index as usize + 1))
}

/// Return the process indices represented by `client` in ascending order.
pub fn process_indices(client: &PjrtClient) -> Result<Vec<i32>, XlaBridgeError> {
    Ok((0..process_count(client)? as i32).collect())
}

/// Return devices local to the requested process, preserving client order.
pub fn local_devices_for_process(
    client: &PjrtClient,
    requested_process_index: Option<i32>,
) -> Result<Vec<PjrtDevice>, XlaBridgeError> {
    let process_index = requested_process_index.unwrap_or(client.process_index()?);
    let process_count = process_count(client)?;
    if process_index < 0 || process_index as usize >= process_count {
        return Err(XlaBridgeError::InvalidProcessIndex(process_index));
    }
    let mut local_devices = Vec::new();
    for device in client.devices()? {
        if device.process_index()? == process_index {
            local_devices.push(device);
        }
    }
    Ok(local_devices)
}

/// All backends exposed by this module use PJRT C API handles.
pub const fn using_pjrt_c_api() -> bool {
    true
}

/// Return the canonical platform name reported by `client`.
pub fn default_backend(client: &PjrtClient) -> Result<String, XlaBridgeError> {
    Ok(client.platform()?)
}
