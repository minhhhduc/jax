//! Bridge between JAX's internal runtime layer and `jaxlib`'s PJRT C API
//! bindings (upstream `jax/_src/xla_bridge.py`).
//!
//! This module does not fabricate a fallback backend: loading a backend
//! requires a real PJRT plugin shared library path (explicitly supplied or via
//! `JAX_PJRT_PLUGIN_PATH`). Loaded plugins are pinned for the process lifetime
//! via [`PjrtApiLoader::pin_for_process`] to avoid unsafe static C++
//! destructor teardown during dynamic unload.

use std::fmt;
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
}

impl fmt::Display for XlaBridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Loader(err) => write!(f, "xla_bridge loader error: {err}"),
            Self::PluginInit(err) => write!(f, "xla_bridge plugin initialization error: {err}"),
            Self::Client(err) => write!(f, "xla_bridge client error: {err}"),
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

/// Return the canonical platform name reported by `client`.
pub fn default_backend(client: &PjrtClient) -> Result<String, XlaBridgeError> {
    Ok(client.platform()?)
}
