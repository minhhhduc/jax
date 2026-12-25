//! Bridge between JAX's internal runtime layer and `jaxlib`'s PJRT C API
//! bindings (upstream `jax/_src/xla_bridge.py`).
//!
//! This module does not fabricate a fallback backend: loading a backend
//! requires a real PJRT plugin shared library path (explicitly supplied or via
//! `JAX_PJRT_PLUGIN_PATH`). Loaded plugins are pinned for the process lifetime
//! via [`PjrtApiLoader::pin_for_process`] to avoid unsafe static C++
//! destructor teardown during dynamic unload.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use jaxlib::pjrt_client::{PjrtClient, PjrtClientError, PjrtDevice, create_pjrt_client};
use jaxlib::pjrt_loader::{PjrtApiLoader, PjrtLoaderError};
use jaxlib::pjrt_plugin::{
    PjrtNamedValueInput, PjrtNamedValueValue, PjrtPluginInitializeError, initialize_pjrt_plugin,
};
use serde_json::Value;

/// Environment variable naming a real PJRT plugin library path (`.so`/`.dll`/`.dylib`).
pub const PJRT_PLUGIN_PATH_ENV: &str = "JAX_PJRT_PLUGIN_PATH";

/// Environment variable containing comma-separated PJRT plugin name/path pairs.
pub const PJRT_NAMES_AND_LIBRARY_PATHS_ENV: &str = "PJRT_NAMES_AND_LIBRARY_PATHS";

/// Environment variable matching upstream `jax_num_cpu_devices` (`JAX_NUM_CPU_DEVICES`).
pub const JAX_NUM_CPU_DEVICES_ENV: &str = "JAX_NUM_CPU_DEVICES";

/// Upstream default for `jax_num_cpu_devices` (`-1` delegates to `XLA_FLAGS` and XLA defaults).
pub const DEFAULT_NUM_CPU_DEVICES: i64 = -1;

/// PJRT CPU client creation option name for the host CPU device count.
pub const CPU_DEVICE_COUNT_OPTION: &[u8] = b"cpu_device_count";

/// Errors raised while loading, initializing, or querying a PJRT backend.
#[derive(Debug)]
pub enum XlaBridgeError {
    Loader(PjrtLoaderError),
    PluginInit(PjrtPluginInitializeError),
    Client(PjrtClientError),
    InvalidGpuTopology(String),
    InvalidConfigValue {
        flag: &'static str,
        value: String,
    },
    InvalidBackend {
        platform: String,
        available: Vec<String>,
    },
    InvalidProcessIndex(i32),
    InvalidPluginConfig {
        path: PathBuf,
        message: String,
    },
    BackendAlreadyInitialized(String),
    BackendInitialization {
        platform: String,
        message: String,
    },
    NoDefaultBackend,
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
            Self::InvalidConfigValue { flag, value } => {
                write!(f, "Invalid value \"{value}\" for JAX flag {flag}")
            }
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
            Self::InvalidPluginConfig { path, message } => {
                write!(
                    f,
                    "PJRT plugin config error in {}: {message}",
                    path.display()
                )
            }
            Self::BackendAlreadyInitialized(platform) => {
                write!(f, "Backend {platform} already initialized")
            }
            Self::BackendInitialization { platform, message } => {
                write!(f, "Unable to initialize backend '{platform}': {message}")
            }
            Self::NoDefaultBackend => write!(f, "No backend is available"),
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

const PLATFORM_ALIASES: [(&str, &str); 3] = [("cuda", "gpu"), ("rocm", "gpu"), ("oneapi", "gpu")];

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
    let Some(_devices_per_host) = parts.next() else {
        return Err(XlaBridgeError::InvalidGpuTopology(topology.to_owned()));
    };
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
    let mut platforms = BTreeSet::from(["cpu".to_owned(), "tpu".to_owned(), "proxy".to_owned()]);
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
    candidates
        .iter()
        .find(|candidate| available.iter().any(|value| value == *candidate))
        .cloned()
        .ok_or_else(|| XlaBridgeError::InvalidBackend {
            platform: platform.to_owned(),
            available: available.to_vec(),
        })
}

/// Parsed PJRT plugin configuration from the source JSON contract.
#[derive(Clone, Debug)]
pub struct PjrtPluginConfig {
    pub library_path: PathBuf,
    pub create_options: Vec<PjrtNamedValueInput>,
}

fn plugin_config_error(path: &Path, message: impl Into<String>) -> XlaBridgeError {
    XlaBridgeError::InvalidPluginConfig {
        path: path.to_owned(),
        message: message.into(),
    }
}

fn value_to_pjrt_option(
    path: &Path,
    name: &str,
    value: &Value,
) -> Result<PjrtNamedValueInput, XlaBridgeError> {
    let converted = if let Some(value) = value.as_str() {
        PjrtNamedValueValue::String(value.as_bytes().to_vec())
    } else if let Some(value) = value.as_bool() {
        PjrtNamedValueValue::Bool(value)
    } else if let Some(number) = value.as_number() {
        if let Some(value) = number.as_i64() {
            PjrtNamedValueValue::Int64(value)
        } else if number.is_u64() {
            return Err(plugin_config_error(
                path,
                format!("create_options['{name}'] integer must fit in int64"),
            ));
        } else {
            let value = number.as_f64().ok_or_else(|| {
                plugin_config_error(
                    path,
                    format!("create_options['{name}'] has an unsupported JSON number"),
                )
            })?;
            let value = value as f32;
            if !value.is_finite() {
                return Err(plugin_config_error(
                    path,
                    format!("create_options['{name}'] float must fit in float32"),
                ));
            }
            PjrtNamedValueValue::Float(value)
        }
    } else if let Some(values) = value.as_array() {
        let mut integers = Vec::with_capacity(values.len());
        for item in values {
            let Some(item) = item.as_i64() else {
                return Err(plugin_config_error(
                    path,
                    format!(
                        "create_options['{name}'] must be a string, number, boolean, or list of integers"
                    ),
                ));
            };
            integers.push(item);
        }
        PjrtNamedValueValue::Int64List(integers)
    } else {
        return Err(plugin_config_error(
            path,
            format!("create_options['{name}'] has an unsupported JSON value"),
        ));
    };
    Ok(PjrtNamedValueInput::new(
        name.as_bytes().to_vec(),
        converted,
    ))
}

/// Parse a PJRT plugin configuration JSON document using the source's
/// `library_path` and `create_options` fields.
pub fn parse_pjrt_plugin_config(
    path: impl AsRef<Path>,
    json: &str,
) -> Result<PjrtPluginConfig, XlaBridgeError> {
    let path = path.as_ref();
    let value: Value =
        serde_json::from_str(json).map_err(|error| plugin_config_error(path, error.to_string()))?;
    let object = value.as_object().ok_or_else(|| {
        plugin_config_error(path, "PJRT plugin config must contain a JSON object")
    })?;
    let Some(library_path) = object.get("library_path").and_then(Value::as_str) else {
        return Err(plugin_config_error(
            path,
            "PJRT plugin config file should contain \"library_path\" field.",
        ));
    };
    let mut create_options = Vec::new();
    if let Some(options) = object.get("create_options") {
        let Some(options) = options.as_object() else {
            return Err(plugin_config_error(
                path,
                "create_options must be a JSON object",
            ));
        };
        for (name, value) in options {
            create_options.push(value_to_pjrt_option(path, name, value)?);
        }
    }
    Ok(PjrtPluginConfig {
        library_path: PathBuf::from(library_path),
        create_options,
    })
}

/// Read and parse a PJRT plugin configuration JSON file.
pub fn get_pjrt_plugin_config(path: impl AsRef<Path>) -> Result<PjrtPluginConfig, XlaBridgeError> {
    let path = path.as_ref();
    let json =
        fs::read_to_string(path).map_err(|error| plugin_config_error(path, error.to_string()))?;
    parse_pjrt_plugin_config(path, &json)
}

/// Parse `name:path` entries from `PJRT_NAMES_AND_LIBRARY_PATHS`.
///
/// Malformed entries are ignored, matching the source warning-and-continue
/// behavior. The path separator is platform-native (`:` on Unix, `;` on Windows).
pub fn parse_pjrt_plugin_names_and_library_paths(input: &str) -> Vec<(String, PathBuf)> {
    if input.is_empty() {
        return Vec::new();
    }
    let separator = if cfg!(windows) { ';' } else { ':' };
    let mut plugins = Vec::new();
    for entry in input.split(',') {
        let mut fields = entry.split(separator);
        let (Some(name), Some(path), None) = (fields.next(), fields.next(), fields.next()) else {
            continue;
        };
        let plugin = (name.to_owned(), PathBuf::from(path));
        if let Some(existing) = plugins
            .iter_mut()
            .find(|(registered, _)| registered == name)
        {
            *existing = plugin;
        } else {
            plugins.push(plugin);
        }
    }
    // The source stores entries in a dict: duplicate names replace the value
    // while retaining the first insertion position.
    plugins
}

/// Resolve a plugin path entry, loading JSON options when the path ends in `.json`.
pub fn resolve_pjrt_plugin_config(
    path: impl AsRef<Path>,
) -> Result<PjrtPluginConfig, XlaBridgeError> {
    let path = path.as_ref();
    if path.extension().and_then(|extension| extension.to_str()) == Some("json") {
        get_pjrt_plugin_config(path)
    } else {
        Ok(PjrtPluginConfig {
            library_path: path.to_owned(),
            create_options: Vec::new(),
        })
    }
}

/// Parse and resolve every plugin entry from `PJRT_NAMES_AND_LIBRARY_PATHS`.
///
/// The returned order matches the source dictionary's first insertion order;
/// duplicate names retain their position while replacing their path.
pub fn resolve_pjrt_plugin_configs_from_env(
    input: &str,
) -> Result<Vec<(String, PjrtPluginConfig)>, XlaBridgeError> {
    parse_pjrt_plugin_names_and_library_paths(input)
        .into_iter()
        .map(|(name, path)| resolve_pjrt_plugin_config(path).map(|config| (name, config)))
        .collect()
}

/// Owned handle keeping the PJRT API loader and its initialized client paired.
///
/// The loader is pinned for the process lifetime on creation so dropping this
/// handle destroys the client cleanly without unloading the underlying plugin.
pub struct PjrtBackend {
    pub loader: PjrtApiLoader,
    pub client: PjrtClient,
}

/// Factory for a frontend backend registration.
pub type BackendFactory = fn() -> Result<PjrtBackend, XlaBridgeError>;

/// Frontend metadata used when selecting and initializing a backend.
#[derive(Clone, Copy, Debug)]
pub struct BackendRegistration {
    pub priority: i32,
    pub fail_quietly: bool,
    pub experimental: bool,
    pub factory: Option<BackendFactory>,
}

impl BackendRegistration {
    pub const fn new(
        factory: BackendFactory,
        priority: i32,
        fail_quietly: bool,
        experimental: bool,
    ) -> Self {
        Self {
            priority,
            fail_quietly,
            experimental,
            factory: Some(factory),
        }
    }

    const fn initialized(priority: i32, fail_quietly: bool, experimental: bool) -> Self {
        Self {
            priority,
            fail_quietly,
            experimental,
            factory: None,
        }
    }
}

/// Rust equivalent of the source backend factory/cache state.
///
/// Registration is frontend metadata; the factory remains the only place
/// allowed to cross the native PJRT boundary.
#[derive(Default)]
pub struct BackendRegistry {
    registrations: Vec<(String, BackendRegistration)>,
    backends: BTreeMap<String, PjrtBackend>,
    backend_errors: BTreeMap<String, String>,
    default_backend: Option<String>,
}

impl BackendRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register or replace a factory until that backend has been initialized.
    pub fn register_backend_factory(
        &mut self,
        name: impl Into<String>,
        registration: BackendRegistration,
    ) -> Result<(), XlaBridgeError> {
        let name = name.into();
        if self.backends.contains_key(&name) {
            return Err(XlaBridgeError::BackendAlreadyInitialized(name));
        }
        if let Some((_, existing)) = self
            .registrations
            .iter_mut()
            .find(|(registered, _)| registered == &name)
        {
            *existing = registration;
        } else {
            self.registrations.push((name, registration));
        }
        Ok(())
    }

    /// Initialize registered factories, honoring explicit platform order.
    pub fn initialize(&mut self, platforms: Option<&str>) -> Result<(), XlaBridgeError> {
        if !self.backends.is_empty() {
            return Ok(());
        }

        let requested = platforms.map(|value| {
            value
                .split(',')
                .flat_map(|platform| expand_platform_alias(platform.trim()))
                .collect::<Vec<_>>()
        });
        let candidates: Vec<(String, i32, bool)> = match requested {
            Some(names) => {
                let count = names.len();
                names
                    .into_iter()
                    .enumerate()
                    .map(|(index, name)| (name, (count - index) as i32, false))
                    .collect()
            }
            None => self
                .registrations
                .iter()
                .map(|(name, registration)| {
                    (
                        name.clone(),
                        registration.priority,
                        registration.fail_quietly,
                    )
                })
                .collect(),
        };
        let mut default_priority = -1000;

        for (platform, priority, fail_quietly) in candidates {
            let Some((_, registration)) = self
                .registrations
                .iter()
                .find(|(name, _)| name == &platform)
                .map(|(name, registration)| (name, *registration))
            else {
                let error = format!("Backend '{platform}' is not registered");
                if fail_quietly {
                    self.backend_errors.insert(platform, error);
                    continue;
                }
                return Err(XlaBridgeError::BackendInitialization {
                    platform,
                    message: error,
                });
            };
            let Some(factory) = registration.factory else {
                let error = "Backend has no factory".to_owned();
                if fail_quietly {
                    self.backend_errors.insert(platform, error);
                    continue;
                }
                return Err(XlaBridgeError::BackendInitialization {
                    platform,
                    message: error,
                });
            };
            let result = factory();
            match result {
                Ok(backend) => {
                    let device_count = match backend.device_count() {
                        Ok(count) => count,
                        Err(error) if fail_quietly => {
                            self.backend_errors.insert(platform, error.to_string());
                            continue;
                        }
                        Err(error) => {
                            return Err(XlaBridgeError::BackendInitialization {
                                platform,
                                message: error.to_string(),
                            });
                        }
                    };
                    if device_count == 0 {
                        let error = "Backend provides no devices".to_owned();
                        if fail_quietly {
                            self.backend_errors.insert(platform, error);
                            continue;
                        }
                        return Err(XlaBridgeError::BackendInitialization {
                            platform,
                            message: error,
                        });
                    }
                    self.backends.insert(platform.clone(), backend);
                    if priority > default_priority {
                        self.default_backend = Some(platform);
                        default_priority = priority;
                    }
                }
                Err(error) if fail_quietly => {
                    self.backend_errors.insert(platform, error.to_string());
                }
                Err(error) => {
                    return Err(XlaBridgeError::BackendInitialization {
                        platform,
                        message: error.to_string(),
                    });
                }
            }
        }

        self.default_backend
            .clone()
            .ok_or(XlaBridgeError::NoDefaultBackend)
            .map(|_| ())
    }

    /// Insert an already initialized PJRT backend, preserving registration order.
    pub fn register_initialized_backend(
        &mut self,
        name: impl Into<String>,
        backend: PjrtBackend,
        registration: BackendRegistration,
    ) -> Result<(), XlaBridgeError> {
        let name = name.into();
        if self.backends.contains_key(&name) {
            return Err(XlaBridgeError::BackendAlreadyInitialized(name));
        }
        if let Some((_, existing)) = self
            .registrations
            .iter_mut()
            .find(|(registered, _)| registered == &name)
        {
            *existing = registration;
        } else {
            self.registrations.push((name.clone(), registration));
        }
        self.backends.insert(name.clone(), backend);
        self.backend_errors.remove(&name);
        if self.default_backend.is_none() {
            self.default_backend = Some(name);
        }
        Ok(())
    }

    /// Load the source `PJRT_NAMES_AND_LIBRARY_PATHS` entries into this registry.
    ///
    /// # Safety
    /// Each configured library must be a trusted PJRT C API plugin.
    pub unsafe fn load_pjrt_plugins_from_env(
        &mut self,
        input: &str,
    ) -> Result<Vec<String>, XlaBridgeError> {
        let mut names = Vec::new();
        for (name, config) in resolve_pjrt_plugin_configs_from_env(input)? {
            let backend = if name.eq_ignore_ascii_case("cpu") {
                unsafe {
                    PjrtBackend::load_cpu_with_options(&config.library_path, &config.create_options)
                }
            } else {
                unsafe { load_pjrt_backend_raw(&config.library_path, &config.create_options) }
                    .map(|(loader, client)| PjrtBackend { loader, client })
            }
            .map_err(|error| XlaBridgeError::BackendInitialization {
                platform: name.clone(),
                message: error.to_string(),
            })?;
            let experimental = !matches!(name.as_str(), "cuda" | "rocm");
            self.register_initialized_backend(
                name.clone(),
                backend,
                BackendRegistration::initialized(400, false, experimental),
            )?;
            names.push(name);
        }
        Ok(names)
    }

    pub fn backends_are_initialized(&self) -> bool {
        !self.backends.is_empty()
    }

    pub fn registered_platforms(&self) -> Vec<String> {
        self.registrations
            .iter()
            .map(|(name, _)| name.clone())
            .collect()
    }

    pub fn backend_names(&self) -> Vec<String> {
        self.backends.keys().cloned().collect()
    }

    pub fn backend_errors(&self) -> &BTreeMap<String, String> {
        &self.backend_errors
    }

    pub fn get_backend(&self, platform: Option<&str>) -> Result<&PjrtBackend, XlaBridgeError> {
        let platform = match platform {
            Some(platform) => canonicalize_platform(platform, &self.backend_names())?,
            None => self
                .default_backend
                .clone()
                .ok_or(XlaBridgeError::NoDefaultBackend)?,
        };
        self.backends
            .get(&platform)
            .ok_or_else(|| XlaBridgeError::InvalidBackend {
                platform,
                available: self.backend_names(),
            })
    }

    pub fn default_backend(&self) -> Result<&PjrtBackend, XlaBridgeError> {
        self.get_backend(None)
    }

    /// Clear initialized clients while retaining registered factories.
    pub fn clear_backends(&mut self) {
        self.backends.clear();
        self.backend_errors.clear();
        self.default_backend = None;
        self.registrations
            .retain(|(_, registration)| registration.factory.is_some());
    }
}

impl PjrtBackend {
    /// Load, pin, initialize, and instantiate a PJRT client from `path`.
    ///
    /// # Safety
    ///
    /// `path` must refer to a trusted PJRT C API plugin shared library whose
    /// exported `GetPjrtApi` table matches the compiled header ABI.
    pub unsafe fn load(path: impl AsRef<Path>) -> Result<Self, XlaBridgeError> {
        unsafe { Self::load_with_options(path, &[]) }
    }

    /// Load a plugin and create its client with validated PJRT name/value options.
    ///
    /// # Safety
    ///
    /// `path` must refer to a trusted PJRT C API plugin shared library whose
    /// exported `GetPjrtApi` table matches the compiled header ABI.
    pub unsafe fn load_with_options(
        path: impl AsRef<Path>,
        options: &[PjrtNamedValueInput],
    ) -> Result<Self, XlaBridgeError> {
        let (loader, client) = unsafe { load_pjrt_backend(path, options)? };
        Ok(Self { loader, client })
    }

    /// Load a plugin from the source JSON configuration contract.
    ///
    /// # Safety
    ///
    /// `config.library_path` must refer to a trusted PJRT C API plugin shared
    /// library whose exported `GetPjrtApi` table matches the compiled header ABI.
    pub unsafe fn load_config(config: &PjrtPluginConfig) -> Result<Self, XlaBridgeError> {
        unsafe { Self::load_with_options(&config.library_path, &config.create_options) }
    }

    /// Load a CPU PJRT plugin, resolving `JAX_NUM_CPU_DEVICES` via
    /// [`resolve_cpu_client_options`].
    ///
    /// # Safety
    ///
    /// `path` must refer to a trusted PJRT C API plugin shared library whose
    /// exported `GetPjrtApi` table matches the compiled header ABI.
    pub unsafe fn load_cpu(path: impl AsRef<Path>) -> Result<Self, XlaBridgeError> {
        unsafe { Self::load_cpu_with_options(path, &[]) }
    }

    /// Load a CPU PJRT plugin with explicit options, resolving
    /// `JAX_NUM_CPU_DEVICES` via [`resolve_cpu_client_options`].
    ///
    /// # Safety
    ///
    /// `path` must refer to a trusted PJRT C API plugin shared library whose
    /// exported `GetPjrtApi` table matches the compiled header ABI.
    pub unsafe fn load_cpu_with_options(
        path: impl AsRef<Path>,
        options: &[PjrtNamedValueInput],
    ) -> Result<Self, XlaBridgeError> {
        let (loader, client) = unsafe { load_cpu_pjrt_backend(path, options)? };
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

    /// Return the validated PJRT C API version advertised by this backend.
    pub fn pjrt_c_api_version(&self) -> (i32, i32) {
        let metadata = self.loader.metadata();
        (metadata.major_version, metadata.minor_version)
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

/// Parse an optional `JAX_NUM_CPU_DEVICES` value, defaulting to `-1` when unset.
pub fn parse_jax_num_cpu_devices(raw: Option<&str>) -> Result<i64, XlaBridgeError> {
    match raw {
        None => Ok(DEFAULT_NUM_CPU_DEVICES),
        Some(value) => value.trim().parse::<i64>().map_err(|_| {
            XlaBridgeError::InvalidConfigValue {
                flag: "jax_num_cpu_devices",
                value: value.to_owned(),
            }
        }),
    }
}

/// Read and validate `JAX_NUM_CPU_DEVICES`, defaulting to `-1` when unset.
pub fn jax_num_cpu_devices() -> Result<i64, XlaBridgeError> {
    match std::env::var_os(JAX_NUM_CPU_DEVICES_ENV) {
        None => Ok(DEFAULT_NUM_CPU_DEVICES),
        Some(raw) => match raw.to_str() {
            Some(value) => parse_jax_num_cpu_devices(Some(value)),
            None => Err(XlaBridgeError::InvalidConfigValue {
                flag: "jax_num_cpu_devices",
                value: raw.to_string_lossy().into_owned(),
            }),
        },
    }
}

fn apply_cpu_device_count_option(
    options: &[PjrtNamedValueInput],
    num_cpu_devices: i64,
) -> Vec<PjrtNamedValueInput> {
    let mut resolved = options.to_vec();
    if num_cpu_devices >= 0
        && !resolved
            .iter()
            .any(|option| option.name == CPU_DEVICE_COUNT_OPTION)
    {
        resolved.push(PjrtNamedValueInput::new(
            CPU_DEVICE_COUNT_OPTION.to_vec(),
            PjrtNamedValueValue::Int64(num_cpu_devices),
        ));
    }
    resolved
}

/// Resolve CPU PJRT client options against an explicit `JAX_NUM_CPU_DEVICES` value.
///
/// Mirrors upstream `jax._src.xla_bridge.make_cpu_client` and `num_cpu_devices`:
/// - Caller-supplied `cpu_device_count` is preserved untouched.
/// - Otherwise, a non-negative `JAX_NUM_CPU_DEVICES` appends `cpu_device_count`.
/// - Negative values (including the default `-1`) omit `cpu_device_count` so
///   XLA resolves `XLA_FLAGS=--xla_force_host_platform_device_count` and its
///   native default.
pub fn resolve_cpu_client_options_from_env(
    options: &[PjrtNamedValueInput],
    env_value: Option<&str>,
) -> Result<Vec<PjrtNamedValueInput>, XlaBridgeError> {
    let num_cpu_devices = parse_jax_num_cpu_devices(env_value)?;
    Ok(apply_cpu_device_count_option(options, num_cpu_devices))
}

/// Resolve CPU PJRT client options using the process `JAX_NUM_CPU_DEVICES` env var.
pub fn resolve_cpu_client_options(
    options: &[PjrtNamedValueInput],
) -> Result<Vec<PjrtNamedValueInput>, XlaBridgeError> {
    let num_cpu_devices = jax_num_cpu_devices()?;
    Ok(apply_cpu_device_count_option(options, num_cpu_devices))
}

/// Return whether a plugin library path names a CPU PJRT plugin.
pub fn is_cpu_plugin_path(path: impl AsRef<Path>) -> bool {
    let Some(stem) = path.as_ref().file_stem().and_then(|value| value.to_str()) else {
        return false;
    };
    let stem = stem.to_ascii_lowercase();
    let stem = stem.strip_prefix("lib").unwrap_or(&stem);
    stem.split(|ch: char| !ch.is_ascii_alphanumeric())
        .any(|token| token == "cpu")
}

unsafe fn load_pjrt_backend_raw(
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

/// Load a PJRT plugin library, pin it for the process lifetime, initialize it,
/// and create a client with the supplied named options.
///
/// When `path` identifies a CPU plugin, `JAX_NUM_CPU_DEVICES` is applied via
/// [`resolve_cpu_client_options`]. Non-CPU plugins receive `options` untouched.
///
/// # Safety
///
/// `path` must refer to a trusted PJRT C API plugin shared library whose
/// exported `GetPjrtApi` table matches the compiled header ABI.
pub unsafe fn load_pjrt_backend(
    path: impl AsRef<Path>,
    options: &[PjrtNamedValueInput],
) -> Result<(PjrtApiLoader, PjrtClient), XlaBridgeError> {
    let path = path.as_ref();
    if is_cpu_plugin_path(path) {
        let resolved = resolve_cpu_client_options(options)?;
        unsafe { load_pjrt_backend_raw(path, &resolved) }
    } else {
        unsafe { load_pjrt_backend_raw(path, options) }
    }
}

/// Load a CPU PJRT plugin library, resolving `JAX_NUM_CPU_DEVICES` only when
/// `path` names a CPU plugin (matching [`load_pjrt_backend`]).
///
/// # Safety
///
/// `path` must refer to a trusted PJRT C API plugin shared library whose
/// exported `GetPjrtApi` table matches the compiled header ABI.
pub unsafe fn load_cpu_pjrt_backend(
    path: impl AsRef<Path>,
    options: &[PjrtNamedValueInput],
) -> Result<(PjrtApiLoader, PjrtClient), XlaBridgeError> {
    unsafe { load_pjrt_backend(path, options) }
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

/// Deprecated source alias for [`process_index`].
pub fn host_id(client: &PjrtClient) -> Result<i32, XlaBridgeError> {
    process_index(client)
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

/// Deprecated source alias for [`process_count`].
pub fn host_count(client: &PjrtClient) -> Result<usize, XlaBridgeError> {
    process_count(client)
}

/// Deprecated source alias for [`process_indices`].
pub fn host_ids(client: &PjrtClient) -> Result<Vec<i32>, XlaBridgeError> {
    process_indices(client)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_pjrt_plugin_names_preserves_empty_fields_and_skips_empty_input() {
        assert!(parse_pjrt_plugin_names_and_library_paths("").is_empty());
        let sep = if cfg!(windows) { ';' } else { ':' };
        let parsed = parse_pjrt_plugin_names_and_library_paths(&format!("{sep}/lib.so,cpu{sep}"));
        assert_eq!(
            parsed,
            vec![
                (String::new(), PathBuf::from("/lib.so")),
                ("cpu".to_owned(), PathBuf::new()),
            ]
        );
    }
}
