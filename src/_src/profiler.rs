//! Port of `jax/_src/profiler.py` (profiler options and session state).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{LazyLock, Mutex};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProfileOptions {
    pub include_dataset_ops: bool,
    pub host_tracer_level: u32,
    pub device_tracer_level: u32,
    pub python_tracer_level: u32,
    pub enable_hlo_proto: bool,
    pub start_timestamp_ns: u64,
    pub duration_ms: u64,
    pub repository_path: String,
    pub raise_error_on_start_failure: bool,
    pub advanced_configuration: Vec<(String, String)>,
    pub session_id: String,
}

impl ProfileOptions {
    pub fn with_advanced_configuration(
        mut self,
        key: impl Into<String>,
        value: impl Into<String>,
    ) -> Self {
        self.advanced_configuration.push((key.into(), value.into()));
        self
    }
}

static ACTIVE_SERVER_PORT: LazyLock<Mutex<Option<u16>>> = LazyLock::new(|| Mutex::new(None));
static ACTIVE_SESSION: LazyLock<Mutex<bool>> = LazyLock::new(|| Mutex::new(false));
static SESSION_METADATA: LazyLock<Mutex<BTreeMap<String, String>>> =
    LazyLock::new(|| Mutex::new(BTreeMap::new()));

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProfileData {
    pub metadata: BTreeMap<String, String>,
}

impl ProfileData {
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }
}

#[derive(Debug, Clone)]
pub struct ProfileSession {
    pub log_dir: Option<PathBuf>,
    pub create_perfetto_link: bool,
    pub create_perfetto_trace: bool,
    pub profiler_options: ProfileOptions,
    running: bool,
    profile_data: Option<ProfileData>,
}

impl ProfileSession {
    pub fn new(log_dir: Option<impl Into<PathBuf>>, profiler_options: Option<ProfileOptions>) -> Self {
        Self::new_with_options(log_dir, false, false, profiler_options)
    }

    pub fn new_with_options(
        log_dir: Option<impl Into<PathBuf>>,
        create_perfetto_link: bool,
        create_perfetto_trace: bool,
        profiler_options: Option<ProfileOptions>,
    ) -> Self {
        Self {
            log_dir: log_dir.map(Into::into),
            create_perfetto_link,
            create_perfetto_trace: create_perfetto_trace || create_perfetto_link,
            profiler_options: profiler_options.unwrap_or_default(),
            running: false,
            profile_data: None,
        }
    }

    pub fn start(&mut self) -> Result<&mut Self, &'static str> {
        let mut active = ACTIVE_SESSION.lock().unwrap_or_else(|e| e.into_inner());
        if *active || self.running {
            return Err("Profile has already been started. Only one profile may be run at a time.");
        }
        clear_metadata();
        self.running = true;
        self.profile_data = None;
        *active = true;
        Ok(self)
    }

    pub fn stop(&mut self) -> Result<ProfileData, &'static str> {
        if !self.running {
            return Err("No profile started");
        }
        self.running = false;
        *ACTIVE_SESSION.lock().unwrap_or_else(|e| e.into_inner()) = false;
        let data = ProfileData {
            metadata: SESSION_METADATA
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
        };
        self.profile_data = Some(data.clone());
        clear_metadata();
        Ok(data)
    }

    pub fn is_running(&self) -> bool {
        self.running
    }

    pub fn profile_data(&self) -> Option<&ProfileData> {
        self.profile_data.as_ref()
    }
}

pub fn set_metadata(key: impl Into<String>, value: impl Into<String>) {
    SESSION_METADATA
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key.into(), value.into());
}

pub fn clear_metadata() {
    SESSION_METADATA
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}

pub fn start_trace(
    log_dir: impl Into<PathBuf>,
    profiler_options: Option<ProfileOptions>,
) -> Result<ProfileSession, &'static str> {
    let mut session = ProfileSession::new_with_options(Some(log_dir), false, false, profiler_options);
    session.start()?;
    Ok(session)
}

pub fn start_server(port: u16) -> Result<(), &'static str> {
    let mut guard = ACTIVE_SERVER_PORT.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_some() {
        return Err("Only one profiler server may be active at a time.");
    }
    *guard = Some(port);
    Ok(())
}

pub fn stop_server() {
    *ACTIVE_SERVER_PORT.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

pub fn active_server_port() -> Option<u16> {
    *ACTIVE_SERVER_PORT.lock().unwrap_or_else(|e| e.into_inner())
}

pub type UnregisterSubprocess = Box<dyn FnOnce() + Send + 'static>;

pub fn register_subprocess(_pid: u32, _port: u16) -> Result<UnregisterSubprocess, &'static str> {
    Err("native profiler provider is not registered for register_subprocess")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceAnnotation {
    pub name: String,
    pub metadata: BTreeMap<String, String>,
}

impl TraceAnnotation {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            metadata: BTreeMap::new(),
        }
    }

    pub fn set_metadata(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.metadata.insert(key.into(), value.into());
    }

    pub fn enter(self) -> Self {
        self
    }

    pub fn exit(&mut self) {}

    pub const fn is_enabled() -> bool {
        false
    }
}

pub type StepTraceAnnotation = TraceAnnotation;

pub fn device_memory_profile(_backend: Option<&str>) -> Result<Vec<u8>, &'static str> {
    Err("native profiler provider is not registered for device_memory_profile")
}

pub fn save_device_memory_profile(
    _filename: impl Into<PathBuf>,
    _backend: Option<&str>,
) -> Result<(), &'static str> {
    Err("native profiler provider is not registered for save_device_memory_profile")
}
