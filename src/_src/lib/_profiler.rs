//! Native profiler binding surface from `jax/_src/lib/_profiler.pyi`.

use std::collections::BTreeMap;

pub use crate::_src::profiler::{
    ProfileData, ProfileOptions, ProfileSession, active_server_port, clear_metadata, set_metadata,
    start_trace, stop_server,
};

pub const PROFILER_PUBLIC_EXPORTS: &[&str] = &[
    "ProfilerServer",
    "ProfilerSession",
    "ProfileOptions",
    "TraceMe",
    "start_server",
    "register_plugin_profiler",
    "get_profiled_instructions_proto",
    "get_instructions_profile",
    "get_fdo_profile",
    "export_to_xprof",
    "aggregate_profiled_instructions",
    "set_metadata",
    "clear_metadata",
];

pub fn has_profiler_export(name: &str) -> bool {
    PROFILER_PUBLIC_EXPORTS.contains(&name)
}

#[derive(Debug, PartialEq, Eq)]
pub struct ProfilerServer {
    port: u16,
}

impl ProfilerServer {
    pub const fn port(&self) -> u16 {
        self.port
    }
}

impl Drop for ProfilerServer {
    fn drop(&mut self) {
        stop_server();
    }
}

pub fn start_server(port: u16) -> Result<ProfilerServer, &'static str> {
    crate::_src::profiler::start_server(port)?;
    Ok(ProfilerServer { port })
}

pub struct ProfilerSession {
    session: ProfileSession,
}

impl ProfilerSession {
    pub fn new(options: Option<ProfileOptions>) -> Self {
        Self {
            session: ProfileSession::new(None::<std::path::PathBuf>, options),
        }
    }

    pub fn stop(&mut self) -> Result<Vec<u8>, &'static str> {
        self.session.stop().map(|_| Vec::new())
    }

    pub fn stop_and_get_profile_data(&mut self) -> Result<ProfileData, &'static str> {
        self.session.stop()
    }

    pub fn stop_and_export(&mut self, tensorboard_dir: &str) -> Result<(), String> {
        self.stop().map_err(str::to_owned)?;
        export_to_xprof(&(), tensorboard_dir, None)
    }

    pub fn export(&self, xspace: &[u8], tensorboard_dir: &str) -> Result<(), String> {
        export_xspace(xspace, tensorboard_dir, None)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FdoProfile {
    Bytes(Vec<u8>),
    Text(String),
}

pub fn register_plugin_profiler<T>(_c_api: T) {}

pub fn get_profiled_instructions_proto(tensorboard_dir: &str) -> Result<Vec<u8>, String> {
    crate::experimental::profiler::get_profiled_instructions_proto(tensorboard_dir)
}

pub fn get_instructions_profile(_tensorboard_dir: &str) -> Result<Vec<(String, f64)>, String> {
    Err(native_profiler_error("get_instructions_profile"))
}

pub fn get_fdo_profile(xspace: &[u8], as_textproto: bool) -> Result<FdoProfile, String> {
    if xspace.is_empty() {
        return Err("xspace must not be empty".into());
    }
    let _ = as_textproto;
    Err(native_profiler_error("get_fdo_profile"))
}

pub fn export_to_xprof<T>(
    _profile_data: &T,
    xprof_dir: &str,
    session_id: Option<&str>,
) -> Result<(), String> {
    export_xspace(&[], xprof_dir, session_id)
}

fn export_xspace(xspace: &[u8], xprof_dir: &str, _session_id: Option<&str>) -> Result<(), String> {
    if xspace.is_empty() {
        return Err(native_profiler_error("export_to_xprof"));
    }
    if xprof_dir.trim().is_empty() {
        return Err("xprof_dir must not be empty".into());
    }
    Err(native_profiler_error("export_to_xprof"))
}

pub fn aggregate_profiled_instructions(
    _profiles: &[Vec<u8>],
    _percentile: i32,
) -> Result<String, String> {
    Err(native_profiler_error("aggregate_profiled_instructions"))
}

fn native_profiler_error(operation: &str) -> String {
    format!("native profiler provider is not registered for {operation}")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceMe {
    pub name: String,
    pub metadata: BTreeMap<String, String>,
}

impl TraceMe {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            metadata: BTreeMap::new(),
        }
    }

    pub fn enter(self) -> Self {
        self
    }

    pub fn exit(&mut self) {}

    pub fn set_metadata(&mut self, metadata: impl IntoIterator<Item = (String, String)>) {
        self.metadata.extend(metadata);
    }

    pub const fn is_enabled() -> bool {
        false
    }
}
