//! Port of `jax/_src/profiler.py` (profiler options and session state).

use std::sync::{LazyLock, Mutex};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProfileOptions {
    pub host_tracer_level: u32,
    pub device_tracer_level: u32,
    pub python_tracer_level: u32,
    pub advanced_configuration: Vec<(String, String)>,
}

static ACTIVE_SERVER_PORT: LazyLock<Mutex<Option<u16>>> = LazyLock::new(|| Mutex::new(None));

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
