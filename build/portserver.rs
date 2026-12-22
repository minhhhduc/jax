//! Rust replacement for `jax/build/portserver.py`.

use std::collections::{BTreeSet, VecDeque};
use std::fmt;
use std::io;
use std::net::{TcpListener, UdpSocket};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PortInfo {
    pub port: u16,
    pub pid: u32,
    pub start_time: f64,
}

pub fn pid_exists(pid: u32) -> bool {
    if pid == 0 { return false; }
    #[cfg(unix)]
    { return std::fs::metadata(format!("/proc/{pid}")).is_ok(); }
    #[cfg(not(unix))]
    { pid == std::process::id() || pid > 1 }
}

pub fn process_command_line(pid: u32) -> String {
    #[cfg(unix)]
    {
        return std::fs::read(format!("/proc/{pid}/cmdline"))
            .ok()
            .map(|bytes| bytes.split(|byte| *byte == 0).filter(|part| !part.is_empty())
                .map(|part| String::from_utf8_lossy(part).into_owned()).collect::<Vec<_>>().join(" "))
            .unwrap_or_default();
    }
    #[cfg(not(unix))]
    { let _ = pid; String::new() }
}

pub fn process_start_time(pid: u32) -> f64 {
    #[cfg(unix)]
    {
        if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) {
            if let Some(index) = stat.rfind(')') {
                if let Some(value) = stat[index + 2..].split_whitespace().nth(19)
                    .and_then(|value| value.parse::<f64>().ok()) {
                    return value / 100.0;
                }
            }
        }
        return std::fs::metadata(format!("/proc/{pid}")).and_then(|meta| meta.modified())
            .ok().and_then(|time| time.duration_since(UNIX_EPOCH).ok())
            .map(|time| time.as_secs_f64()).unwrap_or_default();
    }
    #[cfg(not(unix))]
    { let _ = pid; SystemTime::now().duration_since(UNIX_EPOCH).map(|time| time.as_secs_f64()).unwrap_or_default() }
}

fn bind_port(port: u16, tcp: bool) -> Option<u16> {
    let mut selected = port;
    let mut bound = false;
    for address in ["[::]", "0.0.0.0"] {
        let address = format!("{address}:{selected}");
        let result = if tcp {
            TcpListener::bind(&address).map(|listener| listener.local_addr().ok().map(|addr| addr.port()))
        } else {
            UdpSocket::bind(&address).map(|socket| socket.local_addr().ok().map(|addr| addr.port()))
        };
        match result {
            Ok(Some(actual)) => { selected = actual; bound = true; }
            Ok(None) | Err(_) => continue,
        }
    }
    bound.then_some(selected)
}

pub fn is_port_free(port: u16) -> bool {
    bind_port(port, true).is_some() && bind_port(port, false).is_some()
}

pub fn should_allocate_port(pid: u32) -> bool {
    pid > 1 && pid_exists(pid)
}

#[derive(Clone, Debug, Default)]
pub struct PortPool {
    ports: VecDeque<PortInfo>,
    pub ports_checked_for_last_request: usize,
}

impl PortPool {
    pub fn num_ports(&self) -> usize { self.ports.len() }

    pub fn add_port_to_free_pool(&mut self, port: u16) -> Result<(), PortServerError> {
        if !(1..=65535).contains(&port) {
            return Err(PortServerError::InvalidPort(port));
        }
        self.ports.push_back(PortInfo { port, ..PortInfo::default() });
        Ok(())
    }

    pub fn get_port_for_process(&mut self, pid: u32) -> u16 {
        if self.ports.is_empty() { return 0; }
        let max = self.ports.len();
        for checked in 1..=max {
            let candidate = self.ports.pop_back().expect("length checked");
            self.ports.push_front(candidate);
            let current = self.ports.front_mut().expect("length checked");
            if current.start_time == 0.0 || current.start_time != process_start_time(current.pid) {
                if is_port_free(current.port) {
                    current.pid = pid;
                    current.start_time = process_start_time(pid);
                    self.ports_checked_for_last_request = checked;
                    return current.port;
                }
            }
        }
        self.ports_checked_for_last_request = max;
        0
    }
}

#[derive(Debug)]
pub enum PortServerError {
    InvalidPort(u16),
    InvalidRequest(String),
    Io(io::Error),
    UnsupportedPlatform,
}

impl fmt::Display for PortServerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPort(port) => write!(f, "Port must be in the [1, 65535] range, not {port}."),
            Self::InvalidRequest(error) => f.write_str(error),
            Self::Io(error) => error.fmt(f),
            Self::UnsupportedPlatform => f.write_str("port server transport is not available on this platform"),
        }
    }
}

impl std::error::Error for PortServerError {}
impl From<io::Error> for PortServerError { fn from(error: io::Error) -> Self { Self::Io(error) } }

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PortServerStats {
    pub total_allocations: usize,
    pub denied_allocations: usize,
    pub client_request_errors: usize,
}

#[derive(Debug)]
pub struct PortServerRequestHandler {
    pub port_pool: PortPool,
    pub stats: PortServerStats,
}

impl PortServerRequestHandler {
    pub fn new(ports_to_serve: impl IntoIterator<Item = u16>) -> Result<Self, PortServerError> {
        let mut port_pool = PortPool::default();
        for port in ports_to_serve { port_pool.add_port_to_free_pool(port)?; }
        Ok(Self { port_pool, stats: PortServerStats::default() })
    }

    pub fn handle_port_request(&mut self, client_data: &[u8]) -> Vec<u8> {
        if client_data.len() > 20 {
            self.stats.client_request_errors += 1;
            return Vec::new();
        }
        let pid = match std::str::from_utf8(client_data).ok().and_then(|value| value.trim().parse::<u32>().ok()) {
            Some(pid) => pid,
            None => { self.stats.client_request_errors += 1; return Vec::new(); }
        };
        if !should_allocate_port(pid) {
            self.stats.denied_allocations += 1;
            return Vec::new();
        }
        let port = self.port_pool.get_port_for_process(pid);
        if port == 0 {
            self.stats.denied_allocations += 1;
            Vec::new()
        } else {
            self.stats.total_allocations += 1;
            format!("{port}\n").into_bytes()
        }
    }
}

pub fn parse_port_ranges(pool: &str) -> BTreeSet<u16> {
    pool.split(',').filter_map(|range| {
        let (start, end) = range.split_once('-')?;
        let start = start.parse::<u32>().ok()?;
        let end = end.parse::<u32>().ok()?;
        (start >= 1 && start <= end && end <= u32::from(u16::MAX)).then(|| (start as u16, end as u16))
    }).flat_map(|(start, end)| start..=end).collect()
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PortServerConfig {
    pub portserver_static_pool: String,
    pub portserver_address: String,
    pub verbose: bool,
    pub debug: bool,
    pub daemon: bool,
    pub pidfile: Option<PathBuf>,
}

impl Default for PortServerConfig {
    fn default() -> Self {
        Self { portserver_static_pool: "15000-24999".into(), portserver_address: "@unittest-portserver".into(), verbose: false, debug: false, daemon: false, pidfile: None }
    }
}

pub fn parse_command_line(args: impl IntoIterator<Item = String>) -> Result<PortServerConfig, PortServerError> {
    let mut config = PortServerConfig::default();
    let args = args.into_iter().collect::<Vec<_>>();
    let mut index = 0;
    while index < args.len() {
        let value = &args[index];
        let mut next = |name: &str| -> Result<String, PortServerError> {
            index += 1;
            args.get(index).cloned().ok_or_else(|| PortServerError::InvalidRequest(format!("missing value for {name}")))
        };
        match value.as_str() {
            "--verbose" => config.verbose = true,
            "--debug" => config.debug = true,
            "--daemon" => config.daemon = true,
            "--portserver_static_pool" => config.portserver_static_pool = next(value)?,
            "--portserver_address" | "--portserver_unix_socket_address" => config.portserver_address = next(value)?,
            "--pidfile" => config.pidfile = Some(next(value)?.into()),
            value if value.starts_with("--portserver_static_pool=") => config.portserver_static_pool = value.strip_prefix("--portserver_static_pool=").unwrap_or_default().into(),
            value if value.starts_with("--portserver_address=") => config.portserver_address = value.strip_prefix("--portserver_address=").unwrap_or_default().into(),
            value if value.starts_with("--portserver_unix_socket_address=") => config.portserver_address = value.strip_prefix("--portserver_unix_socket_address=").unwrap_or_default().into(),
            value if value.starts_with("--pidfile=") => config.pidfile = Some(value.strip_prefix("--pidfile=").unwrap_or_default().into()),
            value => return Err(PortServerError::InvalidRequest(format!("unrecognized argument {value}"))),
        }
        index += 1;
    }
    if config.daemon && cfg!(windows) {
        return Err(PortServerError::InvalidRequest("--daemon option is not supported on Windows (win32).".into()));
    }
    Ok(config)
}

#[cfg(unix)]
pub fn serve(config: &PortServerConfig) -> Result<(), PortServerError> {
    use std::io::{Read, Write};
    use std::os::unix::net::UnixListener;
    let ports = parse_port_ranges(&config.portserver_static_pool);
    if ports.is_empty() { return Err(PortServerError::InvalidRequest("No ports. Invalid port ranges in --portserver_static_pool?".into())); }
    let path = config.portserver_address.strip_prefix('@').unwrap_or(&config.portserver_address);
    let _ = std::fs::remove_file(path);
    let listener = UnixListener::bind(path)?;
    let mut handler = PortServerRequestHandler::new(ports)?;
    for stream in listener.incoming() {
        let mut stream = stream?;
        let mut request = [0; 100];
        let size = stream.read(&mut request)?;
        stream.write_all(&handler.handle_port_request(&request[..size]))?;
    }
    Ok(())
}

#[cfg(not(unix))]
pub fn serve(_config: &PortServerConfig) -> Result<(), PortServerError> { Err(PortServerError::UnsupportedPlatform) }

pub fn main() -> Result<(), PortServerError> {
    let config = parse_command_line(std::env::args().skip(1))?;
    if let Some(path) = &config.pidfile { std::fs::write(path, std::process::id().to_string())?; }
    serve(&config)
}
