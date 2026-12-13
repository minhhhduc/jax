// Copyright 2023 The JAX Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Host hardware probes used while selecting JAX backends.
//!
//! These checks intentionally inspect the same OS-visible device files and
//! kernel topology files as the upstream Python module. They detect presence
//! only; they do not initialize CUDA, HIP, PJRT, or any other accelerator
//! runtime.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use super::logging_config;

pub use num_bigint::BigInt;

const GOOGLE_PCI_VENDOR_ID: &str = "0x1ae0";
const NVIDIA_GPU_DEVICES: &[&str] = &["/dev/nvidia0", "/dev/nvidiactl", "/dev/dxg"];
const TPU_PCI_DEVICE_IDS: &[(&str, TpuVersion)] = &[
    ("0x0027", TpuVersion::v3),
    ("0x0056", TpuVersion::plc),
    ("0x005e", TpuVersion::v4),
    ("0x0062", TpuVersion::v5p),
    ("0x0063", TpuVersion::v5e),
    ("0x006f", TpuVersion::v6e),
    ("0x0076", TpuVersion::tpu7x),
    ("0x0083", TpuVersion::tpu8i),
    ("0x007c", TpuVersion::tpu8t),
];

/// TPU generations identified by their PCI device ID.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(i32)]
pub enum TpuVersion {
    /// TPU v2.
    v2 = 0,
    /// TPU v3.
    v3 = 1,
    /// TPU generation with no public name (PLC).
    plc = 2,
    /// TPU v4.
    v4 = 3,
    /// TPU v5p.
    v5p = 4,
    /// TPU v5e.
    v5e = 5,
    /// TPU v6e.
    v6e = 6,
    /// TPU7x.
    tpu7x = 7,
    /// TPU8i.
    tpu8i = 8,
    /// TPU8t.
    tpu8t = 9,
}

fn is_python_whitespace(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{001c}'..='\u{001f}')
}

fn read_trimmed(path: &Path) -> io::Result<String> {
    fs::read_to_string(path).map(|contents| contents.trim_matches(is_python_whitespace).to_owned())
}

fn lookup_tpu_version(device_id: &str) -> Option<TpuVersion> {
    TPU_PCI_DEVICE_IDS
        .iter()
        .find_map(|(known_id, version)| (*known_id == device_id).then_some(*version))
}

fn scan_tpu_vendor_paths(
    vendor_paths: impl IntoIterator<Item = PathBuf>,
) -> io::Result<(BigInt, Option<TpuVersion>)> {
    let mut num_chips = BigInt::from(0_u8);
    let mut detected_version = None;
    for vendor_path in vendor_paths {
        let Some(pci_addr) = vendor_path
            .parent()
            .and_then(Path::file_name)
            .and_then(|name| name.to_str())
        else {
            continue;
        };
        if !pci_addr.ends_with(".0") {
            continue;
        }
        if read_trimmed(&vendor_path)? != GOOGLE_PCI_VENDOR_ID {
            continue;
        }

        let device_id = read_trimmed(&vendor_path.with_file_name("device"))?;
        if let Some(version) = lookup_tpu_version(&device_id) {
            detected_version = Some(version);
            num_chips += 1_u8;
        }
    }

    Ok((num_chips, detected_version))
}

/// Test seam preserving the caller-provided OS traversal order.
#[doc(hidden)]
pub fn scan_tpu_vendor_paths_for_test(
    vendor_paths: impl IntoIterator<Item = PathBuf>,
) -> io::Result<(BigInt, Option<TpuVersion>)> {
    scan_tpu_vendor_paths(vendor_paths)
}

/// Returns the number of TPU chips and the last recognized PCI device ID.
pub fn num_available_tpu_chips_and_device_id() -> io::Result<(BigInt, Option<TpuVersion>)> {
    let vendor_paths = match fs::read_dir("/sys/bus/pci/devices") {
        Ok(entries) => entries
            .filter_map(Result::ok)
            .map(|entry| entry.path().join("vendor"))
            // This is the glob materialization boundary.  Once a path has
            // been yielded, a later read failure must propagate from the
            // scanner instead of being mistaken for a glob miss.
            .filter(|path| path.exists())
            .collect::<Vec<_>>(),
        Err(_) => Vec::new(),
    };
    scan_tpu_vendor_paths(vendor_paths)
}

/// Returns whether a known NVIDIA device node is visible.
pub fn has_visible_nvidia_gpu() -> bool {
    NVIDIA_GPU_DEVICES
        .iter()
        .any(|path| Path::new(path).exists())
}

/// Returns whether transparent huge pages are configured for `always`.
pub fn transparent_hugepages_enabled() -> io::Result<bool> {
    let path = Path::new("/sys/kernel/mm/transparent_hugepage/enabled");
    if !path.exists() {
        return Ok(false);
    }
    Ok(read_trimmed(path)? == "[always] madvise never")
}

fn simd_count(contents: &str) -> io::Result<Option<BigInt>> {
    const NEEDLE: &[u8] = b"simd_count";
    let bytes = contents.as_bytes();
    let mut offset = 0;
    while let Some(relative) = contents[offset..].find("simd_count") {
        let start = offset + relative;
        let end = start + NEEDLE.len();
        let before_is_word = contents[..start]
            .chars()
            .next_back()
            .is_some_and(is_word_char);
        let after_is_word = contents[end..].chars().next().is_some_and(is_word_char);
        if before_is_word || after_is_word {
            offset = end;
            continue;
        }

        let mut digits_start = end;
        while let Some(character) = contents[digits_start..].chars().next() {
            if !is_python_whitespace(character) {
                break;
            }
            digits_start += character.len_utf8();
        }
        let mut digits_end = digits_start;
        while digits_end < bytes.len() && bytes[digits_end].is_ascii_digit() {
            digits_end += 1;
        }
        if digits_end == digits_start
            || contents[digits_end..]
                .chars()
                .next()
                .is_some_and(is_word_char)
        {
            offset = end;
            continue;
        }
        if digits_end - digits_start > 4300 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "integer string conversion exceeds 4300 digits",
            ));
        }
        return BigInt::parse_bytes(&bytes[digits_start..digits_end], 10)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid decimal integer"))
            .map(Some);
    }
    Ok(None)
}

fn is_word_char(character: char) -> bool {
    character.is_alphanumeric() || character == '_'
}

/// Log severity used by the hardware probes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogLevel {
    /// Diagnostic detail, filtered by the default logger configuration.
    Debug,
    /// Probe failure that is visible when warnings are enabled.
    Warning,
}

/// Process-wide hook for integrating Rust probe diagnostics with the host logger.
pub type LogHandler = Arc<dyn Fn(LogLevel, &str) + Send + Sync + 'static>;

static LOG_HANDLER: OnceLock<Mutex<Option<LogHandler>>> = OnceLock::new();

fn log_handler() -> &'static Mutex<Option<LogHandler>> {
    LOG_HANDLER.get_or_init(|| Mutex::new(None))
}

/// Installs or clears the hardware-probe log hook.
pub fn set_log_handler(handler: Option<LogHandler>) {
    *log_handler().lock().expect("hardware log handler poisoned") = handler;
}

fn emit_log(level: LogLevel, message: impl std::fmt::Display) {
    let message = message.to_string();
    let handler = log_handler()
        .lock()
        .expect("hardware log handler poisoned")
        .clone();
    if let Some(handler) = handler {
        // Preserve the existing explicit sink as an embedding/test override.
        handler(level, &message);
        return;
    }
    let level = match level {
        LogLevel::Debug => logging_config::LogLevel::Debug,
        LogLevel::Warning => logging_config::LogLevel::Warning,
    };
    logging_config::emit_log("jax._src.hardware_utils", level, line!(), &message);
}

/// Emits a message through the configured hook for integration tests.
///
/// This is hidden from generated documentation because production probes call
/// the same private helper at their actual failure sites. It lets a Rust-only
/// integration test verify severity routing without depending on host KFD or
/// `/dev/shm` failure conditions.
#[doc(hidden)]
pub fn emit_log_for_test(level: LogLevel, message: &str) {
    emit_log(level, message);
}

fn count_amd_gpu_properties<I>(properties_paths: I, stop_at: Option<&BigInt>) -> BigInt
where
    I: IntoIterator<Item = PathBuf>,
{
    let mut gpu_count = BigInt::from(0_u8);
    for properties in properties_paths {
        if !properties.exists() {
            continue;
        }

        let result = (|| -> io::Result<Option<BigInt>> {
            let file_size = fs::metadata(&properties)?.len();
            if file_size == 0 || file_size > 16 * 1024 {
                return Ok(None);
            }
            let contents = fs::read_to_string(&properties)?;
            if !contents.is_ascii() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "KFD properties file is not ASCII",
                ));
            }
            simd_count(&contents)
        })();
        match result {
            Ok(Some(value)) if value > BigInt::from(0_u8) => {
                gpu_count += 1_u8;
                if stop_at.is_some_and(|limit| gpu_count >= *limit) {
                    return gpu_count;
                }
            }
            Ok(_) => {}
            Err(error) => emit_log(
                LogLevel::Debug,
                format_args!(
                    "Failed to read KFD node file '{}': {error}",
                    properties.display()
                ),
            ),
        }
    }

    gpu_count
}

/// Counts property files supplied in source traversal order for Rust-only
/// tests and filesystem adapters.
#[doc(hidden)]
pub fn scan_amd_gpu_properties_for_test(
    properties_paths: impl IntoIterator<Item = PathBuf>,
    stop_at: Option<BigInt>,
) -> BigInt {
    count_amd_gpu_properties(properties_paths, stop_at.as_ref())
}

/// Counts AMD GPUs represented by KFD topology nodes.
///
/// The returned `BigInt` preserves Python's unbounded integer result and its
/// `-1` outer-probe failure sentinel. A successful probe can stop at the
/// requested threshold. Presence of a KFD node does not prove HIP or PJRT
/// usability.
pub fn num_available_amd_gpus(stop_at: Option<BigInt>) -> BigInt {
    if Path::new("/dev/dxg").exists() {
        return BigInt::from(1_u8);
    }

    let nodes_path = Path::new("/sys/class/kfd/kfd/topology/nodes/");
    if !nodes_path.exists() {
        return BigInt::from(0_u8);
    }

    let entries = match fs::read_dir(nodes_path) {
        Ok(entries) => entries.collect::<Result<Vec<_>, _>>(),
        Err(error) => Err(error),
    };
    let entries = match entries {
        Ok(entries) => entries,
        Err(error) => {
            emit_log(
                LogLevel::Warning,
                format_args!("Failed to count AMD GPUs: {error}"),
            );
            return BigInt::from(-1_i8);
        }
    };
    count_amd_gpu_properties(
        entries
            .into_iter()
            .map(|node| node.path().join("properties")),
        stop_at.as_ref(),
    )
}

#[cfg(unix)]
fn statvfs_size_bytes(path: &Path) -> io::Result<u128> {
    use std::ffi::CString;
    use std::mem::MaybeUninit;
    use std::os::unix::ffi::OsStrExt;

    let path = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL"))?;
    let mut result = MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: `path` is a NUL-terminated C string and libc's statvfs binding
    // writes its platform-defined struct into the provided storage.
    let status = unsafe { libc::statvfs(path.as_ptr(), result.as_mut_ptr()) };
    if status != 0 {
        return Err(io::Error::last_os_error());
    }
    let result = unsafe { result.assume_init() };
    (result.f_blocks as u128)
        .checked_mul(result.f_frsize as u128)
        .ok_or_else(|| io::Error::other("statvfs size overflow"))
}

#[cfg(not(unix))]
fn statvfs_size_bytes(_path: &Path) -> io::Result<u128> {
    // Python's os.statvfs raises on targets without this operation; the
    // caller catches that exception, logs at debug level, and returns zero.
    // Keep that behavior instead of fabricating a platform-specific layout or
    // capacity value here.
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "statvfs adapter is unavailable on this target",
    ))
}

/// Returns `/dev/shm` capacity in MiB, or zero when it is absent/unreadable.
pub fn get_shm_size_in_mb() -> f64 {
    let path = Path::new("/dev/shm");
    if !path.exists() {
        return 0.0;
    }
    match statvfs_size_bytes(path) {
        Ok(bytes) => bytes as f64 / (1024.0 * 1024.0),
        Err(error) => {
            emit_log(
                LogLevel::Debug,
                format_args!("Failed to check /dev/shm size: {error}"),
            );
            0.0
        }
    }
}

/// Calls [`num_available_tpu_chips_and_device_id`] once.
#[macro_export]
macro_rules! num_available_tpu_chips_and_device_id {
    () => {{ $crate::_src::hardware_utils::num_available_tpu_chips_and_device_id() }};
}

/// Calls [`has_visible_nvidia_gpu`] once.
#[macro_export]
macro_rules! has_visible_nvidia_gpu {
    () => {{ $crate::_src::hardware_utils::has_visible_nvidia_gpu() }};
}

/// Calls [`transparent_hugepages_enabled`] once.
#[macro_export]
macro_rules! transparent_hugepages_enabled {
    () => {{ $crate::_src::hardware_utils::transparent_hugepages_enabled() }};
}

/// Calls [`num_available_amd_gpus`] once.
#[macro_export]
macro_rules! num_available_amd_gpus {
    ($stop_at:expr $(,)?) => {{ $crate::_src::hardware_utils::num_available_amd_gpus($stop_at) }};
}

/// Calls [`get_shm_size_in_mb`] once.
#[macro_export]
macro_rules! get_shm_size_in_mb {
    () => {{ $crate::_src::hardware_utils::get_shm_size_in_mb() }};
}
