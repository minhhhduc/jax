//! Frontend contracts from `jax/_src/test_multiprocess.py`.

use std::net::TcpListener;

use crate::_src::core::{SourceError, SourceErrorClass};
use crate::_src::hardware_utils::TpuVersion;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiprocessTestConfig {
    pub num_processes: usize,
    pub process_id: usize,
}

impl MultiprocessTestConfig {
    pub fn new(num_processes: usize, process_id: usize) -> Result<Self, SourceError> {
        if num_processes == 0 {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "num_processes must be positive",
            ));
        }
        if process_id >= num_processes {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "process_id must be less than num_processes",
            ));
        }
        Ok(Self {
            num_processes,
            process_id,
        })
    }

    pub fn single_process() -> Self {
        Self {
            num_processes: 1,
            process_id: 0,
        }
    }
}

/// Values backing the source multiprocess test flags.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MultiprocessTestOptions {
    pub num_processes: Option<usize>,
    pub gpus_per_process: usize,
    pub tpu_chips_per_process: usize,
    pub cpu_collectives_implementation: String,
    pub extra_test_args: Vec<String>,
    pub worker_id: i32,
    pub controller_address: String,
    pub device_ids: Option<Vec<usize>>,
    pub enable_megascale: bool,
    pub heartbeat_timeout: u64,
    pub shutdown_timeout: u64,
    pub barrier_timeout: u64,
    pub initialization_timeout: u64,
    pub dump_hlo: bool,
}

impl Default for MultiprocessTestOptions {
    fn default() -> Self {
        Self {
            num_processes: None,
            gpus_per_process: 0,
            tpu_chips_per_process: 0,
            cpu_collectives_implementation: String::new(),
            extra_test_args: Vec::new(),
            worker_id: -1,
            controller_address: String::new(),
            device_ids: None,
            enable_megascale: false,
            heartbeat_timeout: 30,
            shutdown_timeout: 30,
            barrier_timeout: 120,
            initialization_timeout: 60,
            dump_hlo: false,
        }
    }
}

impl MultiprocessTestOptions {
    pub fn validate(&self) -> Result<(), SourceError> {
        if self.num_processes == Some(0) {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "num_processes must be set and greater than 0",
            ));
        }
        if self.worker_id < -1 {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "multiprocess_test_worker_id must be -1 or non-negative",
            ));
        }
        Ok(())
    }
}

/// Source `_get_tpu_bounds`; only descriptor construction is ported.
pub fn get_tpu_bounds(
    tpu_version: Option<TpuVersion>,
    num_tpu_chips: usize,
    tpu_chips_per_process: usize,
) -> Result<(String, String), SourceError> {
    if tpu_chips_per_process == 0 || num_tpu_chips == 0 {
        return Ok((String::new(), String::new()));
    }
    let invalid = |message: String| Err(SourceError::new(SourceErrorClass::ValueError, message));
    match num_tpu_chips {
        1 => {
            if tpu_chips_per_process == 1 {
                Ok(("1,1,1".into(), "1,1,1".into()))
            } else {
                invalid(format!(
                    "tpu_chips_per_process must be 1 when num_tpu_chips is 1, got {tpu_chips_per_process}"
                ))
            }
        }
        2 => match tpu_chips_per_process {
            1 if matches!(tpu_version, Some(TpuVersion::tpu8t | TpuVersion::v5p)) => {
                Ok(("1,2,1".into(), "1,1,1".into()))
            }
            1 => Ok(("2,1,1".into(), "1,1,1".into())),
            2 if matches!(tpu_version, Some(TpuVersion::tpu8t | TpuVersion::v5p)) => {
                Ok(("1,1,1".into(), "1,2,1".into()))
            }
            2 => Ok(("1,1,1".into(), "2,1,1".into())),
            value => invalid(format!(
                "Invalid tpu_chips_per_process {value} for 2 TPU chips"
            )),
        },
        4 if tpu_version == Some(TpuVersion::tpu8i) => match tpu_chips_per_process {
            1 => Ok(("4,1,1".into(), "1,1,1".into())),
            2 => Ok(("2,1,1".into(), "2,1,1".into())),
            4 => Ok(("1,1,1".into(), "4,1,1".into())),
            value => invalid(format!(
                "Invalid tpu_chips_per_process {value} for 4 chips on tpu8i"
            )),
        },
        4 => match tpu_chips_per_process {
            1 => Ok(("2,2,1".into(), "1,1,1".into())),
            2 => Ok(("2,1,1".into(), "1,2,1".into())),
            4 => Ok(("1,1,1".into(), "2,2,1".into())),
            value => invalid(format!(
                "Invalid tpu_chips_per_process {value} for 4 TPU chips"
            )),
        },
        8 if tpu_version == Some(TpuVersion::v6e) => match tpu_chips_per_process {
            1 => Ok(("2,4,1".into(), "1,1,1".into())),
            4 => Ok(("1,2,1".into(), "2,2,1".into())),
            8 => Ok(("1,1,1".into(), "2,4,1".into())),
            value => invalid(format!(
                "Invalid tpu_chips_per_process {value} for 8 chips on v6e"
            )),
        },
        8 if matches!(tpu_version, Some(TpuVersion::v4 | TpuVersion::tpu7x)) => {
            match tpu_chips_per_process {
                1 => Ok(("2,2,2".into(), "1,1,1".into())),
                4 => Ok(("1,1,2".into(), "2,2,1".into())),
                8 => Ok(("1,1,1".into(), "2,2,2".into())),
                value => invalid(format!(
                    "Invalid tpu_chips_per_process {value} for 8 chips on {tpu_version:?}"
                )),
            }
        }
        8 => match tpu_chips_per_process {
            1 => Ok(("4,2,1".into(), "1,1,1".into())),
            4 => Ok(("2,1,1".into(), "2,2,1".into())),
            8 => Ok(("1,1,1".into(), "4,2,1".into())),
            value => invalid(format!(
                "Invalid tpu_chips_per_process {value} for 8 TPU chips"
            )),
        },
        value => invalid(format!("Invalid number of TPU chips {value}")),
    }
}

/// Allocate a local descriptor port; worker orchestration stays native-owned.
pub fn pick_unused_port() -> Result<u16, SourceError> {
    TcpListener::bind(("127.0.0.1", 0))
        .and_then(|listener| listener.local_addr())
        .map(|address| address.port())
        .map_err(|error| SourceError::new(SourceErrorClass::RuntimeError, error.to_string()))
}

pub const fn multiprocess_supported_on_current_platform() -> bool {
    !cfg!(windows)
}
