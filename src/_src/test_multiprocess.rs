//! Port of `jax/_src/test_multiprocess.py` (multi-process test harness config).

use crate::_src::core::{SourceError, SourceErrorClass};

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
