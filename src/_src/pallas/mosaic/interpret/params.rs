//! Exact translation of `jax/_src/pallas/mosaic/interpret/params.py`.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const MODULE_NAME: &str = "params";

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Bitflag enum matching `LoggingMode`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoggingMode(pub u8);

impl LoggingMode {
    pub const BARRIER: Self = Self(1 << 0);
    pub const SEMAPHORE: Self = Self(1 << 1);
    pub const SHARED_MEMORY: Self = Self(1 << 2);

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnRace {
    Raise,
    Warn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutOfBoundsReads {
    Raise,
    Uninitialized,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UninitializedMemory {
    Nan,
    Zero,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmaExecutionMode {
    Eager,
    OnWait,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferBounds {
    Logical,
    Padded,
}

/// Exact translation of `SharedInterpretParams`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedInterpretParams {
    pub detect_races: bool,
    pub on_race: OnRace,
    pub out_of_bounds_reads: OutOfBoundsReads,
    pub skip_floating_point_ops: bool,
    pub uninitialized_memory: UninitializedMemory,
    pub num_cores_or_threads: usize,
    pub vector_clock_size: Option<usize>,
    pub logging_mode: Option<LoggingMode>,
}

impl Default for SharedInterpretParams {
    fn default() -> Self {
        Self {
            detect_races: false,
            on_race: OnRace::Raise,
            out_of_bounds_reads: OutOfBoundsReads::Raise,
            skip_floating_point_ops: false,
            uninitialized_memory: UninitializedMemory::Nan,
            num_cores_or_threads: 1,
            vector_clock_size: None,
            logging_mode: None,
        }
    }
}

impl SharedInterpretParams {
    pub fn validate(&self) -> Result<(), CoreIrError> {
        if self.num_cores_or_threads < 1 {
            return Err(value_error(format!(
                "Number of cores or threads must be at least 1, but got {}.",
                self.num_cores_or_threads
            )));
        }
        if let Some(vcs) = self.vector_clock_size
            && vcs < 1
        {
            return Err(value_error(format!(
                "Vector clock size must be at least 1, but got {vcs}."
            )));
        }
        Ok(())
    }

    pub fn get_vector_clock_size(&self, num_devices: usize) -> Result<usize, CoreIrError> {
        let total = num_devices
            .checked_mul(self.num_cores_or_threads)
            .ok_or_else(|| value_error("total number of cores/threads exceeds usize"))?;
        if let Some(vcs) = self.vector_clock_size {
            if total >= vcs {
                return Err(value_error(format!(
                    "Vector clock size ({vcs}) must be greater than the total number of cores/threads ({total})."
                )));
            }
            Ok(vcs)
        } else {
            total
                .checked_mul(2)
                .ok_or_else(|| value_error("default vector clock size exceeds usize"))
        }
    }
}

/// Exact translation of `InterpretParams`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterpretParams {
    pub shared: SharedInterpretParams,
    pub dma_execution_mode: DmaExecutionMode,
    pub random_seed: Option<u64>,
    pub allow_hbm_allocation_in_run_scoped: bool,
    pub buffer_bounds: BufferBounds,
}

impl Default for InterpretParams {
    fn default() -> Self {
        Self {
            shared: SharedInterpretParams::default(),
            dma_execution_mode: DmaExecutionMode::OnWait,
            random_seed: None,
            allow_hbm_allocation_in_run_scoped: false,
            buffer_bounds: BufferBounds::Logical,
        }
    }
}

impl InterpretParams {
    pub fn num_cores_per_device(&self) -> usize {
        self.shared.num_cores_or_threads
    }
}
