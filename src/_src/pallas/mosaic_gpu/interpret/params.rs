//! Source translation of `jax/_src/pallas/mosaic_gpu/interpret/params.py`.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
pub use crate::_src::pallas::mosaic::interpret::params::{
    LoggingMode, OnRace, SharedInterpretParams,
};

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

/// Exact translation of `InterpretGPUParams`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterpretGPUParams {
    pub shared: SharedInterpretParams,
    pub num_tma_threads_per_device: usize,
    pub logging_mode: Option<LoggingMode>,
    pub inline_mgpu: String,
}

impl Default for InterpretGPUParams {
    fn default() -> Self {
        Self {
            shared: SharedInterpretParams::default(),
            num_tma_threads_per_device: 5,
            logging_mode: None,
            inline_mgpu: "error".to_owned(),
        }
    }
}

impl InterpretGPUParams {
    /// Validates GPU interpret parameters matching `InterpretGPUParams.__post_init__`.
    pub fn validate(&self) -> Result<(), CoreIrError> {
        self.shared.validate()?;
        if let Some(vcs) = self.shared.vector_clock_size {
            return Err(value_error(format!(
                "`vector_clock_size` must be `None` for GPU interpret mode, but got {vcs}."
            )));
        }
        if self.num_tma_threads_per_device < 1 {
            return Err(value_error(format!(
                "Number of TMA threads per device must be at least 1, but got {}.",
                self.num_tma_threads_per_device
            )));
        }
        Ok(())
    }
}
