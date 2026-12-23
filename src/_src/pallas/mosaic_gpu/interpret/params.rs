//! Source translation of `jax/_src/pallas/mosaic_gpu/interpret/params.py`.

use std::cell::RefCell;
use std::sync::{Mutex, OnceLock};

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

static GLOBAL_GPU_INTERPRET_PARAMS: OnceLock<Mutex<Option<InterpretGPUParams>>> = OnceLock::new();

thread_local! {
    static LOCAL_GPU_INTERPRET_PARAMS: RefCell<Option<InterpretGPUParams>> = const { RefCell::new(None) };
}

fn global_params_lock() -> &'static Mutex<Option<InterpretGPUParams>> {
    GLOBAL_GPU_INTERPRET_PARAMS.get_or_init(|| Mutex::new(None))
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

/// Source `get_interpret_effects`: GPU callbacks are ordered I/O effects.
pub const INTERPRET_EFFECTS: &[&str] = &["ordered_io"];

pub fn get_interpret_effects() -> &'static [&'static str] {
    INTERPRET_EFFECTS
}

/// Runs a closure under the thread-local GPU interpret parameters.
pub fn force_gpu_interpret_mode<R>(params: InterpretGPUParams, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<InterpretGPUParams>);
    impl Drop for Restore {
        fn drop(&mut self) {
            LOCAL_GPU_INTERPRET_PARAMS.with(|cell| {
                cell.replace(self.0.take());
            });
        }
    }

    let previous = LOCAL_GPU_INTERPRET_PARAMS.with(|cell| cell.replace(Some(params)));
    let _restore = Restore(previous);
    f()
}

/// Sets the process-wide default used when no thread-local override exists.
pub fn set_gpu_interpret_mode(params: InterpretGPUParams) {
    *global_params_lock().lock().unwrap() = Some(params);
}

pub fn current_gpu_interpret_mode() -> Option<InterpretGPUParams> {
    LOCAL_GPU_INTERPRET_PARAMS.with(|cell| {
        cell.borrow()
            .clone()
            .or_else(|| global_params_lock().lock().unwrap().clone())
    })
}
