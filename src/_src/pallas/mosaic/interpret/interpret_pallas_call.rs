//! Source translation of `jax/_src/pallas/mosaic/interpret/interpret_pallas_call.py`
//! (`InterpretModeState`, `reset_tpu_interpret_mode_state`, and `force_tpu_interpret_mode`).

use std::cell::RefCell;
use std::sync::{Mutex, OnceLock};

use crate::_src::pallas::mosaic::interpret::params::InterpretParams;
use crate::_src::pallas::mosaic::interpret::utils::Counter;

static GLOBAL_INTERPRET_PARAMS: OnceLock<Mutex<Option<InterpretParams>>> = OnceLock::new();
static GLOBAL_DMA_COUNTER: OnceLock<Mutex<Option<Counter>>> = OnceLock::new();

thread_local! {
    static LOCAL_INTERPRET_PARAMS: RefCell<Option<InterpretParams>> = const { RefCell::new(None) };
}

fn global_params_lock() -> &'static Mutex<Option<InterpretParams>> {
    GLOBAL_INTERPRET_PARAMS.get_or_init(|| Mutex::new(None))
}

fn global_dma_counter_lock() -> &'static Mutex<Option<Counter>> {
    GLOBAL_DMA_COUNTER.get_or_init(|| Mutex::new(None))
}

/// Resets global shared state used by TPU interpret mode.
pub fn reset_tpu_interpret_mode_state() {
    *global_dma_counter_lock().lock().unwrap() = None;
}

/// Sets the global default TPU interpret mode parameters.
pub fn set_tpu_interpret_mode(params: Option<InterpretParams>) {
    *global_params_lock().lock().unwrap() = params;
}

/// Returns the active thread-local or global TPU interpret mode parameters.
pub fn current_tpu_interpret_mode() -> Option<InterpretParams> {
    LOCAL_INTERPRET_PARAMS.with(|cell| {
        cell.borrow()
            .clone()
            .or_else(|| global_params_lock().lock().unwrap().clone())
    })
}

/// Runs `f` with thread-local TPU interpret mode forced to `params`, restoring on exit.
pub fn force_tpu_interpret_mode<R>(params: InterpretParams, f: impl FnOnce() -> R) -> R {
    let prev = LOCAL_INTERPRET_PARAMS.with(|cell| cell.replace(Some(params)));
    let result = f();
    LOCAL_INTERPRET_PARAMS.with(|cell| cell.replace(prev));
    result
}
