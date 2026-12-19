//! Port of `jax/experimental/x64_context.py` (scoped `x64` mode toggle).

use std::cell::Cell;

thread_local! {
    static X64_ENABLED: Cell<bool> = const { Cell::new(false) };
}

/// Return whether thread-local `x64` mode is enabled in this scope.
pub fn is_x64_enabled() -> bool {
    X64_ENABLED.with(Cell::get)
}

/// Execute `f` with `x64` mode enabled (source `enable_x64`).
pub fn enable_x64<R>(f: impl FnOnce() -> R) -> R {
    let prev = X64_ENABLED.with(|c| c.replace(true));
    let out = f();
    X64_ENABLED.with(|c| c.set(prev));
    out
}

/// Execute `f` with `x64` mode disabled (source `disable_x64`).
pub fn disable_x64<R>(f: impl FnOnce() -> R) -> R {
    let prev = X64_ENABLED.with(|c| c.replace(false));
    let out = f();
    X64_ENABLED.with(|c| c.set(prev));
    out
}
