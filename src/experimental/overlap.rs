//! Port of `jax/experimental/overlap.py` (scoped overlap toggle).

use std::cell::Cell;

pub use crate::_src::program_order::ProgramOrderOptions;

/// Contract facade for `jax.experimental.overlap.program_order`.
pub fn program_order_options(
    enforce: bool,
    strict_in_out: (bool, bool),
    exclude_argnames: Vec<String>,
) -> Result<ProgramOrderOptions, &'static str> {
    ProgramOrderOptions::new(
        enforce,
        strict_in_out.0,
        strict_in_out.1,
        exclude_argnames,
    )
}

thread_local! {
    static OVERLAP_ENABLED: Cell<bool> = const { Cell::new(false) };
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OverlapOptions {
    pub enabled: bool,
}

pub struct OverlapGuard {
    prev: bool,
}

impl Drop for OverlapGuard {
    fn drop(&mut self) {
        OVERLAP_ENABLED.with(|c| c.set(self.prev));
    }
}

pub fn with_overlap(enabled: bool) -> OverlapGuard {
    let prev = OVERLAP_ENABLED.with(|c| {
        let p = c.get();
        c.set(enabled);
        p
    });
    OverlapGuard { prev }
}

pub fn is_overlap_enabled() -> bool {
    OVERLAP_ENABLED.with(Cell::get)
}
