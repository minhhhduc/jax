//! Port of `jax/experimental/overlap.py` (scoped overlap toggle).

use std::cell::Cell;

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
