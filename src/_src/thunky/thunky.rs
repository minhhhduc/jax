//! Port of `jax/_src/thunky/thunky.py` (thunk execution marker and helper).

use std::sync::OnceLock;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ThunkOptions {
    pub eager: bool,
}

/// Lazily initialized value wrapper for thunked computations.
#[derive(Debug)]
pub struct LazyThunk<T> {
    cell: OnceLock<T>,
}

impl<T> Default for LazyThunk<T> {
    fn default() -> Self {
        Self {
            cell: OnceLock::new(),
        }
    }
}

impl<T> LazyThunk<T> {
    pub const fn new() -> Self {
        Self {
            cell: OnceLock::new(),
        }
    }

    pub fn is_initialized(&self) -> bool {
        self.cell.get().is_some()
    }

    pub fn get_or_init<F: FnOnce() -> T>(&self, f: F) -> &T {
        self.cell.get_or_init(f)
    }
}

impl<T: Clone> LazyThunk<T> {
    pub fn get_cloned(&self) -> Option<T> {
        self.cell.get().cloned()
    }
}
