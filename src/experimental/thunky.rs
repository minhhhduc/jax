//! Port of `jax/experimental/thunky.py` (lazy thunk container).

pub const THUNKY_EXPORTS: &[&str] = &[
    "all_gather", "all_reduce", "all_to_all", "async_done", "async_start", "call_jax",
    "collective_group", "collective_permute", "cond", "copy", "custom_call", "jit",
    "memset", "memzero", "ptx_kernel", "reduce_scatter", "switch", "while_loop",
];

pub fn has_thunky_export(name: &str) -> bool {
    THUNKY_EXPORTS.contains(&name)
}

pub struct Thunk<T> {
    pub value: Option<T>,
}

impl<T> Thunk<T> {
    pub fn empty() -> Self {
        Self { value: None }
    }

    pub fn get_or_init<F: FnOnce() -> T>(&mut self, init: F) -> &T {
        self.value.get_or_insert_with(init)
    }

    pub fn is_initialized(&self) -> bool {
        self.value.is_some()
    }

    pub fn take(&mut self) -> Option<T> {
        self.value.take()
    }
}
