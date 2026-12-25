//! Port of `jax/experimental/thunky.py` (lazy thunk container).

pub const THUNKY_EXPORTS: &[&str] = &[
    "all_gather", "all_gather_p", "all_reduce", "all_reduce_p", "all_to_all", "all_to_all_p",
    "async_done", "async_done_p", "async_start", "async_start_p", "call_jax", "call_jax_p",
    "call_thunky_p", "collective_group", "collective_group_p", "collective_permute",
    "collective_permute_p", "cond", "cond_p", "copy", "copy_p", "custom_call", "custom_call_p",
    "jit", "memset", "memset_p", "memzero", "memzero_p", "ptx_kernel", "ptx_kernel_p",
    "reduce_scatter", "reduce_scatter_p", "switch", "while_loop", "while_p",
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
