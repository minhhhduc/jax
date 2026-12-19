//! Port of `jax/experimental/thunky.py` (lazy thunk container).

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
