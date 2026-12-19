//! Port of `jax/experimental/thunky.py` (lazy thunk descriptor).

pub struct Thunk<T> {
    pub value: Option<T>,
}
