//! Port of `jax/_src/thunky/thunky.py` (thunk execution marker).

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ThunkOptions {
    pub eager: bool,
}
