//! Port of `jax/_src/callback.py` (pure/io callback options).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallbackKind {
    Pure,
    Io,
    Debug,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallbackSpec {
    pub kind: CallbackKind,
    pub ordered: bool,
    pub vmap_method: Option<String>,
}

impl CallbackSpec {
    pub fn pure(vmap_method: Option<String>) -> Self {
        Self {
            kind: CallbackKind::Pure,
            ordered: false,
            vmap_method,
        }
    }

    pub fn io(ordered: bool, vmap_method: Option<String>) -> Self {
        Self {
            kind: CallbackKind::Io,
            ordered,
            vmap_method,
        }
    }
}
