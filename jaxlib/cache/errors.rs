//! Cache error type and the cross-ABI callback error channel.

use std::cell::RefCell;
use std::fmt;

pub(crate) const OK: std::ffi::c_int = 0;
pub(crate) const NOT_FOUND: std::ffi::c_int = 1;
pub(crate) const CALLBACK_ERROR: std::ffi::c_int = -1;

thread_local! {
    static CALLBACK_ERRORS: RefCell<Vec<CacheError>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn push_callback_error(error: CacheError) {
    CALLBACK_ERRORS.with(|errors| errors.borrow_mut().push(error));
}

pub(crate) fn take_callback_error() -> Option<CacheError> {
    CALLBACK_ERRORS.with(|errors| errors.borrow_mut().pop())
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CacheError {
    Native(String),
    Callback(String),
    CallbackPanicked,
}
impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native(s) => write!(f, "native cache error: {s}"),
            Self::Callback(s) => write!(f, "cache callback error: {s}"),
            Self::CallbackPanicked => f.write_str("cache callback panicked"),
        }
    }
}
impl std::error::Error for CacheError {}
