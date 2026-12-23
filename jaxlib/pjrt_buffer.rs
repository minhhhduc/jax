//! Direct bindings for the ownership and metadata operations on a PJRT buffer.
//!
//! A buffer is tied to its creating client.  The client retains the loader/API
//! lease and the buffer retains the client handle, so neither the API table nor
//! the native client can be destroyed while a buffer is live.  This module
//! intentionally exposes no `Send` or `Sync` implementation: the pinned header
//! does not establish thread-safe access to a buffer handle.

mod owned;
mod raw;

pub(crate) use owned::copy_i64_output;
pub use owned::*;
pub(crate) use raw::PjrtBufferOperations;
pub use raw::*;

use core::fmt;

use crate::pjrt_client::PjrtClientError;
use crate::pjrt_event::PjrtEventError;
#[derive(Debug)]
pub enum PjrtBufferError {
    Api(PjrtBufferApiError),
    Client(PjrtClientError),
    Event(PjrtEventError),
    NullBuffer,
    Deleted {
        operation: &'static str,
    },
    InvalidElementType {
        raw: i32,
    },
    InvalidOutput {
        operation: &'static str,
        detail: &'static str,
    },
    InvalidInput {
        operation: &'static str,
        detail: &'static str,
    },
}

impl fmt::Display for PjrtBufferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Api(error) => error.fmt(f),
            Self::Client(error) => error.fmt(f),
            Self::Event(error) => error.fmt(f),
            Self::NullBuffer => f.write_str("PJRT buffer pointer is null"),
            Self::Deleted { operation } => {
                write!(f, "PJRT buffer is deleted; {operation} is unavailable")
            }
            Self::InvalidElementType { raw } => {
                write!(f, "PJRT buffer returned unknown element type {raw}")
            }
            Self::InvalidOutput { operation, detail } => {
                write!(f, "PJRT {operation} returned malformed output: {detail}")
            }
            Self::InvalidInput { operation, detail } => {
                write!(f, "PJRT {operation} received invalid input: {detail}")
            }
        }
    }
}

impl std::error::Error for PjrtBufferError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Api(error) => Some(error),
            Self::Client(error) => Some(error),
            Self::Event(error) => Some(error),
            _ => None,
        }
    }
}

impl From<PjrtClientError> for PjrtBufferError {
    fn from(error: PjrtClientError) -> Self {
        Self::Client(error)
    }
}

impl From<PjrtEventError> for PjrtBufferError {
    fn from(error: PjrtEventError) -> Self {
        Self::Event(error)
    }
}
