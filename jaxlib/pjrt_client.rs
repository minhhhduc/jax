//! Direct PJRT client creation, ownership, and bounded device operations.
//!
//! This module binds the pinned client/device prefix through local hardware
//! IDs. It does not select a backend or reproduce the native plugin registry.

use core::ffi::{c_char, c_void};
use core::fmt;
use core::marker::PhantomData;
use core::mem::{align_of, offset_of, size_of};
use core::ptr::{self, NonNull};
use std::alloc::{Layout, alloc, dealloc};
use std::cell::Cell;
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::{Rc, Weak};
use std::sync::Arc;

use crate::pjrt_c_api::{PJRT_API_PREFIX_SIZE, PJRT_Api};
use crate::pjrt_error::{
    NativePjrtError, NativePjrtErrorCode, PJRT_Error, PJRT_Extension_Base, PjrtErrorApiError,
    PjrtErrorConversionError, PjrtKnownErrorCode, error_api,
};
use crate::pjrt_loader::PjrtApi;
use crate::pjrt_memory::{
    PJRT_Device_AddressableMemories_Args, PJRT_Device_DefaultMemory_Args, PJRT_Memory, PjrtMemory,
    PjrtMemoryInner,
};
use crate::pjrt_plugin::{
    PJRT_NAMED_VALUE_SIZE, PJRT_NamedValue, PJRT_NamedValue_Union, PjrtNamedValueInput,
    PjrtNamedValueValue,
};

mod client;
mod device;
mod raw;

pub use client::*;
pub(crate) use device::copy_bytes;
pub use device::*;
pub use raw::*;
