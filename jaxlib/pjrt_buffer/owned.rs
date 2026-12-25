//! Owned PJRT buffer and host-transfer operations.

use core::ffi::c_void;
use core::fmt;
use core::ptr::{self, NonNull};
use std::sync::{Arc, OnceLock, RwLock};

use crate::pjrt_client::{PJRT_Device, PjrtClient, PjrtClientSlot, PjrtDevice};
use crate::pjrt_event::PjrtEvent;

use super::PjrtBufferError;
use super::raw::*;

struct PjrtBufferInner {
    client: PjrtClient,
    operations: PjrtBufferOperations,
    buffer: RwLock<Option<NonNull<PJRT_Buffer>>>,
    cached_device: OnceLock<PjrtDevice>,
}

// SAFETY: `client` is `Send + Sync`; `operations` is an immutable table of C
// function pointers owned by `client`'s API lease; `buffer` is protected by
// `RwLock` (read guard across single native calls, write guard in `delete()`,
// exclusive `&mut self` in `Drop` destroy). XLA PJRT buffer operations are
// thread-safe.
unsafe impl Send for PjrtBufferInner {}
unsafe impl Sync for PjrtBufferInner {}

/// A thread-safe, reference-counted handle to a native PJRT buffer.
#[derive(Clone)]
pub struct PjrtBuffer {
    inner: Arc<PjrtBufferInner>,
}

impl fmt::Debug for PjrtBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtBuffer")
            .field("buffer", &self.as_ptr())
            .finish_non_exhaustive()
    }
}

impl PjrtBuffer {
    pub(crate) fn bind_operations(
        client: &PjrtClient,
    ) -> Result<PjrtBufferOperations, PjrtBufferError> {
        bind_buffer_operations(client.api_view())
    }

    /// Adopt a buffer returned by the same native client.
    ///
    /// # Safety
    ///
    /// `buffer` must be a live PJRT buffer owned by `client`, must not already
    /// be owned by another Rust handle, and must remain valid until this handle
    /// destroys it. Ownership transfers to the returned handle only on `Ok`;
    /// on `Err`, the caller retains ownership of the raw pointer. The native
    /// implementation must not unwind through PJRT.
    pub unsafe fn from_raw(
        client: &PjrtClient,
        buffer: *mut PJRT_Buffer,
    ) -> Result<Self, PjrtBufferError> {
        let buffer = NonNull::new(buffer).ok_or(PjrtBufferError::NullBuffer)?;
        let operations = Self::bind_operations(client)?;
        // SAFETY: The operation set was validated against the client's live
        // API table and the raw ownership contract is forwarded.
        unsafe { Self::from_raw_with_operations(client, buffer.as_ptr(), operations) }
    }

    pub(crate) unsafe fn from_raw_with_operations(
        client: &PjrtClient,
        buffer: *mut PJRT_Buffer,
        operations: PjrtBufferOperations,
    ) -> Result<Self, PjrtBufferError> {
        let buffer = NonNull::new(buffer).ok_or(PjrtBufferError::NullBuffer)?;
        Ok(Self {
            inner: Arc::new(PjrtBufferInner {
                client: client.clone_handle(),
                operations,
                buffer: RwLock::new(Some(buffer)),
                cached_device: OnceLock::new(),
            }),
        })
    }

    fn clone_handle(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }

    /// Destroy a native buffer that could not be adopted into a Rust handle.
    /// The operation set must already have been validated for `client`.
    pub(crate) unsafe fn destroy_raw_with_operations(
        client: &PjrtClient,
        buffer: *mut PJRT_Buffer,
        operations: PjrtBufferOperations,
    ) {
        let mut args = PJRT_Buffer_Destroy_Args {
            struct_size: PJRT_BUFFER_DESTROY_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer,
        };
        // SAFETY: The caller supplies a live buffer returned by this client's
        // API and the operation set was validated before the allocation.
        let raw = unsafe { (operations.destroy)(&mut args) };
        if let Err(error) = client.convert_operation_result(raw) {
            fatal_buffer_destroy(PjrtBufferError::Client(error));
        }
    }

    pub fn as_ptr(&self) -> *mut PJRT_Buffer {
        self.inner
            .buffer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .map_or(ptr::null_mut(), NonNull::as_ptr)
    }

    pub fn destroy(self) {
        drop(self);
    }

    pub fn element_type(&self) -> Result<PjrtBufferType, PjrtBufferError> {
        self.ensure_live("buffer_element_type")?;
        let guard = self
            .inner
            .buffer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut args = PJRT_Buffer_ElementType_Args {
            struct_size: PJRT_BUFFER_ELEMENT_TYPE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: guard.map_or(ptr::null_mut(), NonNull::as_ptr),
            element_type: -1,
        };
        self.inner.client.call_operation(
            self.inner.operations.element_type,
            &mut args,
            "buffer_element_type",
        )?;
        PjrtBufferType::from_raw(args.element_type)
    }

    pub fn dimensions(&self) -> Result<Vec<i64>, PjrtBufferError> {
        self.ensure_live("buffer_dimensions")?;
        let guard = self
            .inner
            .buffer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut args = PJRT_Buffer_Dimensions_Args {
            struct_size: PJRT_BUFFER_DIMENSIONS_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: guard.map_or(ptr::null_mut(), NonNull::as_ptr),
            dims: ptr::null(),
            num_dims: 0,
        };
        self.inner.client.call_operation(
            self.inner.operations.dimensions,
            &mut args,
            "buffer_dimensions",
        )?;
        drop(guard);
        copy_i64_output(args.dims, args.num_dims, "buffer_dimensions")
    }

    pub fn on_device_size_in_bytes(&self) -> Result<usize, PjrtBufferError> {
        self.ensure_live("buffer_on_device_size_in_bytes")?;
        let guard = self
            .inner
            .buffer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut args = PJRT_Buffer_OnDeviceSizeInBytes_Args {
            struct_size: PJRT_BUFFER_ON_DEVICE_SIZE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: guard.map_or(ptr::null_mut(), NonNull::as_ptr),
            on_device_size_in_bytes: 0,
        };
        self.inner.client.call_operation(
            self.inner.operations.on_device_size_in_bytes,
            &mut args,
            "buffer_on_device_size_in_bytes",
        )?;
        Ok(args.on_device_size_in_bytes)
    }

    fn is_deleted_raw(&self, buffer: *mut PJRT_Buffer) -> Result<bool, PjrtBufferError> {
        let mut args = PJRT_Buffer_IsDeleted_Args {
            struct_size: PJRT_BUFFER_IS_DELETED_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer,
            is_deleted: 0,
        };
        self.inner.client.call_operation(
            self.inner.operations.is_deleted,
            &mut args,
            "buffer_is_deleted",
        )?;
        match args.is_deleted {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(PjrtBufferError::InvalidOutput {
                operation: "buffer_is_deleted",
                detail: "boolean output is neither 0 nor 1",
            }),
        }
    }

    pub fn delete(&self) -> Result<(), PjrtBufferError> {
        let guard = self
            .inner
            .buffer
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let buffer = guard.map_or(ptr::null_mut(), NonNull::as_ptr);
        if self.is_deleted_raw(buffer)? {
            return Ok(());
        }
        let mut args = PJRT_Buffer_Delete_Args {
            struct_size: PJRT_BUFFER_DELETE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer,
        };
        self.inner.client.call_operation(
            self.inner.operations.delete,
            &mut args,
            "buffer_delete",
        )?;
        Ok(())
    }

    /// Return the native event that signals this buffer's readiness.
    ///
    /// Unlike metadata access, the PJRT contract permits this operation after
    /// deletion; the returned event then reports the native terminal status.
    pub fn ready_event(&self) -> Result<PjrtEvent, PjrtBufferError> {
        let event_operations = self.inner.client.event_operations()?;
        let operation = require_optional_slot(
            self.inner.operations.ready_event,
            PjrtBufferSlot::ReadyEvent,
            PJRT_BUFFER_READY_EVENT_SLOT_OFFSET,
        )?;
        let guard = self
            .inner
            .buffer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut args = PJRT_Buffer_ReadyEvent_Args {
            struct_size: PJRT_BUFFER_READY_EVENT_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: guard.map_or(ptr::null_mut(), NonNull::as_ptr),
            event: ptr::null_mut(),
        };
        self.inner
            .client
            .call_operation(operation, &mut args, "buffer_ready_event")?;
        drop(guard);
        let event = NonNull::new(args.event).ok_or(PjrtBufferError::InvalidOutput {
            operation: "buffer_ready_event",
            detail: "null event output",
        })?;
        // SAFETY: Event slots were validated before the native call, and the
        // returned pointer is transferred into the event handle on success.
        unsafe {
            PjrtEvent::from_raw_with_operations(
                &self.inner.client,
                event.as_ptr(),
                event_operations,
            )
        }
        .map_err(Into::into)
    }

    pub fn is_on_cpu(&self) -> Result<bool, PjrtBufferError> {
        self.ensure_live("buffer_is_on_cpu")?;
        let operation = require_optional_slot(
            self.inner.operations.is_on_cpu,
            PjrtBufferSlot::IsOnCpu,
            PJRT_BUFFER_IS_ON_CPU_SLOT_OFFSET,
        )?;
        let guard = self
            .inner
            .buffer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut args = PJRT_Buffer_IsOnCpu_Args {
            struct_size: PJRT_BUFFER_IS_ON_CPU_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: guard.map_or(ptr::null_mut(), NonNull::as_ptr),
            is_on_cpu: 0,
        };
        self.inner
            .client
            .call_operation(operation, &mut args, "buffer_is_on_cpu")?;
        drop(guard);
        match args.is_on_cpu {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(PjrtBufferError::InvalidOutput {
                operation: "buffer_is_on_cpu",
                detail: "boolean output is neither 0 nor 1",
            }),
        }
    }

    pub fn device(&self) -> Result<PjrtDevice, PjrtBufferError> {
        self.ensure_live("buffer_device")?;
        if let Some(device) = self.inner.cached_device.get() {
            return Ok(device.clone());
        }
        let operation = require_optional_slot(
            self.inner.operations.device,
            PjrtBufferSlot::Device,
            PJRT_BUFFER_DEVICE_SLOT_OFFSET,
        )?;
        let guard = self
            .inner
            .buffer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut args = PJRT_Buffer_Device_Args {
            struct_size: PJRT_BUFFER_DEVICE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: guard.map_or(ptr::null_mut(), NonNull::as_ptr),
            device: ptr::null_mut(),
        };
        self.inner
            .client
            .call_operation(operation, &mut args, "buffer_device")?;
        drop(guard);
        let device = self
            .inner
            .client
            .device_from_raw_handle(args.device, "buffer_device")
            .map_err(PjrtBufferError::from)?;
        let _ = self.inner.cached_device.set(device.clone());
        Ok(device)
    }

    /// Asynchronously copy this buffer to a device owned by the same PJRT
    /// client and adopt the returned destination buffer.
    ///
    /// # Safety
    ///
    /// `dst_device` must be a live `PJRT_Device` from this buffer's client,
    /// and both native objects/API callbacks must remain valid for the
    /// operation. The raw adapter does not retain the destination device or
    /// prove client identity; the caller must uphold the pinned same-client
    /// contract. On native error, output fields are ignored. On success, the
    /// returned destination buffer is owned by the result and retains this
    /// buffer's client/API lease.
    pub unsafe fn copy_to_device_raw(
        &self,
        dst_device: *mut PJRT_Device,
    ) -> Result<PjrtBuffer, PjrtBufferError> {
        self.ensure_live("buffer_copy_to_device")?;
        if dst_device.is_null() {
            return Err(PjrtBufferError::InvalidInput {
                operation: "buffer_copy_to_device",
                detail: "null destination device pointer",
            });
        }
        let operation = require_optional_slot(
            self.inner.operations.copy_to_device,
            PjrtBufferSlot::CopyToDevice,
            PJRT_BUFFER_COPY_TO_DEVICE_SLOT_OFFSET,
        )?;
        let guard = self
            .inner
            .buffer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut args = PJRT_Buffer_CopyToDevice_Args {
            struct_size: PJRT_BUFFER_COPY_TO_DEVICE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: guard.map_or(ptr::null_mut(), NonNull::as_ptr),
            dst_device,
            dst_buffer: ptr::null_mut(),
        };
        let result =
            self.inner
                .client
                .call_operation(operation, &mut args, "buffer_copy_to_device");
        drop(guard);
        if let Err(error) = result {
            // PJRT does not transfer output ownership on native failure.
            return Err(PjrtBufferError::Client(error));
        }
        let buffer = NonNull::new(args.dst_buffer).ok_or(PjrtBufferError::InvalidOutput {
            operation: "buffer_copy_to_device",
            detail: "successful copy returned a null destination buffer",
        })?;
        // SAFETY: The same-client contract and destroy slot were established
        // when this source buffer was adopted; success transfers the output.
        unsafe {
            Self::from_raw_with_operations(
                &self.inner.client,
                buffer.as_ptr(),
                self.inner.operations,
            )
        }
    }

    /// Copy this buffer to a memory space owned by the same PJRT client and
    /// adopt the returned destination buffer.
    ///
    /// # Safety
    ///
    /// `dst_memory` must be a live `PJRT_Memory` from this buffer's client,
    /// and the native objects/API callbacks must remain valid for the
    /// operation. On native error, output fields are ignored. On success, the
    /// returned destination buffer is owned by the result and retains this
    /// buffer's client/API lease.
    pub unsafe fn copy_to_memory_raw(
        &self,
        dst_memory: *mut PJRT_Memory,
    ) -> Result<PjrtBuffer, PjrtBufferError> {
        self.ensure_live("buffer_copy_to_memory")?;
        if dst_memory.is_null() {
            return Err(PjrtBufferError::InvalidInput {
                operation: "buffer_copy_to_memory",
                detail: "null destination memory pointer",
            });
        }
        let operation = require_optional_slot(
            self.inner.operations.copy_to_memory,
            PjrtBufferSlot::CopyToMemory,
            PJRT_BUFFER_COPY_TO_MEMORY_SLOT_OFFSET,
        )?;
        let guard = self
            .inner
            .buffer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut args = PJRT_Buffer_CopyToMemory_Args {
            struct_size: PJRT_BUFFER_COPY_TO_MEMORY_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: guard.map_or(ptr::null_mut(), NonNull::as_ptr),
            dst_memory,
            dst_buffer: ptr::null_mut(),
        };
        let result =
            self.inner
                .client
                .call_operation(operation, &mut args, "buffer_copy_to_memory");
        drop(guard);
        if let Err(error) = result {
            return Err(PjrtBufferError::Client(error));
        }
        let buffer = NonNull::new(args.dst_buffer).ok_or(PjrtBufferError::InvalidOutput {
            operation: "buffer_copy_to_memory",
            detail: "successful copy returned a null destination buffer",
        })?;
        // SAFETY: The caller supplied the same-client memory and native
        // success transfers ownership of the returned buffer.
        unsafe {
            Self::from_raw_with_operations(
                &self.inner.client,
                buffer.as_ptr(),
                self.inner.operations,
            )
        }
    }

    /// Returns `true` only when `PJRT_Buffer_GetMemoryLayout` reports an
    /// untiled default row-major layout (`Tiled` with `num_tiles == 0` and
    /// `minor_to_major == [rank - 1, ..., 0]`, or `Strides` with contiguous
    /// row-major byte strides matching element byte size and dimensions).
    pub fn has_default_layout(&self) -> Result<bool, PjrtBufferError> {
        self.ensure_live("buffer_get_memory_layout")?;
        let operation = require_optional_slot(
            self.inner.operations.get_memory_layout,
            PjrtBufferSlot::GetMemoryLayout,
            PJRT_BUFFER_GET_MEMORY_LAYOUT_SLOT_OFFSET,
        )?;
        let guard = self
            .inner
            .buffer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut args = PJRT_Buffer_GetMemoryLayout_Args {
            struct_size: PJRT_BUFFER_GET_MEMORY_LAYOUT_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: guard.map_or(ptr::null_mut(), NonNull::as_ptr),
            layout: PJRT_Buffer_MemoryLayout::zeroed_invalid(),
        };
        self.inner
            .client
            .call_operation(operation, &mut args, "buffer_get_memory_layout")?;
        drop(guard);
        // OpenXLA's deprecated `PJRT_Buffer_GetMemoryLayout` leaves output
        // `struct_size` fields uninitialized (e.g. `0` or `1`) and only
        // populates `layout.type_` and the active union payload fields.
        let layout_type = PjrtBufferMemoryLayoutType::from_raw(args.layout.type_)?;
        let dims = self.dimensions()?;
        match layout_type {
            PjrtBufferMemoryLayoutType::Tiled => {
                // SAFETY: `layout.type_` was validated as `Tiled`.
                let tiled = unsafe { args.layout.layout.tiled };
                if tiled.num_tiles != 0 {
                    return Ok(false);
                }
                let minor_to_major = copy_i64_output(
                    tiled.minor_to_major,
                    tiled.minor_to_major_size,
                    "buffer_get_memory_layout",
                )?;
                let rank = dims.len();
                if minor_to_major.len() != rank {
                    return Ok(false);
                }
                Ok(minor_to_major
                    .iter()
                    .enumerate()
                    .all(|(i, &dim)| dim == (rank - 1 - i) as i64))
            }
            PjrtBufferMemoryLayoutType::Strides => {
                // SAFETY: `layout.type_` was validated as `Strides`.
                let strides = unsafe { args.layout.layout.strides };
                let byte_strides = copy_i64_output(
                    strides.byte_strides,
                    strides.num_byte_strides,
                    "buffer_get_memory_layout",
                )?;
                if byte_strides.len() != dims.len() {
                    return Ok(false);
                }
                if dims.iter().any(|&dim| dim < 0) {
                    return Ok(false);
                }
                if dims.contains(&0) {
                    return Ok(true);
                }
                let Some(elem_bytes) = self.element_type()?.byte_size() else {
                    return Ok(false);
                };
                let mut expected_stride = elem_bytes as i64;
                for (&dim, &actual_stride) in dims.iter().rev().zip(byte_strides.iter().rev()) {
                    if actual_stride != expected_stride {
                        return Ok(false);
                    }
                    let Some(next) = expected_stride.checked_mul(dim) else {
                        return Ok(false);
                    };
                    expected_stride = next;
                }
                Ok(true)
            }
        }
    }

    /// Acquire a PJRT external reference keeping this buffer's device memory
    /// pinned until the returned guard is released or dropped.
    pub fn acquire_external_reference(&self) -> Result<PjrtExternalReference, PjrtBufferError> {
        self.ensure_live("buffer_increase_external_reference_count")?;
        let increase = require_optional_slot(
            self.inner.operations.increase_external_reference_count,
            PjrtBufferSlot::IncreaseExternalReferenceCount,
            PJRT_BUFFER_INCREASE_EXTERNAL_REFERENCE_COUNT_SLOT_OFFSET,
        )?;
        // Pre-validate the matching decrease slot so we can never increment a
        // reference count that cannot be decremented on release/drop.
        let decrease = require_optional_slot(
            self.inner.operations.decrease_external_reference_count,
            PjrtBufferSlot::DecreaseExternalReferenceCount,
            PJRT_BUFFER_DECREASE_EXTERNAL_REFERENCE_COUNT_SLOT_OFFSET,
        )?;
        let guard = self
            .inner
            .buffer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut args = PJRT_Buffer_IncreaseExternalReferenceCount_Args {
            struct_size: PJRT_BUFFER_INCREASE_EXTERNAL_REFERENCE_COUNT_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: guard.map_or(ptr::null_mut(), NonNull::as_ptr),
        };
        self.inner.client.call_operation(
            increase,
            &mut args,
            "buffer_increase_external_reference_count",
        )?;
        drop(guard);
        Ok(PjrtExternalReference {
            buffer: self.clone_handle(),
            decrease,
            active: true,
        })
    }

    /// Return a read-only zero-copy byte view of this buffer when it resides
    /// on CPU, has a byte-addressable (`>= 8` bit, non-sub-byte) element type,
    /// and uses the default untiled row-major memory layout.
    ///
    /// Returns `Ok(None)` when any eligibility condition is not met so callers
    /// can fall back to [`PjrtBuffer::to_host_buffer_raw`].
    pub fn cpu_zero_copy_view(&self) -> Result<Option<PjrtCpuBufferView>, PjrtBufferError> {
        if !self.is_on_cpu()? {
            return Ok(None);
        }
        let element_type = self.element_type()?;
        if element_type.is_sub_byte_non_pred() || element_type.byte_size().is_none() {
            return Ok(None);
        }
        if !self.has_default_layout()? {
            return Ok(None);
        }
        // Pre-validate the data-pointer slot before bumping the external refcount.
        let _ = require_optional_slot(
            self.inner.operations.opaque_device_memory_data_pointer,
            PjrtBufferSlot::OpaqueDeviceMemoryDataPointer,
            PJRT_BUFFER_OPAQUE_DEVICE_MEMORY_DATA_POINTER_SLOT_OFFSET,
        )?;
        let external_reference = self.acquire_external_reference()?;
        self.ready_event()?.await_ready()?;
        let len = self.on_device_size_in_bytes()?;
        if len > isize::MAX as usize {
            return Err(PjrtBufferError::InvalidOutput {
                operation: "buffer_opaque_device_memory_data_pointer",
                detail: "buffer size exceeds addressable range",
            });
        }
        let raw_ptr = external_reference.opaque_device_memory_data_pointer()?;
        let data = if len == 0 {
            NonNull::dangling()
        } else {
            let non_null = NonNull::new(raw_ptr.cast::<u8>()).ok_or(
                PjrtBufferError::InvalidOutput {
                    operation: "buffer_opaque_device_memory_data_pointer",
                    detail: "null device memory pointer for non-empty buffer",
                },
            )?;
            (non_null.as_ptr() as usize)
                .checked_add(len)
                .ok_or(PjrtBufferError::InvalidOutput {
                    operation: "buffer_opaque_device_memory_data_pointer",
                    detail: "device memory pointer range overflows address space",
                })?;
            non_null
        };
        Ok(Some(PjrtCpuBufferView {
            external_reference,
            data,
            len,
        }))
    }

    fn ensure_live(&self, operation: &'static str) -> Result<(), PjrtBufferError> {
        if self.is_deleted()? {
            return Err(PjrtBufferError::Deleted { operation });
        }
        Ok(())
    }

    pub fn is_deleted(&self) -> Result<bool, PjrtBufferError> {
        let guard = self
            .inner
            .buffer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let buffer = guard.map_or(ptr::null_mut(), NonNull::as_ptr);
        self.is_deleted_raw(buffer)
    }

    /// Copy this buffer to caller-provided host storage, or query the required
    /// byte count when `dst` is null.  A non-null destination remains borrowed
    /// by the native runtime until the returned event is ready; this raw API
    /// does not manufacture a Rust lifetime extension.
    ///
    /// # Safety
    ///
    /// `host_layout` must be a valid PJRT layout for the duration of the
    /// native call.  If `dst` is non-null, it must point to writable storage
    /// of at least `dst_size` bytes and remain valid until the returned event
    /// completes.  A null `dst` performs the documented size query and
    /// ignores the input `dst_size`; that form returns no event.
    pub unsafe fn to_host_buffer_raw(
        &self,
        host_layout: *mut PJRT_Buffer_MemoryLayout,
        dst: *mut c_void,
        dst_size: usize,
    ) -> Result<PjrtBufferToHostBufferResult, PjrtBufferError> {
        self.ensure_live("buffer_to_host_buffer")?;
        let operation = require_optional_slot(
            self.inner.operations.to_host_buffer,
            PjrtBufferSlot::ToHostBuffer,
            PJRT_BUFFER_TO_HOST_BUFFER_SLOT_OFFSET,
        )?;
        let event_operations = if dst.is_null() {
            None
        } else {
            Some(self.inner.client.event_operations()?)
        };
        let guard = self
            .inner
            .buffer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut args = PJRT_Buffer_ToHostBuffer_Args {
            struct_size: PJRT_BUFFER_TO_HOST_BUFFER_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            src: guard.map_or(ptr::null_mut(), NonNull::as_ptr),
            host_layout,
            dst,
            dst_size,
            event: ptr::null_mut(),
        };
        let result =
            self.inner
                .client
                .call_operation(operation, &mut args, "buffer_to_host_buffer");
        drop(guard);
        if let Err(error) = result {
            // PJRT transfers output ownership only on success.  Ignore any
            // partial event field on Err; it may be borrowed or stale.
            return Err(PjrtBufferError::Client(error));
        }
        let required_size = args.dst_size;
        if dst.is_null() {
            if !args.event.is_null() {
                return Err(PjrtBufferError::InvalidOutput {
                    operation: "buffer_to_host_buffer",
                    detail: "size query returned an event",
                });
            }
            return Ok(PjrtBufferToHostBufferResult {
                required_size,
                event: None,
            });
        }
        let event = NonNull::new(args.event).ok_or(PjrtBufferError::InvalidOutput {
            operation: "buffer_to_host_buffer",
            detail: "copy returned a null event",
        })?;
        // SAFETY: Event slots were validated before the native copy and the
        // successful output is transferred into this owner.
        let event = unsafe {
            PjrtEvent::from_raw_with_operations(
                &self.inner.client,
                event.as_ptr(),
                event_operations.ok_or(PjrtBufferError::InvalidOutput {
                    operation: "buffer_to_host_buffer",
                    detail: "event operations were not prepared",
                })?,
            )
        }?;
        Ok(PjrtBufferToHostBufferResult {
            required_size,
            event: Some(event),
        })
    }
}

fn require_optional_slot<T: Copy>(
    slot_result: Result<Option<T>, PjrtBufferApiError>,
    slot: PjrtBufferSlot,
    offset: usize,
) -> Result<T, PjrtBufferError> {
    slot_result
        .map_err(PjrtBufferError::Api)?
        .ok_or(PjrtBufferError::Api(PjrtBufferApiError::SlotNotCovered {
            slot,
            reported: 0,
            required: offset + size_of::<usize>(),
        }))
}

/// RAII guard for an active PJRT external reference acquired via
/// `PJRT_Buffer_IncreaseExternalReferenceCount`.
///
/// Retains the [`PjrtBuffer`] (and its client/API lease) so the native buffer
/// cannot be destroyed before `PJRT_Buffer_DecreaseExternalReferenceCount`
/// executes on [`Self::release`] or [`Drop`].
pub struct PjrtExternalReference {
    buffer: PjrtBuffer,
    decrease: PJRT_Buffer_DecreaseExternalReferenceCount,
    active: bool,
}

impl fmt::Debug for PjrtExternalReference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtExternalReference")
            .field("buffer", &self.buffer.as_ptr())
            .field("active", &self.active)
            .finish_non_exhaustive()
    }
}

impl PjrtExternalReference {
    /// Return the pinned [`PjrtBuffer`] retained by this external reference.
    pub fn buffer(&self) -> &PjrtBuffer {
        &self.buffer
    }

    /// Query `PJRT_Buffer_OpaqueDeviceMemoryDataPointer` while this external
    /// reference is actively held, honoring the `pjrt_c_api.h` contract.
    pub fn opaque_device_memory_data_pointer(&self) -> Result<*mut c_void, PjrtBufferError> {
        let operation = require_optional_slot(
            self.buffer.inner.operations.opaque_device_memory_data_pointer,
            PjrtBufferSlot::OpaqueDeviceMemoryDataPointer,
            PJRT_BUFFER_OPAQUE_DEVICE_MEMORY_DATA_POINTER_SLOT_OFFSET,
        )?;
        let guard = self
            .buffer
            .inner
            .buffer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut args = PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args {
            struct_size: PJRT_BUFFER_OPAQUE_DEVICE_MEMORY_DATA_POINTER_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: guard.map_or(ptr::null_mut(), NonNull::as_ptr),
            device_memory_ptr: ptr::null_mut(),
        };
        self.buffer.inner.client.call_operation(
            operation,
            &mut args,
            "buffer_opaque_device_memory_data_pointer",
        )?;
        Ok(args.device_memory_ptr)
    }

    /// Explicitly release the external reference via
    /// `PJRT_Buffer_DecreaseExternalReferenceCount`, returning any native
    /// error instead of aborting in [`Drop`].
    pub fn release(mut self) -> Result<(), PjrtBufferError> {
        if !self.active {
            return Ok(());
        }
        self.active = false;
        let guard = self
            .buffer
            .inner
            .buffer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut args = PJRT_Buffer_DecreaseExternalReferenceCount_Args {
            struct_size: PJRT_BUFFER_DECREASE_EXTERNAL_REFERENCE_COUNT_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: guard.map_or(ptr::null_mut(), NonNull::as_ptr),
        };
        self.buffer
            .inner
            .client
            .call_operation(
                self.decrease,
                &mut args,
                "buffer_decrease_external_reference_count",
            )
            .map_err(PjrtBufferError::Client)
    }
}

impl Drop for PjrtExternalReference {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        let guard = self
            .buffer
            .inner
            .buffer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut args = PJRT_Buffer_DecreaseExternalReferenceCount_Args {
            struct_size: PJRT_BUFFER_DECREASE_EXTERNAL_REFERENCE_COUNT_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: guard.map_or(ptr::null_mut(), NonNull::as_ptr),
        };
        // SAFETY: `self.buffer` holds the live native buffer and client/API
        // lease, and `self.decrease` was validated before increasing refcount.
        let raw = unsafe { (self.decrease)(&mut args) };
        drop(guard);
        if let Err(error) = self.buffer.inner.client.convert_operation_result(raw) {
            fatal_external_reference_decrease(PjrtBufferError::Client(error));
        }
    }
}

/// Read-only zero-copy byte view of a ready CPU [`PjrtBuffer`].
///
/// Owns a [`PjrtExternalReference`] so the underlying CPU memory stays pinned
/// and valid until the view is dropped or released.
pub struct PjrtCpuBufferView {
    external_reference: PjrtExternalReference,
    data: NonNull<u8>,
    len: usize,
}

impl fmt::Debug for PjrtCpuBufferView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtCpuBufferView")
            .field("data", &self.data.as_ptr())
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl PjrtCpuBufferView {
    /// Borrow the ready, untiled row-major buffer bytes without copying.
    pub fn as_bytes(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `self.external_reference` holds an active PJRT external
        // reference on a ready CPU buffer with verified default row-major
        // layout; `self.data` is non-null and `self.len <= isize::MAX` with
        // no address-space wraparound.
        unsafe { core::slice::from_raw_parts(self.data.as_ptr(), self.len) }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Explicitly release the underlying external reference.
    pub fn release(self) -> Result<(), PjrtBufferError> {
        self.external_reference.release()
    }
}

/// Result of [`PjrtBuffer::to_host_buffer_raw`].
#[derive(Debug)]
pub struct PjrtBufferToHostBufferResult {
    pub required_size: usize,
    /// `None` is the documented size-query form (`dst == null`).
    pub event: Option<PjrtEvent>,
}

/// Owned results of [`PjrtClient::buffer_from_host_buffer_raw`].
pub struct PjrtBufferFromHostBufferResult {
    pub buffer: PjrtBuffer,
    /// The runtime's completion signal.  The PJRT `out` field is required for
    /// this operation; the handle owns it and the caller must eventually drop
    /// it (or call [`PjrtEvent::destroy`]).
    pub done_with_host_buffer: PjrtEvent,
}

impl fmt::Debug for PjrtBufferFromHostBufferResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtBufferFromHostBufferResult")
            .field("buffer", &self.buffer)
            .field("done_with_host_buffer", &self.done_with_host_buffer)
            .finish()
    }
}

impl PjrtClient {
    /// Asynchronously create a device buffer from caller-owned host storage.
    ///
    /// This is intentionally a raw-pointer API.  The caller must guarantee
    /// that `data`, `dims`, `byte_strides`, and `device_layout` are valid for
    /// the native call.  In addition, the host-storage promise from
    /// `host_buffer_semantics` applies after return: for transfer-completion
    /// and zero-copy modes, `data` must remain alive and immutable or mutable
    /// exactly as specified by the PJRT header until the returned completion
    /// event fires (and for zero-copy buffers, until the buffer is released).
    /// This adapter does not create a Rust slice or extend that lifetime.
    ///
    /// Ownership of returned `buffer` and `done_with_host_buffer` transfers to
    /// the result only on `Ok`.  The native implementation must return both
    /// objects from this client and must not unwind through C.
    /// On `Err`, output fields are ignored because PJRT does not transfer
    /// ownership of partial outputs on a failed operation.  Native success
    /// with a malformed partial output is handled and cleaned up locally.
    ///
    /// # Safety
    ///
    /// All raw pointers and their pointed-to storage must satisfy the PJRT C
    /// ABI for the whole period promised by the selected host semantics.
    /// `device` and `memory`, when supplied, must be live objects belonging to
    /// this client.  The caller must not mutate `data` while the runtime may
    /// access it, including `MutableZeroCopy` (where mutation is performed by
    /// the runtime, not by the caller).
    /// `dims` and `byte_strides` must each point to `i64` arrays of their
    /// declared lengths (or be null when that length is zero).  A non-empty
    /// stride array must have exactly `num_dims` entries.  Negative strides
    /// and a data pointer into the interior of the host allocation are valid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn buffer_from_host_buffer_raw(
        &self,
        data: *const c_void,
        element_type: PjrtBufferType,
        dims: *const i64,
        num_dims: usize,
        byte_strides: *const i64,
        num_byte_strides: usize,
        host_buffer_semantics: PjrtHostBufferSemantics,
        device: *mut PJRT_Device,
        memory: *mut PJRT_Memory,
        device_layout: *mut PJRT_Buffer_MemoryLayout,
    ) -> Result<PjrtBufferFromHostBufferResult, PjrtBufferError> {
        validate_i64_input(dims, num_dims, "dims")?;
        validate_i64_input(byte_strides, num_byte_strides, "byte_strides")?;
        if num_byte_strides != 0 && num_byte_strides != num_dims {
            return Err(PjrtBufferError::InvalidInput {
                operation: "client_buffer_from_host_buffer",
                detail: "byte_strides length must be zero or equal to num_dims",
            });
        }

        // Validate every operation which will own an output before entering
        // the foreign callback.  Thus a missing Destroy/Event slot cannot
        // leave a native allocation unowned after this call succeeds.
        let buffer_operations = PjrtBuffer::bind_operations(self)?;
        let event_operations = self.event_operations()?;
        // SAFETY: The client retains the trusted API table for this call, and
        // this exact C function-pointer type matches the pinned header.
        let operation: PJRT_Client_BufferFromHostBuffer = unsafe {
            self.read_extra_slot(
                PJRT_CLIENT_BUFFER_FROM_HOST_BUFFER_SLOT_OFFSET,
                PjrtClientSlot::BufferFromHostBuffer,
            )
        }
        .map_err(PjrtBufferError::from)?;
        let mut args = PJRT_Client_BufferFromHostBuffer_Args {
            struct_size: PJRT_CLIENT_BUFFER_FROM_HOST_BUFFER_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            client: self.as_ptr(),
            data,
            type_: element_type as i32,
            dims,
            num_dims,
            byte_strides,
            num_byte_strides,
            host_buffer_semantics,
            device,
            memory,
            device_layout,
            done_with_host_buffer: ptr::null_mut(),
            buffer: ptr::null_mut(),
        };
        // SAFETY: The caller's raw-pointer contract is forwarded unchanged;
        // all operation and output ownership guards were established above.
        let call_result =
            self.call_operation(operation, &mut args, "client_buffer_from_host_buffer");
        if let Err(error) = call_result {
            // PJRT output ownership transfers only after a successful native
            // operation.  Do not inspect or destroy partial fields on Err:
            // they may be stale, borrowed, or otherwise non-owned.
            return Err(PjrtBufferError::Client(error));
        }
        let buffer = NonNull::new(args.buffer).ok_or_else(|| {
            if !args.done_with_host_buffer.is_null() {
                // SAFETY: The event was returned by this client's operation
                // and its destroy slot was prevalidated.
                unsafe {
                    PjrtEvent::destroy_raw_with_operations(
                        self,
                        args.done_with_host_buffer,
                        event_operations,
                    )
                };
            }
            PjrtBufferError::InvalidOutput {
                operation: "client_buffer_from_host_buffer",
                detail: "null buffer output",
            }
        })?;
        let event = NonNull::new(args.done_with_host_buffer).ok_or_else(|| {
            // The buffer was returned alongside a malformed event output.
            // Destroy it before reporting the output contract violation.
            // SAFETY: Buffer operations were validated before allocation.
            unsafe {
                PjrtBuffer::destroy_raw_with_operations(self, buffer.as_ptr(), buffer_operations)
            };
            PjrtBufferError::InvalidOutput {
                operation: "client_buffer_from_host_buffer",
                detail: "null done_with_host_buffer output",
            }
        })?;
        // SAFETY: Event operations were validated before allocation and the
        // non-null pointer is transferred to this owner.
        let done_with_host_buffer =
            unsafe { PjrtEvent::from_raw_with_operations(self, event.as_ptr(), event_operations) }?;
        // SAFETY: Buffer operations were validated before allocation and the
        // non-null pointer is transferred to this owner.
        let buffer = unsafe {
            PjrtBuffer::from_raw_with_operations(self, buffer.as_ptr(), buffer_operations)
        }?;
        Ok(PjrtBufferFromHostBufferResult {
            buffer,
            done_with_host_buffer,
        })
    }
}

fn validate_i64_input(
    pointer: *const i64,
    length: usize,
    name: &'static str,
) -> Result<(), PjrtBufferError> {
    if length == 0 {
        return Ok(());
    }
    if pointer.is_null() {
        return Err(PjrtBufferError::InvalidInput {
            operation: "client_buffer_from_host_buffer",
            detail: if name == "dims" {
                "nonzero num_dims with null dims"
            } else {
                "nonzero num_byte_strides with null byte_strides"
            },
        });
    }
    if !(pointer as usize).is_multiple_of(core::mem::align_of::<i64>()) {
        return Err(PjrtBufferError::InvalidInput {
            operation: "client_buffer_from_host_buffer",
            detail: "dimension pointer is misaligned",
        });
    }
    let bytes = length
        .checked_mul(size_of::<i64>())
        .ok_or(PjrtBufferError::InvalidInput {
            operation: "client_buffer_from_host_buffer",
            detail: "dimension length overflows byte range",
        })?;
    if bytes > isize::MAX as usize || length > isize::MAX as usize {
        return Err(PjrtBufferError::InvalidInput {
            operation: "client_buffer_from_host_buffer",
            detail: "dimension length exceeds addressable range",
        });
    }
    (pointer as usize)
        .checked_add(bytes)
        .ok_or(PjrtBufferError::InvalidInput {
            operation: "client_buffer_from_host_buffer",
            detail: "dimension pointer range overflows address space",
        })?;
    Ok(())
}

pub(crate) fn copy_i64_output(
    pointer: *const i64,
    length: usize,
    operation: &'static str,
) -> Result<Vec<i64>, PjrtBufferError> {
    if length == 0 {
        return Ok(Vec::new());
    }
    if pointer.is_null() {
        return Err(PjrtBufferError::InvalidOutput {
            operation,
            detail: "nonzero length with null pointer",
        });
    }
    if !(pointer as usize).is_multiple_of(core::mem::align_of::<i64>()) {
        return Err(PjrtBufferError::InvalidOutput {
            operation,
            detail: "output pointer is misaligned",
        });
    }
    let bytes = length
        .checked_mul(size_of::<i64>())
        .ok_or(PjrtBufferError::InvalidOutput {
            operation,
            detail: "output length overflows byte range",
        })?;
    (pointer as usize)
        .checked_add(bytes)
        .ok_or(PjrtBufferError::InvalidOutput {
            operation,
            detail: "output pointer range overflows address space",
        })?;
    if bytes > isize::MAX as usize || length > isize::MAX as usize {
        return Err(PjrtBufferError::InvalidOutput {
            operation,
            detail: "output length exceeds addressable range",
        });
    }
    // SAFETY: The exact PJRT call promises a client-owned array for the
    // buffer lifetime; null, alignment, and addressability are checked above.
    Ok(unsafe { std::slice::from_raw_parts(pointer, length) }.to_vec())
}

impl Drop for PjrtBufferInner {
    fn drop(&mut self) {
        let Some(buffer) = self
            .buffer
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        else {
            return;
        };
        let mut args = PJRT_Buffer_Destroy_Args {
            struct_size: PJRT_BUFFER_DESTROY_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: buffer.as_ptr(),
        };
        // SAFETY: The buffer was adopted under the constructor contract, and
        // the client/API lease is retained in `self.client` for this call.
        let result = unsafe { (self.operations.destroy)(&mut args) };
        if let Err(error) = self.client.convert_operation_result(result) {
            fatal_buffer_destroy(PjrtBufferError::Client(error));
        }
    }
}

fn fatal_buffer_destroy(error: PjrtBufferError) -> ! {
    eprintln!("fatal PJRT_Buffer_Destroy error: {error}");
    std::process::abort();
}

fn fatal_external_reference_decrease(error: PjrtBufferError) -> ! {
    eprintln!("fatal PJRT_Buffer_DecreaseExternalReferenceCount error: {error}");
    std::process::abort();
}
