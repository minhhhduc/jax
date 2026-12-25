use super::client::{DescriptionString, PjrtClient, PjrtClientInner};
use super::raw::*;
use super::*;

pub(super) struct PjrtDeviceInner {
    pub(super) client: Arc<PjrtClientInner>,
    pub(super) device: NonNull<PJRT_Device>,
    pub(super) memories: Mutex<HashMap<NonNull<PJRT_Memory>, Weak<PjrtMemoryInner>>>,
}

// SAFETY: `device` is an immutable non-owning pointer whose lifetime is tied
// to `client: Arc<PjrtClientInner>`; PJRT device operations are thread-safe;
// `memories` cache is guarded by `Mutex`.
unsafe impl Send for PjrtDeviceInner {}
unsafe impl Sync for PjrtDeviceInner {}

/// A device pointer owned by its shared [`PjrtClient`] owner.
#[derive(Clone)]
pub struct PjrtDevice {
    pub(super) inner: Arc<PjrtDeviceInner>,
}

impl fmt::Debug for PjrtDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtDevice")
            .field("device", &self.as_ptr())
            .finish_non_exhaustive()
    }
}
pub(crate) fn copy_bytes(
    pointer: *const c_char,
    size: usize,
    operation: &'static str,
) -> Result<Vec<u8>, PjrtClientError> {
    if size == 0 {
        return Ok(Vec::new());
    }
    if size > isize::MAX as usize {
        return Err(PjrtClientError::InvalidOutput {
            operation,
            detail: "string size exceeds addressable range",
        });
    }
    if pointer.is_null() {
        return Err(PjrtClientError::InvalidOutput {
            operation,
            detail: "nonzero size with null pointer",
        });
    }
    let _ = (pointer as usize)
        .checked_add(size)
        .ok_or(PjrtClientError::InvalidOutput {
            operation,
            detail: "string range overflow",
        })?;
    // SAFETY: PJRT promises the returned byte range remains client-owned;
    // null and arithmetic overflow are rejected above.
    Ok(unsafe { std::slice::from_raw_parts(pointer.cast::<u8>(), size) }.to_vec())
}

impl PjrtDevice {
    pub fn as_ptr(&self) -> *mut PJRT_Device {
        self.inner.device.as_ptr()
    }
    pub fn client(&self) -> PjrtClient {
        PjrtClient {
            inner: Arc::clone(&self.inner.client),
        }
    }
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    fn description(&self) -> Result<NonNull<PJRT_DeviceDescription>, PjrtClientError> {
        let mut args = PJRT_Device_GetDescription_Args {
            struct_size: PJRT_DEVICE_GET_DESCRIPTION_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            device: self.as_ptr(),
            device_description: ptr::null_mut(),
        };
        self.inner.client.call(
            self.inner.client.operations.device_get_description,
            &mut args,
            "device_get_description",
        )?;
        NonNull::new(args.device_description).ok_or(PjrtClientError::InvalidOutput {
            operation: "device_get_description",
            detail: "null description output",
        })
    }
    pub fn id(&self) -> Result<i32, PjrtClientError> {
        let mut args = PJRT_DeviceDescription_Id_Args {
            struct_size: PJRT_DEVICE_DESCRIPTION_ID_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            device_description: self.description()?.as_ptr(),
            id: 0,
        };
        self.inner.client.call(
            self.inner.client.operations.description_id,
            &mut args,
            "device_description_id",
        )?;
        Ok(args.id)
    }
    pub fn process_index(&self) -> Result<i32, PjrtClientError> {
        let mut args = PJRT_DeviceDescription_ProcessIndex_Args {
            struct_size: PJRT_DEVICE_DESCRIPTION_PROCESS_INDEX_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            device_description: self.description()?.as_ptr(),
            process_index: 0,
        };
        self.inner.client.call(
            self.inner.client.operations.description_process_index,
            &mut args,
            "device_description_process_index",
        )?;
        Ok(args.process_index)
    }
    fn description_string(&self, kind: DescriptionString) -> Result<Vec<u8>, PjrtClientError> {
        let description = self.description()?.as_ptr();
        match kind {
            DescriptionString::Kind => {
                let mut a = PJRT_DeviceDescription_Kind_Args {
                    struct_size: PJRT_DEVICE_DESCRIPTION_KIND_ARGS_SIZE,
                    extension_start: ptr::null_mut(),
                    device_description: description,
                    device_kind: ptr::null(),
                    device_kind_size: 0,
                };
                self.inner.client.call(
                    self.inner.client.operations.description_kind,
                    &mut a,
                    "device_kind",
                )?;
                copy_bytes(a.device_kind, a.device_kind_size, "device_kind")
            }
            DescriptionString::Debug => {
                let mut a = PJRT_DeviceDescription_DebugString_Args {
                    struct_size: PJRT_DEVICE_DESCRIPTION_DEBUG_STRING_ARGS_SIZE,
                    extension_start: ptr::null_mut(),
                    device_description: description,
                    debug_string: ptr::null(),
                    debug_string_size: 0,
                };
                self.inner.client.call(
                    self.inner.client.operations.description_debug_string,
                    &mut a,
                    "debug_string",
                )?;
                copy_bytes(a.debug_string, a.debug_string_size, "debug_string")
            }
            DescriptionString::ToString => {
                let mut a = PJRT_DeviceDescription_ToString_Args {
                    struct_size: PJRT_DEVICE_DESCRIPTION_TO_STRING_ARGS_SIZE,
                    extension_start: ptr::null_mut(),
                    device_description: description,
                    to_string: ptr::null(),
                    to_string_size: 0,
                };
                self.inner.client.call(
                    self.inner.client.operations.description_to_string,
                    &mut a,
                    "to_string",
                )?;
                copy_bytes(a.to_string, a.to_string_size, "to_string")
            }
        }
    }
    pub fn device_kind(&self) -> Result<Vec<u8>, PjrtClientError> {
        self.description_string(DescriptionString::Kind)
    }
    pub fn debug_string(&self) -> Result<Vec<u8>, PjrtClientError> {
        self.description_string(DescriptionString::Debug)
    }
    pub fn to_string(&self) -> Result<Vec<u8>, PjrtClientError> {
        self.description_string(DescriptionString::ToString)
    }
    pub fn platform(&self) -> Result<String, PjrtClientError> {
        self.client().platform()
    }
    pub fn is_addressable(&self) -> Result<bool, PjrtClientError> {
        let mut a = PJRT_Device_IsAddressable_Args {
            struct_size: PJRT_DEVICE_IS_ADDRESSABLE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            device: self.as_ptr(),
            is_addressable: false,
        };
        self.inner.client.call(
            self.inner.client.operations.device_is_addressable,
            &mut a,
            "is_addressable",
        )?;
        Ok(a.is_addressable)
    }
    pub fn local_hardware_id(&self) -> Result<Option<i32>, PjrtClientError> {
        if !self.is_addressable()? {
            return Ok(None);
        }
        let mut a = PJRT_Device_LocalHardwareId_Args {
            struct_size: PJRT_DEVICE_LOCAL_HARDWARE_ID_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            device: self.as_ptr(),
            local_hardware_id: -1,
        };
        self.inner.client.call(
            self.inner.client.operations.device_local_hardware_id,
            &mut a,
            "local_hardware_id",
        )?;
        Ok((a.local_hardware_id != -1).then_some(a.local_hardware_id))
    }

    /// Return the memory spaces addressable by this device.  PJRT owns the
    /// returned array and memory objects; Rust copies handles while retaining
    /// this device's client lease.
    pub fn addressable_memories(&self) -> Result<Vec<PjrtMemory>, PjrtClientError> {
        let client = self.client();
        let operation: PJRT_Device_AddressableMemories = unsafe {
            client.read_extra_slot(
                PJRT_DEVICE_ADDRESSABLE_MEMORIES_SLOT_OFFSET,
                PjrtClientSlot::DeviceAddressableMemories,
            )
        }?;
        let mut args = PJRT_Device_AddressableMemories_Args {
            struct_size: PJRT_DEVICE_ADDRESSABLE_MEMORIES_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            device: self.as_ptr(),
            memories: ptr::null(),
            num_memories: 0,
        };
        client.call_operation(operation, &mut args, "device_addressable_memories")?;
        self.memory_handles_from_raw(
            args.memories,
            args.num_memories,
            "device_addressable_memories",
        )
    }

    /// Return this device's default memory space.
    pub fn default_memory(&self) -> Result<PjrtMemory, PjrtClientError> {
        let client = self.client();
        let operation: PJRT_Device_DefaultMemory = unsafe {
            client.read_extra_slot(
                PJRT_DEVICE_DEFAULT_MEMORY_SLOT_OFFSET,
                PjrtClientSlot::DeviceDefaultMemory,
            )
        }?;
        let mut args = PJRT_Device_DefaultMemory_Args {
            struct_size: PJRT_DEVICE_DEFAULT_MEMORY_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            device: self.as_ptr(),
            memory: ptr::null_mut(),
        };
        client.call_operation(operation, &mut args, "device_default_memory")?;
        self.memory_from_raw(args.memory, "device_default_memory")
    }

    fn memory_handles_from_raw(
        &self,
        pointers: *const *mut PJRT_Memory,
        count: usize,
        operation: &'static str,
    ) -> Result<Vec<PjrtMemory>, PjrtClientError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        if pointers.is_null() {
            return Err(PjrtClientError::InvalidOutput {
                operation,
                detail: "nonzero count with null memory array",
            });
        }
        let bytes = count
            .checked_mul(size_of::<*mut PJRT_Memory>())
            .filter(|bytes| *bytes <= isize::MAX as usize)
            .ok_or(PjrtClientError::InvalidOutput {
                operation,
                detail: "memory array size exceeds addressable range",
            })?;
        let address = pointers as usize;
        if !address.is_multiple_of(align_of::<*mut PJRT_Memory>()) {
            return Err(PjrtClientError::InvalidOutput {
                operation,
                detail: "memory array pointer is misaligned",
            });
        }
        if address.checked_add(bytes).is_none() {
            return Err(PjrtClientError::InvalidOutput {
                operation,
                detail: "memory array address range overflows",
            });
        }
        // SAFETY: The native call returned a non-null, aligned range within
        // the addressable limit; PJRT owns the array and its handle values.
        let pointers = unsafe { std::slice::from_raw_parts(pointers, count) };
        pointers
            .iter()
            .map(|&raw| self.memory_from_raw(raw, operation))
            .collect()
    }

    fn memory_from_raw(
        &self,
        raw: *mut PJRT_Memory,
        operation: &'static str,
    ) -> Result<PjrtMemory, PjrtClientError> {
        let Some(memory) = NonNull::new(raw) else {
            return Err(PjrtClientError::InvalidOutput {
                operation,
                detail: "null memory output",
            });
        };
        let mut cache = self
            .inner
            .memories
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = cache.get(&memory).and_then(Weak::upgrade) {
            return Ok(PjrtMemory { inner: existing });
        }
        let inner = Arc::new(PjrtMemoryInner {
            device: self.clone(),
            memory,
        });
        cache.insert(memory, Arc::downgrade(&inner));
        Ok(PjrtMemory { inner })
    }
}
