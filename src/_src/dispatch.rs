//! Device transfer and compiled-executable dispatch bridge
//! (upstream `jax/_src/dispatch.py`).
//!
//! Connects [`Array`], [`NdArrayValue`], and `jaxlib`'s PJRT buffer/executable
//! bindings. No fallback backend is fabricated: device operations require a
//! real [`PjrtClient`]/[`PjrtDevice`]/[`PjrtLoadedExecutable`].

use core::ffi::c_void;
use std::ptr;

use jaxlib::pjrt_buffer::{
    PJRT_BUFFER_MEMORY_LAYOUT_STRUCT_SIZE, PJRT_BUFFER_MEMORY_LAYOUT_TILED_STRUCT_SIZE,
    PJRT_Buffer, PJRT_Buffer_MemoryLayout, PJRT_Buffer_MemoryLayout_Tiled,
    PJRT_Buffer_MemoryLayout_Union, PjrtBuffer, PjrtBufferError, PjrtHostBufferSemantics,
};
use jaxlib::pjrt_client::{PjrtClient, PjrtDevice};
use jaxlib::pjrt_executable::{
    PJRT_EXECUTE_OPTIONS_SIZE, PJRT_ExecuteOptions, PjrtExecutableError, PjrtLoadedExecutable,
};
use num_complex::{Complex32, Complex64};

use crate::_src::array::{Array, dtype_to_pjrt_type};
use crate::_src::core::{value_error, 
    subjaxprs, CoreIrError, Jaxpr, PrimitiveRef, SourceError, SourceErrorClass,
};
use crate::_src::dtypes::DType;
use crate::_src::ndarray_host::{NdArrayValue, NdArrayStorage};


fn runtime_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::RuntimeError, message))
}

fn buf_err(err: PjrtBufferError) -> CoreIrError {
    runtime_error(format!("PJRT buffer error: {err}"))
}

fn exec_err(err: PjrtExecutableError) -> CoreIrError {
    runtime_error(format!("PJRT execute error: {err}"))
}

/// Return whether the backend needs tupled argument lists at dispatch time.
pub fn should_tuple_args(num_args: usize, platform: &str) -> bool {
    platform == "tpu" && num_args > 2000
}

/// Check for a primitive anywhere in a Jaxpr, including nested sub-Jaxprs.
pub fn jaxpr_has_primitive(jaxpr: &Jaxpr, primitive: &PrimitiveRef) -> bool {
    if jaxpr
        .eqns()
        .read()
        .expect("jaxpr eqns lock")
        .iter()
        .any(|eqn| eqn.primitive().same_identity(primitive))
    {
        return true;
    }
    subjaxprs(jaxpr).any(|sub| sub.is_ok_and(|sub| jaxpr_has_primitive(&sub, primitive)))
}

/// Return whether a primitive name fragment occurs in this Jaxpr or a nested
/// sub-Jaxpr, matching dispatch's source-level name lookup contract.
pub fn jaxpr_has_primitive_name(jaxpr: &Jaxpr, name_fragment: &str) -> bool {
    if jaxpr
        .eqns()
        .read()
        .expect("jaxpr eqns lock")
        .iter()
        .any(|eqn| {
            eqn.primitive()
                .name()
                .is_ok_and(|name| name.contains(name_fragment))
        })
    {
        return true;
    }
    subjaxprs(jaxpr).any(|sub| {
        sub.is_ok_and(|sub| jaxpr_has_primitive_name(&sub, name_fragment))
    })
}

/// Encode a [`NdArrayValue`] into little-endian contiguous raw bytes.
pub fn host_to_bytes(host: &NdArrayValue) -> Vec<u8> {
    let mut out = Vec::new();
    match host.storage() {
        NdArrayStorage::Bool(v) => out.extend(v.iter().map(|&b| u8::from(b))),
        NdArrayStorage::I8(v) => out.extend(v.iter().flat_map(|x| x.to_le_bytes())),
        NdArrayStorage::I16(v) => out.extend(v.iter().flat_map(|x| x.to_le_bytes())),
        NdArrayStorage::I32(v) => out.extend(v.iter().flat_map(|x| x.to_le_bytes())),
        NdArrayStorage::I64(v) => out.extend(v.iter().flat_map(|x| x.to_le_bytes())),
        NdArrayStorage::U8(v) => out.extend_from_slice(v),
        NdArrayStorage::U16(v) => out.extend(v.iter().flat_map(|x| x.to_le_bytes())),
        NdArrayStorage::U32(v) => out.extend(v.iter().flat_map(|x| x.to_le_bytes())),
        NdArrayStorage::U64(v) => out.extend(v.iter().flat_map(|x| x.to_le_bytes())),
        NdArrayStorage::F32(v) => out.extend(v.iter().flat_map(|x| x.to_le_bytes())),
        NdArrayStorage::F64(v) => out.extend(v.iter().flat_map(|x| x.to_le_bytes())),
        NdArrayStorage::C64(v) => {
            for c in v {
                out.extend_from_slice(&c.re.to_le_bytes());
                out.extend_from_slice(&c.im.to_le_bytes());
            }
        }
        NdArrayStorage::C128(v) => {
            for c in v {
                out.extend_from_slice(&c.re.to_le_bytes());
                out.extend_from_slice(&c.im.to_le_bytes());
            }
        }
    }
    out
}

/// Decode little-endian contiguous raw bytes into a [`NdArrayValue`].
pub fn bytes_to_host(
    bytes: &[u8],
    shape: Vec<usize>,
    dtype: DType,
) -> Result<NdArrayValue, CoreIrError> {
    let count = shape.iter().try_fold(1usize, |count, &dimension| {
        count
            .checked_mul(dimension)
            .ok_or_else(|| value_error("array size overflow"))
    })?;
    let storage = match dtype {
        DType::Bool => {
            if bytes.len() != count {
                return Err(value_error("byte length mismatch for bool array"));
            }
            NdArrayStorage::Bool(bytes.iter().map(|&b| b != 0).collect())
        }
        DType::Int8 => {
            if bytes.len() != count {
                return Err(value_error("byte length mismatch for int8 array"));
            }
            NdArrayStorage::I8(bytes.iter().map(|&b| b as i8).collect())
        }
        DType::Int16 => decode_chunks(bytes, count, 2, "int16", |c| {
            i16::from_le_bytes([c[0], c[1]])
        })
        .map(NdArrayStorage::I16)?,
        DType::Int32 => decode_chunks(bytes, count, 4, "int32", |c| {
            i32::from_le_bytes([c[0], c[1], c[2], c[3]])
        })
        .map(NdArrayStorage::I32)?,
        DType::Int64 => decode_chunks(bytes, count, 8, "int64", |c| {
            i64::from_le_bytes(c.try_into().unwrap())
        })
        .map(NdArrayStorage::I64)?,
        DType::Uint8 => {
            if bytes.len() != count {
                return Err(value_error("byte length mismatch for uint8 array"));
            }
            NdArrayStorage::U8(bytes.to_vec())
        }
        DType::Uint16 => decode_chunks(bytes, count, 2, "uint16", |c| {
            u16::from_le_bytes([c[0], c[1]])
        })
        .map(NdArrayStorage::U16)?,
        DType::Uint32 => decode_chunks(bytes, count, 4, "uint32", |c| {
            u32::from_le_bytes([c[0], c[1], c[2], c[3]])
        })
        .map(NdArrayStorage::U32)?,
        DType::Uint64 => decode_chunks(bytes, count, 8, "uint64", |c| {
            u64::from_le_bytes(c.try_into().unwrap())
        })
        .map(NdArrayStorage::U64)?,
        DType::Float32 => decode_chunks(bytes, count, 4, "float32", |c| {
            f32::from_le_bytes([c[0], c[1], c[2], c[3]])
        })
        .map(NdArrayStorage::F32)?,
        DType::Float64 => decode_chunks(bytes, count, 8, "float64", |c| {
            f64::from_le_bytes(c.try_into().unwrap())
        })
        .map(NdArrayStorage::F64)?,
        DType::Complex64 => decode_chunks(bytes, count, 8, "complex64", |c| {
            Complex32::new(
                f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
            )
        })
        .map(NdArrayStorage::C64)?,
        DType::Complex128 => decode_chunks(bytes, count, 16, "complex128", |c| {
            Complex64::new(
                f64::from_le_bytes(c[0..8].try_into().unwrap()),
                f64::from_le_bytes(c[8..16].try_into().unwrap()),
            )
        })
        .map(NdArrayStorage::C128)?,
        other => {
            return Err(value_error(format!(
                "unsupported dtype for byte decoding: {other:?}"
            )));
        }
    };
    NdArrayValue::from_storage(shape, storage).map_err(|e| value_error(e.to_string()))
}

fn decode_chunks<T>(
    bytes: &[u8],
    count: usize,
    width: usize,
    name: &str,
    convert: impl Fn(&[u8]) -> T,
) -> Result<Vec<T>, CoreIrError> {
    let expected = count
        .checked_mul(width)
        .ok_or_else(|| value_error("array byte size overflow"))?;
    if bytes.len() != expected {
        return Err(value_error(format!(
            "byte length mismatch for {name} array: expected {expected}, got {}",
            bytes.len()
        )));
    }
    Ok(bytes.chunks_exact(width).map(convert).collect())
}

/// Transfer a [`NdArrayValue`] onto `device`, returning a device-backed [`Array`].
pub fn host_to_device(
    client: &PjrtClient,
    device: &PjrtDevice,
    host: &NdArrayValue,
) -> Result<Array, CoreIrError> {
    let element_type = dtype_to_pjrt_type(host.dtype()).ok_or_else(|| {
        value_error(format!(
            "unsupported dtype for PJRT host-to-device transfer: {:?}",
            host.dtype()
        ))
    })?;
    let dims: Vec<i64> = host
        .shape()
        .iter()
        .map(|&d| i64::try_from(d).map_err(|_| value_error("dimension overflows i64")))
        .collect::<Result<_, _>>()?;
    let bytes_owned;
    let bytes: &[u8] = if cfg!(target_endian = "little") {
        match host.storage() {
            NdArrayStorage::U8(v) => v.as_slice(),
            NdArrayStorage::I8(v) => unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len()) },
            NdArrayStorage::I16(v) => unsafe {
                std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v.as_slice()))
            },
            NdArrayStorage::U16(v) => unsafe {
                std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v.as_slice()))
            },
            NdArrayStorage::I32(v) => unsafe {
                std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v.as_slice()))
            },
            NdArrayStorage::U32(v) => unsafe {
                std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v.as_slice()))
            },
            NdArrayStorage::I64(v) => unsafe {
                std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v.as_slice()))
            },
            NdArrayStorage::U64(v) => unsafe {
                std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v.as_slice()))
            },
            NdArrayStorage::F32(v) => unsafe {
                std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v.as_slice()))
            },
            NdArrayStorage::F64(v) => unsafe {
                std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v.as_slice()))
            },
            NdArrayStorage::C64(v) => unsafe {
                std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v.as_slice()))
            },
            NdArrayStorage::C128(v) => unsafe {
                std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v.as_slice()))
            },
            NdArrayStorage::Bool(_) => {
                bytes_owned = host_to_bytes(host);
                &bytes_owned
            }
        }
    } else {
        bytes_owned = host_to_bytes(host);
        &bytes_owned
    };
    // SAFETY: `bytes` and `dims` stay alive for the synchronous call, and we
    // block on `done_with_host_buffer` before dropping `bytes`.
    let result = unsafe {
        client
            .buffer_from_host_buffer_raw(
                if bytes.is_empty() {
                    ptr::null()
                } else {
                    bytes.as_ptr().cast::<c_void>()
                },
                element_type,
                if dims.is_empty() {
                    ptr::null()
                } else {
                    dims.as_ptr()
                },
                dims.len(),
                ptr::null(),
                0,
                PjrtHostBufferSemantics::ImmutableOnlyDuringCall,
                device.as_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
            .map_err(buf_err)?
    };
    result
        .done_with_host_buffer
        .await_ready()
        .map_err(|e| runtime_error(format!("PJRT event error: {e}")))?;
    Ok(Array::from_buffer_with_spec(
        result.buffer,
        host.shape().to_vec(),
        host.dtype(),
    ))
}

const _: () = {
    assert!(std::mem::size_of::<Complex32>() == 2 * std::mem::size_of::<f32>());
    assert!(std::mem::align_of::<Complex32>() == std::mem::align_of::<f32>());
    assert!(std::mem::size_of::<Complex64>() == 2 * std::mem::size_of::<f64>());
    assert!(std::mem::align_of::<Complex64>() == std::mem::align_of::<f64>());
};

fn copy_device_to_typed_vec<T: Copy + Default>(
    buffer: &PjrtBuffer,
    shape: &[usize],
    size: usize,
) -> Result<Option<Vec<T>>, CoreIrError> {
    let count = shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| value_error("array size overflow"))
    })?;
    let expected = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| value_error("array byte size overflow"))?;
    if size != expected {
        return Ok(None);
    }
    let mut dst = vec![T::default(); count];
    // SAFETY: `T` is a plain contiguous little-endian numeric type with no
    // invalid bit patterns or padding (`Complex32`/`Complex64` are `#[repr(C)]`
    // pairs of floats, asserted above). `dst` is initialized with `count`
    // elements and aligned for `T`, and `size == count * size_of::<T>()`, so
    // native writes stay strictly in bounds. Empty buffers pass
    // `ptr::null_mut()`, and `dst` stays alive and unread until
    // `result.event.await_ready()` finishes.
    let m2m: Vec<i64> = if shape.len() >= 2 {
        (0..shape.len() as i64).rev().collect()
    } else {
        Vec::new()
    };
    let mut host_layout = PJRT_Buffer_MemoryLayout {
        struct_size: PJRT_BUFFER_MEMORY_LAYOUT_STRUCT_SIZE,
        extension_start: ptr::null_mut(),
        layout: PJRT_Buffer_MemoryLayout_Union {
            tiled: PJRT_Buffer_MemoryLayout_Tiled {
                struct_size: PJRT_BUFFER_MEMORY_LAYOUT_TILED_STRUCT_SIZE,
                extension_start: ptr::null_mut(),
                minor_to_major: m2m.as_ptr(),
                minor_to_major_size: m2m.len(),
                tile_dims: ptr::null(),
                tile_dim_sizes: ptr::null(),
                num_tiles: 0,
            },
        },
        type_: 0, // PJRT_Buffer_MemoryLayout_Type_Tiled
    };
    let layout_ptr = if m2m.is_empty() {
        ptr::null_mut()
    } else {
        &mut host_layout
    };
    let dst_ptr = if size == 0 {
        ptr::null_mut()
    } else {
        dst.as_mut_ptr().cast::<c_void>()
    };
    let result = unsafe {
        buffer
            .to_host_buffer_raw(layout_ptr, dst_ptr, size)
            .map_err(buf_err)?
    };
    if let Some(event) = result.event {
        event
            .await_ready()
            .map_err(|e| runtime_error(format!("PJRT event error: {e}")))?;
    }
    Ok(Some(dst))
}

fn dtype_byte_width(dtype: DType) -> Result<usize, CoreIrError> {
    match dtype {
        DType::Bool | DType::Int8 | DType::Uint8 => Ok(1),
        DType::Int16 | DType::Uint16 => Ok(2),
        DType::Int32 | DType::Uint32 | DType::Float32 => Ok(4),
        DType::Int64 | DType::Uint64 | DType::Float64 | DType::Complex64 => Ok(8),
        DType::Complex128 => Ok(16),
        other => Err(value_error(format!(
            "unsupported dtype for PJRT host transfer: {other:?}"
        ))),
    }
}

fn logical_byte_size(shape: &[usize], dtype: DType) -> Result<usize, CoreIrError> {
    let count = shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| value_error("array size overflow"))
    })?;
    let width = dtype_byte_width(dtype)?;
    count
        .checked_mul(width)
        .ok_or_else(|| value_error("array byte size overflow"))
}

/// Copy an [`Array`] back to host storage as a [`NdArrayValue`].
pub fn device_to_host(array: &Array) -> Result<NdArrayValue, CoreIrError> {
    if let Some(host) = array.as_host() {
        return Ok(host.clone());
    }
    let buffer = array
        .as_buffer()
        .ok_or_else(|| runtime_error("array has neither host nor device storage"))?;
    let shape = array.shape();
    let dtype = array.dtype();
    // Use unpadded logical host byte size, NOT `on_device_size_in_bytes()`:
    // TPU buffers are padded to tile alignment (e.g. 512 logical -> 4096 HBM bytes),
    // while `PJRT_Buffer_ToHostBuffer` transfers row-major unpadded host bytes.
    let size = logical_byte_size(shape, dtype)?;
    if cfg!(target_endian = "little") {
        let storage = match dtype {
            DType::Uint8 => {
                copy_device_to_typed_vec::<u8>(buffer, shape, size)?.map(NdArrayStorage::U8)
            }
            DType::Int8 => {
                copy_device_to_typed_vec::<i8>(buffer, shape, size)?.map(NdArrayStorage::I8)
            }
            DType::Int16 => {
                copy_device_to_typed_vec::<i16>(buffer, shape, size)?.map(NdArrayStorage::I16)
            }
            DType::Uint16 => {
                copy_device_to_typed_vec::<u16>(buffer, shape, size)?.map(NdArrayStorage::U16)
            }
            DType::Int32 => {
                copy_device_to_typed_vec::<i32>(buffer, shape, size)?.map(NdArrayStorage::I32)
            }
            DType::Uint32 => {
                copy_device_to_typed_vec::<u32>(buffer, shape, size)?.map(NdArrayStorage::U32)
            }
            DType::Int64 => {
                copy_device_to_typed_vec::<i64>(buffer, shape, size)?.map(NdArrayStorage::I64)
            }
            DType::Uint64 => {
                copy_device_to_typed_vec::<u64>(buffer, shape, size)?.map(NdArrayStorage::U64)
            }
            DType::Float32 => {
                copy_device_to_typed_vec::<f32>(buffer, shape, size)?.map(NdArrayStorage::F32)
            }
            DType::Float64 => {
                copy_device_to_typed_vec::<f64>(buffer, shape, size)?.map(NdArrayStorage::F64)
            }
            DType::Complex64 => {
                copy_device_to_typed_vec::<Complex32>(buffer, shape, size)?.map(NdArrayStorage::C64)
            }
            DType::Complex128 => {
                copy_device_to_typed_vec::<Complex64>(buffer, shape, size)?.map(NdArrayStorage::C128)
            }
            _ => None,
        };
        if let Some(storage) = storage {
            return NdArrayValue::from_storage(shape.to_vec(), storage)
                .map_err(|e| value_error(e.to_string()));
        }
    }
    let m2m: Vec<i64> = if shape.len() >= 2 {
        (0..shape.len() as i64).rev().collect()
    } else {
        Vec::new()
    };
    let mut host_layout = PJRT_Buffer_MemoryLayout {
        struct_size: PJRT_BUFFER_MEMORY_LAYOUT_STRUCT_SIZE,
        extension_start: ptr::null_mut(),
        layout: PJRT_Buffer_MemoryLayout_Union {
            tiled: PJRT_Buffer_MemoryLayout_Tiled {
                struct_size: PJRT_BUFFER_MEMORY_LAYOUT_TILED_STRUCT_SIZE,
                extension_start: ptr::null_mut(),
                minor_to_major: m2m.as_ptr(),
                minor_to_major_size: m2m.len(),
                tile_dims: ptr::null(),
                tile_dim_sizes: ptr::null(),
                num_tiles: 0,
            },
        },
        type_: 0, // PJRT_Buffer_MemoryLayout_Type_Tiled
    };
    let layout_ptr = if m2m.is_empty() {
        ptr::null_mut()
    } else {
        &mut host_layout
    };
    let mut dst = vec![0u8; size];
    // SAFETY: `dst`, `m2m`, and `host_layout` stay alive until `result.event` completes.
    let result = unsafe {
        buffer
            .to_host_buffer_raw(
                layout_ptr,
                if dst.is_empty() {
                    ptr::null_mut()
                } else {
                    dst.as_mut_ptr().cast::<c_void>()
                },
                dst.len(),
            )
            .map_err(buf_err)?
    };
    if let Some(event) = result.event {
        event
            .await_ready()
            .map_err(|e| runtime_error(format!("PJRT event error: {e}")))?;
    }
    bytes_to_host(&dst, shape.to_vec(), dtype)
}

/// Execute a compiled [`PjrtLoadedExecutable`] asynchronously on a single
/// device and return raw device [`PjrtBuffer`] outputs without requesting
/// `device_complete_events`. Callers synchronize via `block_until_ready()` or
/// `device_to_host()`.
fn with_arg_ptrs<R>(
    args: &[&Array],
    f: impl FnOnce(&[*mut PJRT_Buffer]) -> Result<R, CoreIrError>,
) -> Result<R, CoreIrError> {
    if args.len() <= 8 {
        let mut stack = [ptr::null_mut(); 8];
        for (slot, arg) in stack.iter_mut().zip(args) {
            let buffer = arg.as_buffer().ok_or_else(|| {
                value_error("execute_compiled requires device-backed Array arguments")
            })?;
            *slot = buffer.as_ptr();
        }
        return f(&stack[..args.len()]);
    }
    let mut arg_ptrs: Vec<*mut PJRT_Buffer> = Vec::with_capacity(args.len());
    for arg in args {
        let buffer = arg.as_buffer().ok_or_else(|| {
            value_error("execute_compiled requires device-backed Array arguments")
        })?;
        arg_ptrs.push(buffer.as_ptr());
    }
    f(&arg_ptrs)
}

/// Fast path for single-device, single-output compiled execution without heap
/// allocation for argument pointers (<= 8 args) or output vectors.
pub fn execute_compiled_single_raw(
    loaded: &PjrtLoadedExecutable,
    args: &[&Array],
    execute_device: Option<&PjrtDevice>,
) -> Result<PjrtBuffer, CoreIrError> {
    with_arg_ptrs(args, |arg_ptrs| {
        let argument_lists: [*const *mut PJRT_Buffer; 1] = [arg_ptrs.as_ptr()];
        // SAFETY: `PJRT_ExecuteOptions` is a C ABI struct where all-zero
        // pointers and counts mean "default / none".
        let mut options: PJRT_ExecuteOptions = unsafe { std::mem::zeroed() };
        options.struct_size = PJRT_EXECUTE_OPTIONS_SIZE;
        let device_ptr = execute_device.map_or(ptr::null_mut(), PjrtDevice::as_ptr);
        // SAFETY: `argument_lists`, `options`, and `device_ptr` remain valid
        // for the synchronous call.
        unsafe {
            loaded
                .execute_single_output_raw(
                    &mut options,
                    argument_lists.as_ptr(),
                    arg_ptrs.len(),
                    device_ptr,
                )
                .map_err(exec_err)
        }
    })
}

/// Synchronous fast path for single-device, single-output compiled execution
/// awaiting `device_complete_events` directly (no `PJRT_Buffer_ReadyEvent`).
pub fn execute_compiled_single_sync_raw(
    loaded: &PjrtLoadedExecutable,
    args: &[&Array],
    execute_device: Option<&PjrtDevice>,
) -> Result<PjrtBuffer, CoreIrError> {
    with_arg_ptrs(args, |arg_ptrs| {
        let argument_lists: [*const *mut PJRT_Buffer; 1] = [arg_ptrs.as_ptr()];
        let mut options: PJRT_ExecuteOptions = unsafe { std::mem::zeroed() };
        options.struct_size = PJRT_EXECUTE_OPTIONS_SIZE;
        let device_ptr = execute_device.map_or(ptr::null_mut(), PjrtDevice::as_ptr);
        unsafe {
            loaded
                .execute_single_output_sync_raw(
                    &mut options,
                    argument_lists.as_ptr(),
                    arg_ptrs.len(),
                    device_ptr,
                )
                .map_err(exec_err)
        }
    })
}

pub fn execute_compiled_raw(
    loaded: &PjrtLoadedExecutable,
    args: &[&Array],
    execute_device: Option<&PjrtDevice>,
) -> Result<Vec<PjrtBuffer>, CoreIrError> {
    with_arg_ptrs(args, |arg_ptrs| {
        let argument_lists: [*const *mut PJRT_Buffer; 1] = [arg_ptrs.as_ptr()];
        // SAFETY: `PJRT_ExecuteOptions` is a C ABI struct where all-zero pointers
        // and counts mean "default / none".
        let mut options: PJRT_ExecuteOptions = unsafe { std::mem::zeroed() };
        options.struct_size = PJRT_EXECUTE_OPTIONS_SIZE;
        let device_ptr = execute_device.map_or(ptr::null_mut(), PjrtDevice::as_ptr);

        // SAFETY: `argument_lists`, `options`, and the device pointer remain valid
        // for the synchronous call. Output readiness is tracked by each buffer's
        // own `ready_event()` so we do not allocate or block on extra events here.
        let result = unsafe {
            loaded
                .execute_with_outputs_raw(
                    &mut options,
                    argument_lists.as_ptr(),
                    1,
                    arg_ptrs.len(),
                    false,
                    device_ptr,
                )
                .map_err(exec_err)?
        };
        let mut out = Vec::with_capacity(result.outputs.iter().map(Vec::len).sum());
        for buffers in result.outputs {
            out.extend(buffers);
        }
        Ok(out)
    })
}

/// Execute a compiled [`PjrtLoadedExecutable`] on a single device with
/// device-backed [`Array`] arguments.
pub fn execute_compiled(
    loaded: &PjrtLoadedExecutable,
    args: &[&Array],
    execute_device: Option<&PjrtDevice>,
) -> Result<Vec<Array>, CoreIrError> {
    execute_compiled_raw(loaded, args, execute_device)?
        .into_iter()
        .map(Array::from_buffer)
        .collect()
}

/// Convenience helper returning the raw element type count from a [`PjrtBuffer`].
pub fn buffer_device_size(buffer: &PjrtBuffer) -> Result<usize, CoreIrError> {
    buffer.on_device_size_in_bytes().map_err(buf_err)
}
