//! Device transfer and compiled-executable dispatch bridge
//! (upstream `jax/_src/dispatch.py`).
//!
//! Connects [`Array`], typed [`ndarray::ArrayViewD`]/[`ndarray::ArrayD`] host
//! views, and `jaxlib`'s PJRT buffer/executable bindings. No fallback backend
//! is fabricated: device operations require a real
//! [`PjrtClient`]/[`PjrtDevice`]/[`PjrtLoadedExecutable`].

use core::ffi::c_void;
use std::ptr;

use jaxlib::_jax::guard_lib::{self, TransferGuardLevel};
use jaxlib::pjrt_buffer::{
    PJRT_BUFFER_MEMORY_LAYOUT_STRUCT_SIZE, PJRT_BUFFER_MEMORY_LAYOUT_TILED_STRUCT_SIZE,
    PJRT_Buffer, PJRT_Buffer_MemoryLayout, PJRT_Buffer_MemoryLayout_Tiled,
    PJRT_Buffer_MemoryLayout_Union, PjrtBuffer, PjrtBufferError, PjrtHostBufferSemantics,
};
use jaxlib::pjrt_client::{PjrtClient, PjrtDevice};
use jaxlib::pjrt_executable::{
    PJRT_EXECUTE_OPTIONS_SIZE, PJRT_ExecuteOptions, PjrtExecutableError, PjrtLoadedExecutable,
};
use ndarray::{ArrayD, ArrayViewD, IxDyn};

use crate::_src::array::{Array, PjrtElement};
use crate::_src::core::{
    CoreIrError, Jaxpr, PrimitiveRef, runtime_error, subjaxprs, value_error,
};
use crate::_src::dtypes::DType;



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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TransferGuardAction {
    Allow,
    Log,
    Disallow,
}

fn transfer_guard_action(level: TransferGuardLevel, explicit: bool) -> TransferGuardAction {
    match level {
        TransferGuardLevel::Allow => TransferGuardAction::Allow,
        TransferGuardLevel::Log => {
            if explicit {
                TransferGuardAction::Allow
            } else {
                TransferGuardAction::Log
            }
        }
        TransferGuardLevel::Disallow => {
            if explicit {
                TransferGuardAction::Allow
            } else {
                TransferGuardAction::Disallow
            }
        }
        TransferGuardLevel::LogExplicit => TransferGuardAction::Log,
        TransferGuardLevel::DisallowExplicit => TransferGuardAction::Disallow,
    }
}

fn apply_transfer_guard(
    direction: &str,
    level: Option<TransferGuardLevel>,
    global_level: Option<TransferGuardLevel>,
    explicit: bool,
    shape: &[usize],
    dtype: DType,
) -> Result<(), CoreIrError> {
    let effective = level.or(global_level).unwrap_or(TransferGuardLevel::Allow);
    match transfer_guard_action(effective, explicit) {
        TransferGuardAction::Allow => Ok(()),
        TransferGuardAction::Log => {
            eprintln!("WARNING: {direction} transfer: shape={shape:?}, dtype={dtype}");
            Ok(())
        }
        TransferGuardAction::Disallow => Err(value_error(format!(
            "Disallowed {direction} transfer: shape={shape:?}, dtype={dtype}"
        ))),
    }
}

/// Execute `f` inside an explicit `device_put` transfer-guard scope
/// (upstream `config.explicit_device_put_scope`).
pub(crate) fn with_explicit_device_put<R>(f: impl FnOnce() -> R) -> R {
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            guard_lib::thread_local_state().set_explicit_device_put(self.0);
        }
    }
    let tls = guard_lib::thread_local_state();
    let prev = tls.explicit_device_put();
    tls.set_explicit_device_put(true);
    let _guard = Guard(prev);
    f()
}

/// Execute `f` inside an explicit `device_get` transfer-guard scope
/// (upstream `config.explicit_device_get_scope`).
pub(crate) fn with_explicit_device_get<R>(f: impl FnOnce() -> R) -> R {
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            guard_lib::thread_local_state().set_explicit_device_get(self.0);
        }
    }
    let tls = guard_lib::thread_local_state();
    let prev = tls.explicit_device_get();
    tls.set_explicit_device_get(true);
    let _guard = Guard(prev);
    f()
}

/// Enforce the host-to-device transfer guard (upstream `ApplyTransferGuardToHostToDevice`).
pub fn check_transfer_guard_host_to_device(
    shape: &[usize],
    dtype: DType,
) -> Result<(), CoreIrError> {
    let tls = guard_lib::thread_local_state();
    let global = guard_lib::global_state();
    apply_transfer_guard(
        "host-to-device",
        tls.host_to_device(),
        global.host_to_device(),
        tls.explicit_device_put(),
        shape,
        dtype,
    )
}

/// Enforce the device-to-device transfer guard (upstream `ApplyTransferGuardToDeviceToDevice`).
pub fn check_transfer_guard_device_to_device(
    shape: &[usize],
    dtype: DType,
) -> Result<(), CoreIrError> {
    let tls = guard_lib::thread_local_state();
    let global = guard_lib::global_state();
    apply_transfer_guard(
        "device-to-device",
        tls.device_to_device(),
        global.device_to_device(),
        tls.explicit_device_put(),
        shape,
        dtype,
    )
}

/// Enforce the device-to-host transfer guard (upstream `ApplyTransferGuardToDeviceToHost`).
pub fn check_transfer_guard_device_to_host(
    shape: &[usize],
    dtype: DType,
) -> Result<(), CoreIrError> {
    let tls = guard_lib::thread_local_state();
    let global = guard_lib::global_state();
    apply_transfer_guard(
        "device-to-host",
        tls.device_to_host(),
        global.device_to_host(),
        tls.explicit_device_get(),
        shape,
        dtype,
    )
}

fn checked_element_count(shape: &[usize]) -> Result<usize, CoreIrError> {
    shape.iter().try_fold(1usize, |count, &dimension| {
        count
            .checked_mul(dimension)
            .ok_or_else(|| value_error("array size overflow"))
    })
}

fn row_major_m2m(rank: usize) -> Vec<i64> {
    if rank >= 2 {
        (0..rank as i64).rev().collect()
    } else {
        Vec::new()
    }
}

fn row_major_layout(m2m: &[i64]) -> PJRT_Buffer_MemoryLayout {
    PJRT_Buffer_MemoryLayout {
        struct_size: PJRT_BUFFER_MEMORY_LAYOUT_STRUCT_SIZE,
        extension_start: ptr::null_mut(),
        layout: PJRT_Buffer_MemoryLayout_Union {
            tiled: PJRT_Buffer_MemoryLayout_Tiled {
                struct_size: PJRT_BUFFER_MEMORY_LAYOUT_TILED_STRUCT_SIZE,
                extension_start: ptr::null_mut(),
                minor_to_major: if m2m.is_empty() {
                    ptr::null()
                } else {
                    m2m.as_ptr()
                },
                minor_to_major_size: m2m.len(),
                tile_dims: ptr::null(),
                tile_dim_sizes: ptr::null(),
                num_tiles: 0,
            },
        },
        type_: 0, // PJRT_Buffer_MemoryLayout_Type_Tiled
    }
}

/// Encode a host [`ArrayViewD`] into little-endian contiguous row-major bytes.
///
/// Handles arbitrary strided, transposed, reversed, broadcast, 0-D scalar, and
/// empty views by traversing elements in logical C order.
pub fn host_to_bytes<T: PjrtElement>(host: ArrayViewD<'_, T>) -> Vec<u8> {
    if host.is_empty() {
        return Vec::new();
    }
    if cfg!(target_endian = "little") && T::RAW_H2D_OK {
        if let Some(slice) = host.as_slice() {
            let byte_len = std::mem::size_of_val(slice);
            // SAFETY: `T` is a sealed `PjrtElement` with `RAW_H2D_OK == true`
            // (plain numeric or `Complex32`/`Complex64` with zero padding and
            // compile-time verified layout); `slice` is initialized and valid
            // for `byte_len` bytes.
            return unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), byte_len) }
                .to_vec();
        }
    }
    let mut out = Vec::with_capacity(host.len().saturating_mul(T::BYTE_WIDTH));
    for &elem in host.iter() {
        elem.write_le_bytes(&mut out);
    }
    out
}

/// Decode little-endian contiguous row-major bytes into a host [`ArrayD`] of `T`.
pub fn bytes_to_host<T: PjrtElement>(
    bytes: &[u8],
    shape: Vec<usize>,
) -> Result<ArrayD<T>, CoreIrError> {
    let count = checked_element_count(&shape)?;
    let expected = count
        .checked_mul(T::BYTE_WIDTH)
        .ok_or_else(|| value_error("array byte size overflow"))?;
    if bytes.len() != expected {
        return Err(value_error(format!(
            "byte length mismatch for {} array: expected {expected}, got {}",
            T::DTYPE,
            bytes.len()
        )));
    }
    let mut values = Vec::with_capacity(count);
    if count > 0 {
        for chunk in bytes.chunks_exact(T::BYTE_WIDTH) {
            values.push(T::read_le_bytes(chunk));
        }
    }
    ArrayD::from_shape_vec(IxDyn(&shape), values).map_err(|e| value_error(e.to_string()))
}

/// Transfer a host [`ArrayViewD`] onto `device`, returning a device-backed [`Array`].
///
/// Handles contiguous, strided/transposed/reversed, 0-D scalar, and empty
/// shapes without unsafe reinterpretation of `bool` or non-contiguous views.
pub fn host_to_device<T: PjrtElement>(
    client: &PjrtClient,
    device: &PjrtDevice,
    host: ArrayViewD<'_, T>,
) -> Result<Array, CoreIrError> {
    check_transfer_guard_host_to_device(host.shape(), T::DTYPE)?;
    if device.client().as_ptr() != client.as_ptr() {
        return Err(value_error(
            "target device does not belong to the supplied PJRT client",
        ));
    }
    let shape = host.shape().to_vec();
    let dims: Vec<i64> = shape
        .iter()
        .map(|&d| i64::try_from(d).map_err(|_| value_error("dimension overflows i64")))
        .collect::<Result<_, _>>()?;
    // Declare any materialized host byte buffer before `result` so it strictly
    // outlives both the native call and `done_with_host_buffer` even on error
    // or unwind.
    let is_empty = host.is_empty();
    let owned_bytes: Option<Vec<u8>> = if is_empty {
        None
    } else if cfg!(target_endian = "little") && T::RAW_H2D_OK && host.as_slice().is_some() {
        None
    } else {
        Some(host_to_bytes(host.view()))
    };
    let data_ptr: *const c_void = if is_empty {
        ptr::null()
    } else if let Some(ref bytes) = owned_bytes {
        bytes.as_ptr().cast::<c_void>()
    } else {
        host.as_slice()
            .expect("contiguous slice checked above")
            .as_ptr()
            .cast::<c_void>()
    };
    // SAFETY: `device` belongs to `client` (verified above). When non-empty,
    // `data_ptr` points to `host.len() * T::BYTE_WIDTH` initialized contiguous
    // little-endian bytes (`owned_bytes` or `host`'s contiguous slice for a
    // sealed `RAW_H2D_OK` element type). When empty, `data_ptr` is null and
    // `dims` carries the zero-sized shape. `dims` and the backing host storage
    // stay alive across the synchronous call and `done_with_host_buffer`.
    let result = unsafe {
        client
            .buffer_from_host_buffer_raw(
                data_ptr,
                T::PJRT_TYPE,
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
    drop(owned_bytes);
    Ok(Array::from_buffer_with_spec(result.buffer, shape, T::DTYPE))
}

/// Transfer an existing device-backed [`Array`] onto `device`.
///
/// Reuses the array handle when already on `device` (matching JAX `REUSE_INPUT`
/// and PJRT's same-device restriction on `PJRT_Buffer_CopyToDevice`), uses
/// `PjrtBuffer::copy_to_device_raw` for same-client device-to-device copies,
/// and stages raw host bytes for cross-client copies.
pub fn device_to_device(
    client: &PjrtClient,
    device: &PjrtDevice,
    array: &Array,
) -> Result<Array, CoreIrError> {
    if device.client().as_ptr() != client.as_ptr() {
        return Err(value_error(
            "target device does not belong to the supplied PJRT client",
        ));
    }
    let buffer = array.buffer();
    let src_device = buffer.device().map_err(buf_err)?;
    if src_device.as_ptr() == device.as_ptr() {
        return Ok(array.clone());
    }
    check_transfer_guard_device_to_device(array.shape(), array.dtype())?;
    if src_device.client().as_ptr() == client.as_ptr() {
        // SAFETY: `src_device` and `device` belong to the same `PjrtClient`
        // (verified above), and both `buffer` and `device` remain live across
        // the native call.
        let copied = unsafe { buffer.copy_to_device_raw(device.as_ptr()).map_err(buf_err)? };
        return Ok(Array::from_buffer_with_spec(
            copied,
            array.shape().to_vec(),
            array.dtype(),
        ));
    }
    // Cross-client device-to-device transfer via raw logical host bytes.
    let element_type = buffer.element_type().map_err(buf_err)?;
    let dims = buffer.dimensions().map_err(buf_err)?;
    let m2m = row_major_m2m(dims.len());
    let mut host_layout = row_major_layout(&m2m);
    let layout_ptr = if m2m.is_empty() {
        ptr::null_mut()
    } else {
        &mut host_layout
    };
    // SAFETY: Null `dst` performs the documented PJRT size query; `m2m` and
    // `host_layout` remain live for the synchronous call.
    let required_size = unsafe {
        buffer
            .to_host_buffer_raw(layout_ptr, ptr::null_mut(), 0)
            .map_err(buf_err)?
    }
    .required_size;
    let mut staging = vec![0u8; required_size];
    if required_size == 0 {
        buffer
            .ready_event()
            .map_err(buf_err)?
            .await_ready()
            .map_err(|e| runtime_error(format!("PJRT event error: {e}")))?;
    } else {
        // SAFETY: `staging` is writable with length `required_size > 0` and
        // stays alive and unread until `event.await_ready()` completes.
        let copy = unsafe {
            buffer
                .to_host_buffer_raw(
                    layout_ptr,
                    staging.as_mut_ptr().cast::<c_void>(),
                    required_size,
                )
                .map_err(buf_err)?
        };
        if let Some(event) = copy.event {
            event
                .await_ready()
                .map_err(|e| runtime_error(format!("PJRT event error: {e}")))?;
        }
    }
    // SAFETY: `device` belongs to `client`, `staging` holds `required_size`
    // initialized bytes (or null when empty), and `staging` and `dims` stay
    // alive across `done_with_host_buffer.await_ready()`.
    let upload = unsafe {
        client
            .buffer_from_host_buffer_raw(
                if staging.is_empty() {
                    ptr::null()
                } else {
                    staging.as_ptr().cast::<c_void>()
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
    upload
        .done_with_host_buffer
        .await_ready()
        .map_err(|e| runtime_error(format!("PJRT event error: {e}")))?;
    drop(staging);
    Ok(Array::from_buffer_with_spec(
        upload.buffer,
        array.shape().to_vec(),
        array.dtype(),
    ))
}

/// Copy a device-backed [`Array`] back to host storage as an [`ArrayD`] of `T`.
///
/// Verifies both the array's declared dtype/shape and the underlying native
/// [`PjrtBuffer`]'s element type and dimensions before transferring. Empty
/// shapes await readiness without issuing a null-pointer size query, and `bool`
/// transfers stage through `u8` so foreign bytes can never create invalid
/// `bool` bit patterns.
pub fn device_to_host<T: PjrtElement>(array: &Array) -> Result<ArrayD<T>, CoreIrError> {
    if array.dtype() != T::DTYPE {
        return Err(value_error(format!(
            "dtype mismatch in device_to_host: array has dtype {}, requested {}",
            array.dtype(),
            T::DTYPE
        )));
    }
    let buffer = array.buffer();
    let native_ty = buffer.element_type().map_err(buf_err)?;
    if native_ty != T::PJRT_TYPE {
        return Err(value_error(format!(
            "PJRT buffer element type mismatch: buffer has {:?}, requested {:?} ({})",
            native_ty,
            T::PJRT_TYPE,
            T::DTYPE
        )));
    }
    let shape = array.shape();
    let native_dims = buffer.dimensions().map_err(buf_err)?;
    if native_dims.len() != shape.len()
        || native_dims
            .iter()
            .zip(shape.iter())
            .any(|(&nd, &sd)| usize::try_from(nd).ok() != Some(sd))
    {
        return Err(value_error(format!(
            "PJRT buffer shape mismatch: buffer has {:?}, array has {:?}",
            native_dims, shape
        )));
    }
    check_transfer_guard_device_to_host(shape, T::DTYPE)?;
    let count = checked_element_count(shape)?;
    // Use unpadded logical host byte size, NOT `on_device_size_in_bytes()`:
    // TPU buffers are padded to tile alignment, while `PJRT_Buffer_ToHostBuffer`
    // transfers row-major unpadded host bytes.
    let size = count
        .checked_mul(T::BYTE_WIDTH)
        .ok_or_else(|| value_error("array byte size overflow"))?;
    if count == 0 {
        buffer
            .ready_event()
            .map_err(buf_err)?
            .await_ready()
            .map_err(|e| runtime_error(format!("PJRT event error: {e}")))?;
        return ArrayD::from_shape_vec(IxDyn(shape), Vec::new())
            .map_err(|e| value_error(e.to_string()));
    }
    let m2m = row_major_m2m(shape.len());
    let mut host_layout = row_major_layout(&m2m);
    let layout_ptr = if m2m.is_empty() {
        ptr::null_mut()
    } else {
        &mut host_layout
    };
    if cfg!(target_endian = "little") && T::RAW_D2H_OK {
        let mut dst = vec![T::default(); count];
        debug_assert_eq!(std::mem::size_of_val(dst.as_slice()), size);
        // SAFETY: `T` is a sealed `PjrtElement` with `RAW_D2H_OK == true`
        // (plain numeric or `Complex32`/`Complex64` with zero padding and no
        // invalid bit patterns; `bool` is excluded). `native_ty` and
        // `native_dims` were verified above, `dst` is initialized and aligned
        // for `T` with byte size `size > 0`, `m2m` and `host_layout` live for
        // the synchronous call, and `dst` stays alive and unread until
        // `event.await_ready()` finishes.
        let result = unsafe {
            buffer
                .to_host_buffer_raw(layout_ptr, dst.as_mut_ptr().cast::<c_void>(), size)
                .map_err(buf_err)?
        };
        if let Some(event) = result.event {
            event
                .await_ready()
                .map_err(|e| runtime_error(format!("PJRT event error: {e}")))?;
        }
        return ArrayD::from_shape_vec(IxDyn(shape), dst).map_err(|e| value_error(e.to_string()));
    }
    let mut dst = vec![0u8; size];
    // SAFETY: `dst` is writable with byte length `size > 0`, `m2m` and
    // `host_layout` live for the synchronous call, and `dst` stays alive and
    // unread until `event.await_ready()` completes.
    let result = unsafe {
        buffer
            .to_host_buffer_raw(layout_ptr, dst.as_mut_ptr().cast::<c_void>(), dst.len())
            .map_err(buf_err)?
    };
    if let Some(event) = result.event {
        event
            .await_ready()
            .map_err(|e| runtime_error(format!("PJRT event error: {e}")))?;
    }
    bytes_to_host::<T>(&dst, shape.to_vec())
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
            *slot = arg.buffer().as_ptr();
        }
        return f(&stack[..args.len()]);
    }
    let arg_ptrs: Vec<*mut PJRT_Buffer> = args.iter().map(|arg| arg.buffer().as_ptr()).collect();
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
