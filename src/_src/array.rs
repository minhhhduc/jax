//! JAX `Array` container bridging host arrays and PJRT device buffers
//! (upstream `jax/_src/array.py`).
//!
//! `Array` stores either a [`HostArray`] (eager host substrate) or a
//! [`PjrtBuffer`] (owned handle on a real PJRT device). Unsupported dtypes and
//! operations return explicit errors rather than widening or fabricating values.

use std::fmt;

use jaxlib::pjrt_buffer::{PjrtBuffer, PjrtBufferError, PjrtBufferType};
use jaxlib::pjrt_client::PjrtDevice;
use num_bigint::BigInt;

use crate::_src::core::{AbstractValueRef, CoreIrError, ShapedArray, SourceError, SourceErrorClass};
use crate::_src::dtypes::{DType, itemsize_bits};
use crate::_src::host_array::HostArray;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn buffer_error(err: PjrtBufferError) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::RuntimeError,
        format!("PJRT buffer error: {err}"),
    ))
}

/// Map a JAX [`DType`] to its [`PjrtBufferType`] element type tag.
pub fn dtype_to_pjrt_type(dtype: DType) -> Option<PjrtBufferType> {
    Some(match dtype {
        DType::Bool => PjrtBufferType::Pred,
        DType::Int1 => PjrtBufferType::S1,
        DType::Int2 => PjrtBufferType::S2,
        DType::Int4 => PjrtBufferType::S4,
        DType::Int8 => PjrtBufferType::S8,
        DType::Int16 => PjrtBufferType::S16,
        DType::Int32 => PjrtBufferType::S32,
        DType::Int64 => PjrtBufferType::S64,
        DType::Uint1 => PjrtBufferType::U1,
        DType::Uint2 => PjrtBufferType::U2,
        DType::Uint4 => PjrtBufferType::U4,
        DType::Uint8 => PjrtBufferType::U8,
        DType::Uint16 => PjrtBufferType::U16,
        DType::Uint32 => PjrtBufferType::U32,
        DType::Uint64 => PjrtBufferType::U64,
        DType::Bfloat16 => PjrtBufferType::Bf16,
        DType::Float16 => PjrtBufferType::F16,
        DType::Float32 => PjrtBufferType::F32,
        DType::Float64 => PjrtBufferType::F64,
        DType::Complex64 => PjrtBufferType::C64,
        DType::Complex128 => PjrtBufferType::C128,
        _ => return None,
    })
}

/// Map a [`PjrtBufferType`] element type tag back to a JAX [`DType`].
pub fn pjrt_type_to_dtype(ty: PjrtBufferType) -> Option<DType> {
    Some(match ty {
        PjrtBufferType::Pred => DType::Bool,
        PjrtBufferType::S1 => DType::Int1,
        PjrtBufferType::S2 => DType::Int2,
        PjrtBufferType::S4 => DType::Int4,
        PjrtBufferType::S8 => DType::Int8,
        PjrtBufferType::S16 => DType::Int16,
        PjrtBufferType::S32 => DType::Int32,
        PjrtBufferType::S64 => DType::Int64,
        PjrtBufferType::U1 => DType::Uint1,
        PjrtBufferType::U2 => DType::Uint2,
        PjrtBufferType::U4 => DType::Uint4,
        PjrtBufferType::U8 => DType::Uint8,
        PjrtBufferType::U16 => DType::Uint16,
        PjrtBufferType::U32 => DType::Uint32,
        PjrtBufferType::U64 => DType::Uint64,
        PjrtBufferType::Bf16 => DType::Bfloat16,
        PjrtBufferType::F16 => DType::Float16,
        PjrtBufferType::F32 => DType::Float32,
        PjrtBufferType::F64 => DType::Float64,
        PjrtBufferType::C64 => DType::Complex64,
        PjrtBufferType::C128 => DType::Complex128,
        _ => return None,
    })
}

/// Validate the per-device buffer metadata before assembling an `Array`.
pub fn validate_per_device_array_contract(
    arrays: &[(&[usize], DType)],
    expected_shape: &[usize],
    expected_dtype: DType,
) -> Result<(), CoreIrError> {
    for (index, (shape, dtype)) in arrays.iter().enumerate() {
        if *dtype != expected_dtype {
            return Err(value_error(format!(
                "Input buffer {index} has dtype {dtype}, expected {expected_dtype}"
            )));
        }
        if *shape != expected_shape {
            return Err(value_error(format!(
                "Expected shard shape {expected_shape:?} doesn't match input buffer {index} shape {shape:?}"
            )));
        }
    }
    Ok(())
}

#[derive(Clone)]
enum ArrayStorage {
    Host(HostArray),
    Device(PjrtBuffer),
}

/// A JAX array backed by either host storage or an owned PJRT device buffer.
#[derive(Clone)]
pub struct Array {
    storage: ArrayStorage,
    shape: Vec<usize>,
    dtype: DType,
}

impl fmt::Debug for Array {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Array")
            .field("shape", &self.shape)
            .field("dtype", &self.dtype)
            .field("on_device", &self.is_on_device())
            .finish()
    }
}

impl Array {
    /// Wrap a [`HostArray`] as a host-backed [`Array`].
    pub fn from_host(host: HostArray) -> Self {
        let shape = host.shape().to_vec();
        let dtype = host.dtype();
        Self {
            storage: ArrayStorage::Host(host),
            shape,
            dtype,
        }
    }

    /// Wrap an owned [`PjrtBuffer`] with already-known shape and dtype,
    /// avoiding redundant PJRT metadata calls on steady-state execution.
    pub fn from_buffer_with_spec(buffer: PjrtBuffer, shape: Vec<usize>, dtype: DType) -> Self {
        Self {
            storage: ArrayStorage::Device(buffer),
            shape,
            dtype,
        }
    }

    /// Wrap an owned [`PjrtBuffer`] as a device-backed [`Array`].
    pub fn from_buffer(buffer: PjrtBuffer) -> Result<Self, CoreIrError> {
        let element_type = buffer.element_type().map_err(buffer_error)?;
        let dtype = pjrt_type_to_dtype(element_type).ok_or_else(|| {
            value_error(format!("unsupported PJRT buffer element type: {element_type:?}"))
        })?;
        let dims = buffer.dimensions().map_err(buffer_error)?;
        let mut shape = Vec::with_capacity(dims.len());
        for dim in dims {
            if dim < 0 {
                return Err(value_error(format!("negative buffer dimension: {dim}")));
            }
            shape.push(usize::try_from(dim).map_err(|_| value_error("dimension overflows usize"))?);
        }
        Ok(Self {
            storage: ArrayStorage::Device(buffer),
            shape,
            dtype,
        })
    }

    /// Return the array shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Return the array element dtype.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Return the array rank (number of dimensions).
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Return the total number of elements.
    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }

    /// Return the leading dimension, matching Python's `len(array)` error for
    /// scalar arrays.
    pub fn len(&self) -> Result<usize, CoreIrError> {
        self.shape
            .first()
            .copied()
            .ok_or_else(|| value_error("len() of unsized object"))
    }

    /// Return the logical byte size exposed by the array contract.
    pub fn nbytes(&self) -> Result<usize, CoreIrError> {
        if let ArrayStorage::Device(buffer) = &self.storage {
            return buffer.on_device_size_in_bytes().map_err(buffer_error);
        }
        let bytes_per_element = usize::from(
            itemsize_bits(self.dtype).map_err(|error| value_error(error.to_string()))?,
        )
        .div_ceil(8);
        self.size()
            .checked_mul(bytes_per_element)
            .ok_or_else(|| value_error("array byte size overflow"))
    }

    /// Return whether this array is backed by a PJRT device buffer.
    pub fn is_on_device(&self) -> bool {
        matches!(self.storage, ArrayStorage::Device(_))
    }

    /// Return whether this array was explicitly placed on a device.
    pub fn committed(&self) -> bool {
        self.is_on_device()
    }

    /// A host array is local by construction; a device array delegates the
    /// addressability decision to its PJRT device.
    pub fn is_fully_addressable(&self) -> Result<bool, CoreIrError> {
        match &self.storage {
            ArrayStorage::Host(_) => Ok(true),
            ArrayStorage::Device(buffer) => {
                let device = buffer.device().map_err(buffer_error)?;
                device.is_addressable().map_err(|error| {
                    value_error(format!("PJRT device addressability error: {error}"))
                })
            }
        }
    }

    /// The current container represents one logical buffer, so it is fully
    /// replicated until a sharded Array representation is introduced.
    pub fn is_fully_replicated(&self) -> bool {
        true
    }

    /// Wait for the device buffer's PJRT readiness event.
    pub fn block_until_ready(&self) -> Result<(), CoreIrError> {
        if let ArrayStorage::Device(buffer) = &self.storage {
            buffer
                .ready_event()
                .map_err(buffer_error)?
                .await_ready()
                .map_err(|error| value_error(format!("PJRT await_ready error: {error}")))?;
        }
        Ok(())
    }

    /// Return the [`ShapedArray`] describing this array's shape and dtype.
    pub fn shaped_array(&self) -> ShapedArray {
        ShapedArray::new(
            self.shape.iter().map(|&d| BigInt::from(d)).collect(),
            self.dtype,
            false,
        )
    }

    /// Return the [`AbstractValueRef`] (`ShapedArray`) describing this array.
    pub fn aval(&self) -> AbstractValueRef {
        AbstractValueRef::new(self.shaped_array())
    }

    /// Materialize this array on the host as a [`HostArray`].
    ///
    /// For eligible CPU PJRT buffers with default row-major layout, reads
    /// directly through [`PjrtBuffer::cpu_zero_copy_view`] before falling back
    /// to [`crate::_src::dispatch::device_to_host`].
    pub fn to_host(&self) -> Result<HostArray, CoreIrError> {
        match &self.storage {
            ArrayStorage::Host(host) => Ok(host.clone()),
            ArrayStorage::Device(buffer) => {
                if let Ok(Some(view)) = buffer.cpu_zero_copy_view() {
                    let host = crate::_src::dispatch::bytes_to_host(
                        view.as_bytes(),
                        self.shape.clone(),
                        self.dtype,
                    )?;
                    let _ = view.release();
                    return Ok(host);
                }
                crate::_src::dispatch::device_to_host(self)
            }
        }
    }

    /// Copy `Float32` array contents into a flat `Vec<f32>`.
    ///
    /// Uses [`PjrtBuffer::cpu_zero_copy_view`] directly on eligible CPU
    /// buffers, falling back to [`crate::_src::dispatch::device_to_host`].
    pub fn as_f32_vec(&self) -> Result<Vec<f32>, CoreIrError> {
        if self.dtype != DType::Float32 {
            return Err(value_error(format!(
                "as_f32_vec requires Float32 array, got {}",
                self.dtype
            )));
        }
        match &self.storage {
            ArrayStorage::Host(host) => match host.storage() {
                crate::_src::host_array::HostStorage::F32(values) => Ok(values.clone()),
                _ => Err(value_error("host array storage mismatch for Float32")),
            },
            ArrayStorage::Device(buffer) => {
                if let Ok(Some(view)) = buffer.cpu_zero_copy_view() {
                    let bytes = view.as_bytes();
                    let expected = self
                        .size()
                        .checked_mul(4)
                        .ok_or_else(|| value_error("array byte size overflow"))?;
                    if bytes.len() == expected {
                        let out = bytes
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        let _ = view.release();
                        return Ok(out);
                    }
                    let _ = view.release();
                }
                let host = crate::_src::dispatch::device_to_host(self)?;
                match host.storage() {
                    crate::_src::host_array::HostStorage::F32(values) => Ok(values.clone()),
                    _ => Err(value_error("device_get storage mismatch for Float32")),
                }
            }
        }
    }

    /// Return a reference to the backing [`HostArray`] if host-backed.
    pub fn as_host(&self) -> Option<&HostArray> {
        match &self.storage {
            ArrayStorage::Host(host) => Some(host),
            ArrayStorage::Device(_) => None,
        }
    }

    /// Return a reference to the backing [`PjrtBuffer`] if device-backed.
    pub fn as_buffer(&self) -> Option<&PjrtBuffer> {
        match &self.storage {
            ArrayStorage::Host(_) => None,
            ArrayStorage::Device(buffer) => Some(buffer),
        }
    }

    /// Return the owning PJRT device if device-backed.
    pub fn device(&self) -> Result<Option<PjrtDevice>, CoreIrError> {
        match &self.storage {
            ArrayStorage::Host(_) => Ok(None),
            ArrayStorage::Device(buffer) => Ok(Some(buffer.device().map_err(buffer_error)?)),
        }
    }

    /// Report whether a device-backed buffer has been deleted.
    pub fn is_deleted(&self) -> Result<bool, CoreIrError> {
        match &self.storage {
            ArrayStorage::Host(_) => Ok(false),
            ArrayStorage::Device(buffer) => buffer.is_deleted().map_err(buffer_error),
        }
    }

    /// Delete the underlying device buffer, if device-backed.
    pub fn delete(&self) -> Result<(), CoreIrError> {
        match &self.storage {
            ArrayStorage::Host(_) => Ok(()),
            ArrayStorage::Device(buffer) => buffer.delete().map_err(buffer_error),
        }
    }
}
