//! JAX `Array` container owning a PJRT device buffer
//! (upstream `jax/_src/array.py`).
//!
//! Every [`Array`] owns a [`PjrtBuffer`] on a real PJRT device: no host storage
//! backs an array. Host values cross the boundary only through the typed
//! [`crate::_src::dispatch`] transfers, which take [`ndarray::ArrayViewD`]
//! inputs and return [`ndarray::ArrayD`] outputs for a caller-chosen
//! [`PjrtElement`]. Unsupported dtypes and operations return explicit errors
//! rather than widening or fabricating values.

use std::fmt;

use jaxlib::pjrt_buffer::{PjrtBuffer, PjrtBufferError, PjrtBufferType};
use jaxlib::pjrt_client::PjrtDevice;
use ndarray::{ArrayD, ArrayViewD};
use num_bigint::BigInt;
use num_complex::{Complex32, Complex64};

use crate::_src::core::{value_error, AbstractValueRef, CoreIrError, ShapedArray, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;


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
        DType::Float8E8M0Fnu => PjrtBufferType::F8e8m0fn,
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
        PjrtBufferType::F8e8m0fn => DType::Float8E8M0Fnu,
        PjrtBufferType::F16 => DType::Float16,
        PjrtBufferType::F32 => DType::Float32,
        PjrtBufferType::F64 => DType::Float64,
        PjrtBufferType::C64 => DType::Complex64,
        PjrtBufferType::C128 => DType::Complex128,
        _ => return None,
    })
}

mod sealed {
    pub trait Sealed {}
}

/// Host element type that can cross a PJRT transfer boundary.
///
/// Sealed to the exact Rust types whose layout and JAX [`DType`] mapping are
/// verified by this crate, preventing unsound external implementations at the
/// PJRT FFI boundary. Types without a lossless `ndarray` representation
/// (`Float16`, `Bfloat16`) are deliberately absent so unsupported transfers
/// report explicit errors rather than widening or fabricating values.
pub trait PjrtElement: sealed::Sealed + Copy + Default + 'static {
    /// JAX dtype transferred for `Self`.
    const DTYPE: DType;
    /// Matching PJRT buffer element type tag.
    const PJRT_TYPE: PjrtBufferType;
    /// Contiguous host byte width for one element.
    const BYTE_WIDTH: usize;
    /// Whether contiguous little-endian `&[Self]` bytes may be read directly on
    /// host-to-device transfer without per-element encoding.
    const RAW_H2D_OK: bool;
    /// Whether little-endian PJRT host bytes may be written directly into
    /// `Vec<Self>` on device-to-host transfer.
    ///
    /// Deliberately `false` for `bool` so foreign non-0/1 bytes are normalized
    /// via `u8` instead of creating an invalid `bool` bit pattern.
    const RAW_D2H_OK: bool;

    /// Encode one element into little-endian bytes.
    fn write_le_bytes(self, out: &mut Vec<u8>);

    /// Decode one element from a slice of length `Self::BYTE_WIDTH`.
    fn read_le_bytes(bytes: &[u8]) -> Self;
}

impl sealed::Sealed for bool {}
impl PjrtElement for bool {
    const DTYPE: DType = DType::Bool;
    const PJRT_TYPE: PjrtBufferType = PjrtBufferType::Pred;
    const BYTE_WIDTH: usize = 1;
    const RAW_H2D_OK: bool = false;
    const RAW_D2H_OK: bool = false;

    fn write_le_bytes(self, out: &mut Vec<u8>) {
        out.push(u8::from(self));
    }

    fn read_le_bytes(bytes: &[u8]) -> Self {
        bytes[0] != 0
    }
}

macro_rules! pjrt_numeric_element {
    ($($ty:ty => ($dtype:expr, $pjrt:expr)),* $(,)?) => {
        $(
            impl sealed::Sealed for $ty {}
            impl PjrtElement for $ty {
                const DTYPE: DType = $dtype;
                const PJRT_TYPE: PjrtBufferType = $pjrt;
                const BYTE_WIDTH: usize = std::mem::size_of::<$ty>();
                const RAW_H2D_OK: bool = true;
                const RAW_D2H_OK: bool = true;

                fn write_le_bytes(self, out: &mut Vec<u8>) {
                    out.extend_from_slice(&self.to_le_bytes());
                }

                fn read_le_bytes(bytes: &[u8]) -> Self {
                    Self::from_le_bytes(bytes.try_into().expect("checked byte width"))
                }
            }
        )*
    };
}

pjrt_numeric_element! {
    i8 => (DType::Int8, PjrtBufferType::S8),
    i16 => (DType::Int16, PjrtBufferType::S16),
    i32 => (DType::Int32, PjrtBufferType::S32),
    i64 => (DType::Int64, PjrtBufferType::S64),
    u8 => (DType::Uint8, PjrtBufferType::U8),
    u16 => (DType::Uint16, PjrtBufferType::U16),
    u32 => (DType::Uint32, PjrtBufferType::U32),
    u64 => (DType::Uint64, PjrtBufferType::U64),
    f32 => (DType::Float32, PjrtBufferType::F32),
    f64 => (DType::Float64, PjrtBufferType::F64),
}

impl sealed::Sealed for Complex32 {}
impl PjrtElement for Complex32 {
    const DTYPE: DType = DType::Complex64;
    const PJRT_TYPE: PjrtBufferType = PjrtBufferType::C64;
    const BYTE_WIDTH: usize = 2 * std::mem::size_of::<f32>();
    const RAW_H2D_OK: bool = true;
    const RAW_D2H_OK: bool = true;

    fn write_le_bytes(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.re.to_le_bytes());
        out.extend_from_slice(&self.im.to_le_bytes());
    }

    fn read_le_bytes(bytes: &[u8]) -> Self {
        Self::new(
            f32::from_le_bytes(bytes[0..4].try_into().expect("checked byte width")),
            f32::from_le_bytes(bytes[4..8].try_into().expect("checked byte width")),
        )
    }
}

impl sealed::Sealed for Complex64 {}
impl PjrtElement for Complex64 {
    const DTYPE: DType = DType::Complex128;
    const PJRT_TYPE: PjrtBufferType = PjrtBufferType::C128;
    const BYTE_WIDTH: usize = 2 * std::mem::size_of::<f64>();
    const RAW_H2D_OK: bool = true;
    const RAW_D2H_OK: bool = true;

    fn write_le_bytes(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.re.to_le_bytes());
        out.extend_from_slice(&self.im.to_le_bytes());
    }

    fn read_le_bytes(bytes: &[u8]) -> Self {
        Self::new(
            f64::from_le_bytes(bytes[0..8].try_into().expect("checked byte width")),
            f64::from_le_bytes(bytes[8..16].try_into().expect("checked byte width")),
        )
    }
}

const _: () = {
    assert!(std::mem::size_of::<bool>() == 1);
    assert!(std::mem::size_of::<Complex32>() == 2 * std::mem::size_of::<f32>());
    assert!(std::mem::align_of::<Complex32>() == std::mem::align_of::<f32>());
    assert!(std::mem::offset_of!(Complex32, re) == 0);
    assert!(std::mem::offset_of!(Complex32, im) == std::mem::size_of::<f32>());
    assert!(std::mem::size_of::<Complex64>() == 2 * std::mem::size_of::<f64>());
    assert!(std::mem::align_of::<Complex64>() == std::mem::align_of::<f64>());
    assert!(std::mem::offset_of!(Complex64, re) == 0);
    assert!(std::mem::offset_of!(Complex64, im) == std::mem::size_of::<f64>());
};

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

/// A JAX array backed by an owned PJRT device buffer.
#[derive(Clone)]
pub struct Array {
    buffer: PjrtBuffer,
    shape: Vec<usize>,
    dtype: DType,
    pub(crate) committed: bool,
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
    /// Transfer a host [`ArrayViewD`] onto the active default PJRT device,
    /// returning a device-backed [`Array`].
    ///
    /// This performs an implicit host-to-device transfer subject to transfer
    /// guards; use [`crate::_src::api::device_put`] or
    /// [`crate::_src::api::device_put_default`] for explicit transfers.
    pub fn from_host<T: PjrtElement>(host: ArrayViewD<'_, T>) -> Result<Self, CoreIrError> {
        let (client, device) = crate::_src::api::default_device_or_cpu()?;
        crate::_src::dispatch::host_to_device(&client, &device, host)
    }

    /// Wrap an owned [`PjrtBuffer`] with already-known shape and dtype,
    /// avoiding redundant PJRT metadata calls on steady-state execution.
    pub fn from_buffer_with_spec(buffer: PjrtBuffer, shape: Vec<usize>, dtype: DType) -> Self {
        Self {
            buffer,
            shape,
            dtype,
            committed: true,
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
            buffer,
            shape,
            dtype,
            committed: true,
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
            .ok_or_else(|| crate::_src::core::type_error("len() of unsized object"))
    }

    /// Return the device-side byte size reported by PJRT.
    pub fn nbytes(&self) -> Result<usize, CoreIrError> {
        self.buffer.on_device_size_in_bytes().map_err(buffer_error)
    }

    /// Return whether this array is backed by a PJRT device buffer.
    ///
    /// Always `true`: an `Array` cannot exist without device storage.
    pub fn is_on_device(&self) -> bool {
        true
    }

    /// Return whether this array was explicitly placed on a device.
    pub fn committed(&self) -> bool {
        self.committed
    }

    /// A device array delegates the addressability decision to its PJRT device.
    pub fn is_fully_addressable(&self) -> Result<bool, CoreIrError> {
        let device = self.buffer.device().map_err(buffer_error)?;
        device.is_addressable().map_err(|error| {
            value_error(format!("PJRT device addressability error: {error}"))
        })
    }

    /// The current container represents one logical buffer, so it is fully
    /// replicated until a sharded Array representation is introduced.
    pub fn is_fully_replicated(&self) -> bool {
        true
    }

    /// Wait for the device buffer's PJRT readiness event.
    pub fn block_until_ready(&self) -> Result<(), CoreIrError> {
        self.buffer
            .ready_event()
            .map_err(buffer_error)?
            .await_ready()
            .map_err(|error| value_error(format!("PJRT await_ready error: {error}")))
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

    /// Materialize this array on the host as an [`ArrayD`] of `T`.
    ///
    /// `T` selects the transfer dtype, so the caller states the element type it
    /// expects; a dtype mismatch is an error, never a byte reinterpretation.
    pub fn to_host<T: PjrtElement>(&self) -> Result<ArrayD<T>, CoreIrError> {
        crate::_src::dispatch::device_to_host::<T>(self)
    }

    /// Copy `Float32` array contents into a flat `Vec<f32>`.
    pub fn as_f32_vec(&self) -> Result<Vec<f32>, CoreIrError> {
        if self.dtype != DType::Float32 {
            return Err(value_error(format!(
                "as_f32_vec requires Float32 array, got {}",
                self.dtype
            )));
        }
        Ok(self.to_host::<f32>()?.iter().copied().collect())
    }

    /// Return a direct reference to the backing [`PjrtBuffer`].
    pub fn buffer(&self) -> &PjrtBuffer {
        &self.buffer
    }

    /// Return a reference to the backing [`PjrtBuffer`].
    pub fn as_buffer(&self) -> Option<&PjrtBuffer> {
        Some(&self.buffer)
    }

    /// Return the owning PJRT device.
    pub fn device(&self) -> Result<Option<PjrtDevice>, CoreIrError> {
        Ok(Some(self.buffer.device().map_err(buffer_error)?))
    }

    /// Report whether the device buffer has been deleted.
    pub fn is_deleted(&self) -> Result<bool, CoreIrError> {
        self.buffer.is_deleted().map_err(buffer_error)
    }

    /// Delete the underlying device buffer.
    pub fn delete(&self) -> Result<(), CoreIrError> {
        self.buffer.delete().map_err(buffer_error)
    }
}
