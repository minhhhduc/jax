//! Host-array helpers from `jax._src.mesh_utils`.
//!
//! `DeviceGrid` is deliberately a small compatibility wrapper around
//! `ndarray`: the storage is shared so reshape/transpose views can observe
//! writes through one another, while advanced gathers allocate a new buffer.

use crate::_src::core::{source_value_error};
use std::any::{Any, TypeId};
use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;
use std::sync::{Arc, OnceLock, RwLock};

use indexmap::IndexMap;
use jaxlib::pjrt_client::{PjrtClientError, PjrtDevice};
use ndarray::{Array1, Array2, ArrayD, ArrayView, Axis, IxDyn, ShapeBuilder, Slice, concatenate};
use num_bigint::BigInt;
use unicode_general_category::{GeneralCategory, get_general_category};

use super::core::{SourceError, SourceErrorClass};
use super::util::cpython_tuple_hash64;

pub const _TRAY_RING_ORDER: &[usize; 8] = &[0, 1, 2, 3, 6, 7, 4, 5];
#[allow(non_upper_case_globals)]
pub const _TRAY_2x2_RING_ORDER: &[usize; 4] = &[0, 1, 3, 2];
#[allow(non_upper_case_globals)]
pub const _TRAY_4x4_RING_ORDER: &[usize; 16] =
    &[0, 1, 2, 3, 7, 6, 5, 9, 10, 11, 15, 14, 13, 12, 8, 4];
pub const _V5E_TRAY_RING_ORDER: &[usize; 8] = &[0, 1, 2, 3, 7, 6, 5, 4];
pub const _V5E_TRAY_IOTA_ORDER: &[usize; 8] = &[0, 4, 2, 6, 1, 5, 3, 7];
#[allow(non_upper_case_globals)]
pub const _V5P_2x2x2_ORDER: &[usize; 8] = &[0, 1, 3, 2, 6, 7, 5, 4];
#[allow(non_upper_case_globals)]
pub const _7X_TRAY_2x2x2_RING_ORDER: &[usize; 8] = &[0, 1, 2, 3, 6, 7, 4, 5];

/// Physical topology -> nontrivial logical shape -> transpose permutation.
///
/// Static slices retain the insertion order used by the source dictionaries,
/// which is observable in the unsupported-shape diagnostic.
pub type TransposeTrickShape = (&'static [usize], &'static [usize]);
pub type TransposeTrickTopology = (&'static [usize], &'static [TransposeTrickShape]);

pub const _TRANSPOSE_TRICKS: &[TransposeTrickTopology] = &[
    (&[2, 2, 1], &[(&[2, 2], &[0, 1, 2])]),
    (&[2, 2, 4], &[(&[4, 4], &[0, 1, 2])]),
    (&[4, 4, 4], &[(&[16, 4], &[0, 2, 1])]),
    (
        &[4, 8, 8],
        &[(&[64, 4], &[0, 2, 1]), (&[4, 64], &[0, 2, 1])],
    ),
    (&[8, 8, 8], &[(&[64, 8], &[0, 2, 1])]),
    (
        &[8, 16, 16],
        &[(&[256, 8], &[0, 2, 1]), (&[8, 256], &[0, 2, 1])],
    ),
];

const _TPU_V2: &str = "TPU v2";
const _TPU_V3: &str = "TPU v3";
const _TPU_V4_LITE: &str = "TPU v4 lite";
const _TPU_V5_LITE: &str = "TPU v5 lite";
const _TPU_V5P: &str = "TPU v5p";
const _TPU_V5: &str = "TPU v5";
const _TPU_V5E: &str = "TPU v5e";
const _TPU_V6_LITE: &str = "TPU v6 lite";
const _TPU_7X: &str = "TPU7x";
const _TPU_7: &str = "TPU7";
const _TPU_8I: &str = "TPU8i";

struct GridStorage<D> {
    values: Vec<Rc<D>>,
}

/// A typed host device grid with shared, view-aware storage.
pub struct DeviceGrid<D> {
    storage: Rc<RefCell<GridStorage<D>>>,
    offset: usize,
    shape: Vec<usize>,
    strides: Vec<isize>,
}

/// Fallible per-handle metadata seam for source `getattr(device, ...)` reads.
/// `None` models a missing attribute; implementations must propagate other
/// source-level failures instead of converting them to an unknown kind.
pub trait DeviceKindInput {
    fn device_kind(&self) -> Result<Option<String>, SourceError>;
}

impl<T: DeviceKindInput + ?Sized> DeviceKindInput for Rc<T> {
    fn device_kind(&self) -> Result<Option<String>, SourceError> {
        (**self).device_kind()
    }
}

impl<T: DeviceKindInput + ?Sized> DeviceKindInput for Arc<T> {
    fn device_kind(&self) -> Result<Option<String>, SourceError> {
        (**self).device_kind()
    }
}

impl<D> Clone for DeviceGrid<D> {
    fn clone(&self) -> Self {
        Self {
            storage: Rc::clone(&self.storage),
            offset: self.offset,
            shape: self.shape.clone(),
            strides: self.strides.clone(),
        }
    }
}

impl<D> fmt::Debug for DeviceGrid<D> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeviceGrid")
            .field("shape", &self.shape)
            .field("strides", &self.strides)
            .field("offset", &self.offset)
            .finish_non_exhaustive()
    }
}

/// Fallible shape input used by the translated host-array boundary.
pub trait MeshShapeInput {
    fn shape_len(&self) -> Result<usize, SourceError>;
    fn shape_at(&self, index: usize) -> Result<BigInt, SourceError>;

    fn shape_repr(&self, values: &[BigInt]) -> String {
        physical_tuple(values)
    }

    fn shape_values(&self) -> Result<Vec<BigInt>, SourceError> {
        let len = self.shape_len()?;
        (0..len).map(|index| self.shape_at(index)).collect()
    }

    /// Convert source shape items through the shared `int(s)` adapter.
    fn canonical_axis_sizes(&self) -> Result<Option<Vec<BigInt>>, SourceError> {
        _canonicalize_axis_sizes(self.shape_values()?)
    }

    /// Render the original shape for source conversion diagnostics.
    fn source_repr(&self) -> Result<String, SourceError> {
        source_physical_tuple(&self.shape_values()?)
    }
}

impl MeshShapeInput for [usize] {
    fn shape_len(&self) -> Result<usize, SourceError> {
        Ok(self.len())
    }

    fn shape_at(&self, index: usize) -> Result<BigInt, SourceError> {
        self.get(index).copied().map(BigInt::from).ok_or_else(|| {
            SourceError::new(SourceErrorClass::ValueError, "shape index out of range")
        })
    }
}

impl MeshShapeInput for [BigInt] {
    fn shape_len(&self) -> Result<usize, SourceError> {
        Ok(self.len())
    }

    fn shape_at(&self, index: usize) -> Result<BigInt, SourceError> {
        self.get(index).cloned().ok_or_else(|| {
            SourceError::new(SourceErrorClass::ValueError, "shape index out of range")
        })
    }
}

impl<const N: usize> MeshShapeInput for [usize; N] {
    fn shape_len(&self) -> Result<usize, SourceError> {
        Ok(N)
    }

    fn shape_at(&self, index: usize) -> Result<BigInt, SourceError> {
        self.as_slice().shape_at(index)
    }
}

impl<const N: usize> MeshShapeInput for [BigInt; N] {
    fn shape_len(&self) -> Result<usize, SourceError> {
        Ok(N)
    }

    fn shape_at(&self, index: usize) -> Result<BigInt, SourceError> {
        self.as_slice().shape_at(index)
    }
}

impl MeshShapeInput for Vec<usize> {
    fn shape_len(&self) -> Result<usize, SourceError> {
        self.as_slice().shape_len()
    }

    fn shape_at(&self, index: usize) -> Result<BigInt, SourceError> {
        self.as_slice().shape_at(index)
    }

    fn shape_repr(&self, values: &[BigInt]) -> String {
        shape_list(values)
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        source_list(&self.shape_values()?)
    }
}

impl MeshShapeInput for Vec<BigInt> {
    fn shape_len(&self) -> Result<usize, SourceError> {
        self.as_slice().shape_len()
    }

    fn shape_at(&self, index: usize) -> Result<BigInt, SourceError> {
        self.as_slice().shape_at(index)
    }

    fn shape_repr(&self, values: &[BigInt]) -> String {
        shape_list(values)
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        source_list(&self.shape_values()?)
    }
}

impl<T: MeshShapeInput + ?Sized> MeshShapeInput for &T {
    fn shape_len(&self) -> Result<usize, SourceError> {
        (**self).shape_len()
    }

    fn shape_at(&self, index: usize) -> Result<BigInt, SourceError> {
        (**self).shape_at(index)
    }

    fn shape_repr(&self, values: &[BigInt]) -> String {
        (**self).shape_repr(values)
    }

    fn shape_values(&self) -> Result<Vec<BigInt>, SourceError> {
        (**self).shape_values()
    }

    fn canonical_axis_sizes(&self) -> Result<Option<Vec<BigInt>>, SourceError> {
        (**self).canonical_axis_sizes()
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        (**self).source_repr()
    }
}

/// Distinguishes an item conversion failure (caught by the source helper) from
/// an iterator/provider failure (raised outside that catch block).
#[derive(Debug)]
pub enum AxisSizeItemError {
    Conversion(SourceError),
    Iterator(SourceError),
}

impl AxisSizeItemError {
    pub fn conversion(error: SourceError) -> Self {
        Self::Conversion(error)
    }

    pub fn iterator(error: SourceError) -> Self {
        Self::Iterator(error)
    }
}

/// A narrow Rust representation of one value passed to Python `int(value)`.
/// Implement this for a provider-backed value to model `__int__`/`__index__`.
pub trait AxisSizeItem {
    fn into_axis_size(self) -> Result<BigInt, AxisSizeItemError>;
}

fn axis_size_value_error(message: impl Into<String>) -> AxisSizeItemError {
    AxisSizeItemError::Conversion(SourceError::new(SourceErrorClass::ValueError, message))
}

impl AxisSizeItem for BigInt {
    fn into_axis_size(self) -> Result<BigInt, AxisSizeItemError> {
        Ok(self)
    }
}

impl AxisSizeItem for bool {
    fn into_axis_size(self) -> Result<BigInt, AxisSizeItemError> {
        Ok(BigInt::from(u8::from(self)))
    }
}

macro_rules! impl_axis_size_integer {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl AxisSizeItem for $ty {
                fn into_axis_size(self) -> Result<BigInt, AxisSizeItemError> {
                    Ok(BigInt::from(self))
                }
            }
        )+
    };
}

impl_axis_size_integer!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

fn float_axis_size(value: f64) -> Result<BigInt, AxisSizeItemError> {
    if value.is_nan() {
        return Err(axis_size_value_error("cannot convert float NaN to integer"));
    }
    if value.is_infinite() {
        return Err(axis_size_value_error(
            "cannot convert float infinity to integer",
        ));
    }

    let bits = value.to_bits();
    let negative = bits >> 63 != 0;
    let exponent = (bits >> 52) & 0x7ff;
    let fraction = bits & ((1_u64 << 52) - 1);
    if exponent == 0 {
        return Ok(BigInt::from(0_u8));
    }
    let exponent = exponent as i32 - 1023;
    let significand = BigInt::from(fraction | (1_u64 << 52));
    let magnitude = if exponent < 0 {
        BigInt::from(0_u8)
    } else if exponent >= 52 {
        significand << (exponent - 52) as usize
    } else {
        significand >> (52 - exponent) as usize
    };
    Ok(if negative { -magnitude } else { magnitude })
}

impl AxisSizeItem for f64 {
    fn into_axis_size(self) -> Result<BigInt, AxisSizeItemError> {
        float_axis_size(self)
    }
}

impl AxisSizeItem for f32 {
    fn into_axis_size(self) -> Result<BigInt, AxisSizeItemError> {
        float_axis_size(f64::from(self))
    }
}

fn axis_size_decimal_digit(character: char) -> Option<u8> {
    let value = character as u32;
    if get_general_category(character) != GeneralCategory::DecimalNumber {
        return None;
    }
    const BLOCKS: &[(u32, u32)] = &[
        (0x0030, 0x0039),
        (0x0660, 0x0669),
        (0x06f0, 0x06f9),
        (0x07c0, 0x07c9),
        (0x0966, 0x096f),
        (0x09e6, 0x09ef),
        (0x0a66, 0x0a6f),
        (0x0ae6, 0x0aef),
        (0x0b66, 0x0b6f),
        (0x0be6, 0x0bef),
        (0x0c66, 0x0c6f),
        (0x0ce6, 0x0cef),
        (0x0d66, 0x0d6f),
        (0x0de6, 0x0def),
        (0x0e50, 0x0e59),
        (0x0ed0, 0x0ed9),
        (0x0f20, 0x0f29),
        (0x1040, 0x1049),
        (0x1090, 0x1099),
        (0x17e0, 0x17e9),
        (0x1810, 0x1819),
        (0x1946, 0x194f),
        (0x19d0, 0x19d9),
        (0x1a80, 0x1a89),
        (0x1a90, 0x1a99),
        (0x1b50, 0x1b59),
        (0x1bb0, 0x1bb9),
        (0x1c40, 0x1c49),
        (0x1c50, 0x1c59),
        (0xa620, 0xa629),
        (0xa8d0, 0xa8d9),
        (0xa900, 0xa909),
        (0xa9d0, 0xa9d9),
        (0xa9f0, 0xa9f9),
        (0xaa50, 0xaa59),
        (0xabf0, 0xabf9),
        (0xff10, 0xff19),
        (0x104a0, 0x104a9),
        (0x10d30, 0x10d39),
        (0x11066, 0x1106f),
        (0x110f0, 0x110f9),
        (0x11136, 0x1113f),
        (0x111d0, 0x111d9),
        (0x112f0, 0x112f9),
        (0x11450, 0x11459),
        (0x114d0, 0x114d9),
        (0x11650, 0x11659),
        (0x116c0, 0x116c9),
        (0x11730, 0x11739),
        (0x118e0, 0x118e9),
        (0x11950, 0x11959),
        (0x11c50, 0x11c59),
        (0x11d50, 0x11d59),
        (0x11da0, 0x11da9),
        (0x11fc0, 0x11fc9),
        (0x16a60, 0x16a69),
        (0x16ac0, 0x16ac9),
        (0x16b50, 0x16b59),
        (0x1d7ce, 0x1d7d7),
        (0x1d7d8, 0x1d7e1),
        (0x1d7e2, 0x1d7eb),
        (0x1d7ec, 0x1d7f5),
        (0x1d7f6, 0x1d7ff),
        (0x1e140, 0x1e149),
        (0x1e2f0, 0x1e2f9),
        (0x1e4f0, 0x1e4f9),
        (0x1e950, 0x1e959),
        (0x1fbf0, 0x1fbf9),
    ];
    BLOCKS.iter().find_map(|&(start, end)| {
        (start..=end)
            .contains(&value)
            .then_some((value - start) as u8)
    })
}

fn parse_axis_size_string(value: &str) -> Option<BigInt> {
    let is_python_whitespace = |character: char| {
        matches!(
            character,
            '\u{0009}'..='\u{000d}'
                | '\u{0020}'
                | '\u{0085}'
                | '\u{00a0}'
                | '\u{1680}'
                | '\u{2000}'..='\u{200a}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202f}'
                | '\u{205f}'
                | '\u{3000}'
        )
    };
    let value = value.trim_matches(is_python_whitespace);
    let (negative, digits) = if let Some(rest) = value.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = value.strip_prefix('+') {
        (false, rest)
    } else {
        (false, value)
    };
    if digits.is_empty() {
        return None;
    }
    let mut ascii = String::with_capacity(digits.len());
    let mut previous_was_digit = false;
    let mut saw_digit = false;
    for character in digits.chars() {
        if character == '_' {
            if !previous_was_digit {
                return None;
            }
            previous_was_digit = false;
            continue;
        }
        let digit = axis_size_decimal_digit(character)?;
        ascii.push(char::from(b'0' + digit));
        previous_was_digit = true;
        saw_digit = true;
    }
    if !saw_digit || !previous_was_digit {
        return None;
    }
    // Python 3.12's default `int(str)` limit counts normalized decimal
    // digits, excluding signs, separators, and surrounding whitespace.
    if ascii.len() > 4300 {
        return None;
    }
    let mut result = BigInt::parse_bytes(ascii.as_bytes(), 10)?;
    if negative {
        result = -result;
    }
    Some(result)
}

impl AxisSizeItem for String {
    fn into_axis_size(self) -> Result<BigInt, AxisSizeItemError> {
        self.as_str().into_axis_size()
    }
}

macro_rules! impl_axis_size_ref {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl AxisSizeItem for &$ty {
                fn into_axis_size(self) -> Result<BigInt, AxisSizeItemError> {
                    (*self).into_axis_size()
                }
            }
        )+
    };
}

impl_axis_size_ref!(
    bool, i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
);

impl AxisSizeItem for &BigInt {
    fn into_axis_size(self) -> Result<BigInt, AxisSizeItemError> {
        Ok(self.clone())
    }
}

impl AxisSizeItem for &String {
    fn into_axis_size(self) -> Result<BigInt, AxisSizeItemError> {
        self.as_str().into_axis_size()
    }
}

impl AxisSizeItem for &str {
    fn into_axis_size(self) -> Result<BigInt, AxisSizeItemError> {
        parse_axis_size_string(self).ok_or_else(|| axis_size_value_error("invalid integer string"))
    }
}

impl<T: AxisSizeItem> AxisSizeItem for Option<T> {
    fn into_axis_size(self) -> Result<BigInt, AxisSizeItemError> {
        match self {
            Some(value) => value.into_axis_size(),
            None => Err(axis_size_value_error(
                "int() argument must be a string or a real number, not 'NoneType'",
            )),
        }
    }
}

impl<T: AxisSizeItem> AxisSizeItem for Result<T, SourceError> {
    fn into_axis_size(self) -> Result<BigInt, AxisSizeItemError> {
        match self {
            Ok(value) => value.into_axis_size(),
            Err(error) => Err(AxisSizeItemError::Iterator(error)),
        }
    }
}

/// Canonicalize axis-size items using the source `int(s)` loop.
///
/// Conversion failures are caught and return `Ok(None)`, while an iterator
/// failure represented by `Err` is outside that catch and is propagated.
pub fn _canonicalize_axis_sizes<I>(axis_sizes: I) -> Result<Option<Vec<BigInt>>, SourceError>
where
    I: IntoIterator,
    I::Item: AxisSizeItem,
{
    let mut new_sizes = Vec::new();
    for value in axis_sizes {
        match value.into_axis_size() {
            Ok(value) => new_sizes.push(value),
            Err(AxisSizeItemError::Conversion(_)) => return Ok(None),
            Err(AxisSizeItemError::Iterator(error)) => return Err(error),
        }
    }
    Ok(Some(new_sizes))
}

/// Validate the source `create_device_mesh` shape/product contract before
/// device ordering or topology handlers run.
pub fn validate_mesh_shape_contract(
    mesh_shape: &[usize],
    device_count: usize,
) -> Result<(), SourceError> {
    let product = mesh_shape.iter().try_fold(1usize, |product, &size| {
        product
            .checked_mul(size)
            .ok_or_else(|| overflow_error("mesh_shape product overflows usize"))
    })?;
    if product != device_count {
        return Err(source_value_error(format!(
            "Number of devices {device_count} must equal the product of mesh_shape {mesh_shape:?}"
        )));
    }
    Ok(())
}

/// Fallible typed device sequence/provider used by the ring handlers.
pub trait DeviceInput<D: Clone> {
    fn device_len(&self) -> Result<usize, SourceError>;
    fn as_device_grid(&self) -> Result<DeviceGrid<D>, SourceError>;
}

impl<D: Clone> DeviceInput<D> for [D] {
    fn device_len(&self) -> Result<usize, SourceError> {
        Ok(self.len())
    }

    fn as_device_grid(&self) -> Result<DeviceGrid<D>, SourceError> {
        DeviceGrid::from_vec(self.to_vec(), &[self.len()])
    }
}

impl<D: Clone> DeviceInput<D> for Vec<D> {
    fn device_len(&self) -> Result<usize, SourceError> {
        Ok(self.len())
    }

    fn as_device_grid(&self) -> Result<DeviceGrid<D>, SourceError> {
        self.as_slice().as_device_grid()
    }
}

impl<D: Clone> DeviceInput<D> for DeviceGrid<D> {
    fn device_len(&self) -> Result<usize, SourceError> {
        self.shape
            .first()
            .copied()
            .ok_or_else(|| SourceError::new(SourceErrorClass::TypeError, "len() of unsized object"))
    }

    fn as_device_grid(&self) -> Result<DeviceGrid<D>, SourceError> {
        Ok(self.clone())
    }
}

impl<T: DeviceInput<D> + ?Sized, D: Clone> DeviceInput<D> for &T {
    fn device_len(&self) -> Result<usize, SourceError> {
        (**self).device_len()
    }

    fn as_device_grid(&self) -> Result<DeviceGrid<D>, SourceError> {
        (**self).as_device_grid()
    }
}

/// Fallible coordinate sequence used by the coordinate-sorting TPU handlers.
///
/// The coordinate iterator is acquired independently for each source pass:
/// the v5e and v5p handlers first scan it for the lexicographic maximum and
/// then acquire a second iterator after materializing the device handles for
/// stable sorting.
pub type DeviceCoordsIter<'a> =
    Box<dyn Iterator<Item = Result<Option<Vec<BigInt>>, SourceError>> + 'a>;

/// Narrow metadata/conversion seam for handlers that inspect device coordinates.
pub trait DeviceMetadataInput<D: Clone> {
    fn coordinates(&self) -> Result<DeviceCoordsIter<'_>, SourceError>;
    /// Materialize the source device sequence before any second-pass key read.
    ///
    /// This models Python's `sorted(devices, key=...)`: the sorted list owns
    /// the original device handles, so later provider mutations cannot replace
    /// the objects that are eventually converted.
    fn capture_devices(&self) -> Result<Vec<D>, SourceError>;
    /// Read second-pass keys from the already captured device sequence.
    fn coordinates_for_devices<'a>(
        &'a self,
        devices: &'a [D],
    ) -> Result<DeviceCoordsIter<'a>, SourceError>;
    fn device_len(&self) -> Result<usize, SourceError>;
    fn as_device_grid_in_order(&self, devices: &[D]) -> Result<DeviceGrid<D>, SourceError>;
}

pub type PhysicalCoordsIter<'a> = Box<dyn Iterator<Item = Result<Vec<BigInt>, SourceError>> + 'a>;
pub type PhysicalCoreIter<'a> = Box<dyn Iterator<Item = Result<BigInt, SourceError>> + 'a>;
/// Fresh device handles for the placement loop.
///
/// Per-device coordinates and core metadata are read through the provider
/// only after the source branch has selected the corresponding field. This is
/// deliberately not a bundled placement snapshot: `_get_physical_tpu_mesh`
/// reads `coords` before the v2/v3 z assertion and reads `core_on_chip` only
/// after that assertion succeeds.
pub type PhysicalPlacementIter<'a, D> = Box<dyn Iterator<Item = Result<D, SourceError>> + 'a>;

/// Additional live metadata phases required by `_get_physical_tpu_mesh`.
///
/// This extends the v5 provider boundary without applying v5's sorted-list
/// snapshot to physical topology. Each method represents a fresh source
/// iterator/field-access phase. `DeviceInput::as_device_grid` remains the
/// original-input conversion used by `_7x_create_device_mesh` after the
/// physical-shape gate.
pub trait PhysicalDeviceInput<D: Clone>: DeviceInput<D> {
    fn first_device_kind(&self) -> Result<String, SourceError>;
    fn physical_coordinates(&self) -> Result<PhysicalCoordsIter<'_>, SourceError>;
    fn physical_core_on_chip(&self) -> Result<PhysicalCoreIter<'_>, SourceError>;
    fn physical_placements(&self) -> Result<PhysicalPlacementIter<'_, D>, SourceError>;
    fn physical_coordinates_for_device(&self, device: &D) -> Result<Vec<BigInt>, SourceError>;
    fn physical_core_on_chip_for_device(&self, device: &D) -> Result<BigInt, SourceError>;
    fn physical_core_for_device(&self, device: &D) -> Result<BigInt, SourceError>;
    fn physical_device_repr(&self, device: &D) -> Result<String, SourceError>;
    fn physical_device_representations(&self) -> Result<Vec<String>, SourceError>;

    /// Models the source object's comparison against canonical `None` during
    /// `(out == None).any()`. The implementation must evaluate every occupied
    /// slot before the aggregate hole result is consumed.
    fn physical_compare_none(&self, _device: &D) -> Result<bool, SourceError> {
        Ok(false)
    }
}

/// Explicit-device provider for the public `create_device_mesh` dispatcher.
///
/// The native/default backend device acquisition path is intentionally not
/// represented here yet. Callers must supply an existing provider, which keeps
/// this API from fabricating an empty device list while backend wiring is
/// still active.
pub trait CreateDeviceMeshInput<D: Clone>: DeviceMetadataInput<D> + PhysicalDeviceInput<D> {
    fn last_device(&self) -> Result<D, SourceError>;
    fn device_platform(&self, device: &D) -> Result<String, SourceError>;
    fn device_id(&self, device: &D) -> Result<BigInt, SourceError>;
}

/// Additional metadata needed by the explicit-provider hybrid mesh path.
///
/// The separate first-device method preserves the source's initial
/// `devices[0]`/`hasattr` phase before whole-sequence capture. Integer keys are
/// the bounded adapter; arbitrary hashable source keys remain an active
/// frontier.
pub trait HybridDeviceMeshInput<D: Clone>: CreateDeviceMeshInput<D> {
    fn first_device(&self) -> Result<D, SourceError>;

    fn hybrid_granule_key(
        &self,
        device: &D,
        process_is_granule: bool,
    ) -> Result<BigInt, SourceError>;
}

fn pjrt_source_error(error: PjrtClientError) -> SourceError {
    SourceError::with_cause(
        SourceErrorClass::RuntimeError,
        format!("PJRT mesh device query failed: {error}"),
        error,
    )
}

fn pjrt_utf8_error(operation: &'static str, error: std::string::FromUtf8Error) -> SourceError {
    SourceError::with_cause(
        SourceErrorClass::RuntimeError,
        format!("PJRT {operation} returned non-UTF-8 metadata"),
        error,
    )
}

fn pjrt_metadata_unavailable(operation: &'static str) -> SourceError {
    SourceError::new(
        SourceErrorClass::ProviderError,
        format!("PJRT device metadata does not expose `{operation}`"),
    )
}

impl DeviceKindInput for PjrtDevice {
    fn device_kind(&self) -> Result<Option<String>, SourceError> {
        String::from_utf8(PjrtDevice::device_kind(self).map_err(pjrt_source_error)?)
            .map(Some)
            .map_err(|error| pjrt_utf8_error("device_kind", error))
    }
}

/// A native PJRT-backed provider for the host-side mesh dispatcher.
///
/// PJRT exposes the device identity, kind, platform, and process index used by
/// CPU/GPU mesh construction. TPU coordinate/core metadata remains an explicit
/// provider concern because it is not part of the portable PJRT device API.
pub struct PjrtDeviceMeshInput<'a> {
    devices: &'a [PjrtDevice],
}

impl<'a> PjrtDeviceMeshInput<'a> {
    pub fn new(devices: &'a [PjrtDevice]) -> Self {
        Self { devices }
    }

    pub fn devices(&self) -> &'a [PjrtDevice] {
        self.devices
    }
}

impl DeviceInput<PjrtDevice> for PjrtDeviceMeshInput<'_> {
    fn device_len(&self) -> Result<usize, SourceError> {
        Ok(self.devices.len())
    }

    fn as_device_grid(&self) -> Result<DeviceGrid<PjrtDevice>, SourceError> {
        DeviceGrid::from_vec(self.devices.to_vec(), &[self.devices.len()])
    }
}

impl DeviceMetadataInput<PjrtDevice> for PjrtDeviceMeshInput<'_> {
    fn coordinates(&self) -> Result<DeviceCoordsIter<'_>, SourceError> {
        Ok(Box::new(std::iter::once(Err(pjrt_metadata_unavailable(
            "coords",
        )))))
    }

    fn capture_devices(&self) -> Result<Vec<PjrtDevice>, SourceError> {
        Ok(self.devices.to_vec())
    }

    fn coordinates_for_devices<'b>(
        &'b self,
        _devices: &'b [PjrtDevice],
    ) -> Result<DeviceCoordsIter<'b>, SourceError> {
        Ok(Box::new(std::iter::once(Err(pjrt_metadata_unavailable(
            "coords",
        )))))
    }

    fn device_len(&self) -> Result<usize, SourceError> {
        Ok(self.devices.len())
    }

    fn as_device_grid_in_order(
        &self,
        devices: &[PjrtDevice],
    ) -> Result<DeviceGrid<PjrtDevice>, SourceError> {
        DeviceGrid::from_vec(devices.to_vec(), &[devices.len()])
    }
}

impl PhysicalDeviceInput<PjrtDevice> for PjrtDeviceMeshInput<'_> {
    fn first_device_kind(&self) -> Result<String, SourceError> {
        let device = self
            .devices
            .first()
            .ok_or_else(|| index_error("list index out of range"))?;
        Ok(DeviceKindInput::device_kind(device)?.unwrap_or_default())
    }

    fn physical_coordinates(&self) -> Result<PhysicalCoordsIter<'_>, SourceError> {
        Ok(Box::new(std::iter::once(Err(pjrt_metadata_unavailable(
            "coords",
        )))))
    }

    fn physical_core_on_chip(&self) -> Result<PhysicalCoreIter<'_>, SourceError> {
        Ok(Box::new(std::iter::once(Err(pjrt_metadata_unavailable(
            "core_on_chip",
        )))))
    }

    fn physical_placements(&self) -> Result<PhysicalPlacementIter<'_, PjrtDevice>, SourceError> {
        Ok(Box::new(self.devices.iter().cloned().map(Ok)))
    }

    fn physical_coordinates_for_device(
        &self,
        _device: &PjrtDevice,
    ) -> Result<Vec<BigInt>, SourceError> {
        Err(pjrt_metadata_unavailable("coords"))
    }

    fn physical_core_on_chip_for_device(
        &self,
        _device: &PjrtDevice,
    ) -> Result<BigInt, SourceError> {
        Err(pjrt_metadata_unavailable("core_on_chip"))
    }

    fn physical_core_for_device(&self, _device: &PjrtDevice) -> Result<BigInt, SourceError> {
        Err(pjrt_metadata_unavailable("core_on_chip"))
    }

    fn physical_device_repr(&self, device: &PjrtDevice) -> Result<String, SourceError> {
        String::from_utf8(PjrtDevice::to_string(device).map_err(pjrt_source_error)?)
            .map_err(|error| pjrt_utf8_error("device", error))
    }

    fn physical_device_representations(&self) -> Result<Vec<String>, SourceError> {
        self.devices
            .iter()
            .map(|device| self.physical_device_repr(device))
            .collect()
    }
}

impl CreateDeviceMeshInput<PjrtDevice> for PjrtDeviceMeshInput<'_> {
    fn last_device(&self) -> Result<PjrtDevice, SourceError> {
        self.devices
            .last()
            .cloned()
            .ok_or_else(|| index_error("list index out of range"))
    }

    fn device_platform(&self, device: &PjrtDevice) -> Result<String, SourceError> {
        device.platform().map_err(pjrt_source_error)
    }

    fn device_id(&self, device: &PjrtDevice) -> Result<BigInt, SourceError> {
        device.id().map(BigInt::from).map_err(pjrt_source_error)
    }
}

impl HybridDeviceMeshInput<PjrtDevice> for PjrtDeviceMeshInput<'_> {
    fn first_device(&self) -> Result<PjrtDevice, SourceError> {
        self.devices
            .first()
            .cloned()
            .ok_or_else(|| index_error("list index out of range"))
    }

    fn hybrid_granule_key(
        &self,
        device: &PjrtDevice,
        process_is_granule: bool,
    ) -> Result<BigInt, SourceError> {
        if !process_is_granule {
            return Err(SourceError::new(
                SourceErrorClass::AttributeError,
                "slice_index",
            ));
        }
        device
            .process_index()
            .map(BigInt::from)
            .map_err(pjrt_source_error)
    }
}


fn index_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::IndexError, message)
}

fn assertion_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::AssertionError, message)
}

fn overflow_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::OverflowError, message)
}

fn memory_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::MemoryError, message)
}

fn empty_max_error() -> SourceError {
    source_value_error("max() arg is an empty sequence")
}

fn unpack_coordinate_bounds(coords: Vec<BigInt>) -> Result<(BigInt, BigInt, BigInt), SourceError> {
    match coords.len() {
        3 => {
            let mut coords = coords.into_iter();
            Ok((
                coords.next().expect("checked coordinate length"),
                coords.next().expect("checked coordinate length"),
                coords.next().expect("checked coordinate length"),
            ))
        }
        length if length < 3 => Err(source_value_error(format!(
            "not enough values to unpack (expected 3, got {length})"
        ))),
        _ => Err(source_value_error("too many values to unpack (expected 3)")),
    }
}

struct CoordinateBounds {
    x: BigInt,
    y: BigInt,
    z: BigInt,
}

fn sorted_metadata_devices<I, D>(devices: &I) -> Result<(Vec<D>, CoordinateBounds), SourceError>
where
    I: DeviceMetadataInput<D> + ?Sized,
    D: Clone,
{
    let mut maximum: Option<Vec<BigInt>> = None;
    for coordinate in devices.coordinates()? {
        let coordinate = coordinate?.unwrap_or_else(|| vec![BigInt::from(0_u8); 3]);
        if maximum
            .as_ref()
            .is_none_or(|current| coordinate.as_slice() > current.as_slice())
        {
            maximum = Some(coordinate);
        }
    }
    let maximum = maximum.ok_or_else(empty_max_error)?;
    let bounds = unpack_coordinate_bounds(maximum)?;

    // Python materializes `devices` before evaluating any key.  Keep those
    // handles in the keyed list and never resolve sorted positions back
    // through a live provider after key evaluation.
    let captured_devices = devices.capture_devices()?;
    let mut coordinates = devices.coordinates_for_devices(&captured_devices)?;
    let mut keyed_devices = Vec::with_capacity(captured_devices.len());
    for device in &captured_devices {
        let coordinate = coordinates
            .next()
            .ok_or_else(|| source_value_error("coordinate sequence ended before captured devices"))??;
        let coordinate = coordinate.unwrap_or_else(|| vec![BigInt::from(0_u8); 3]);
        let key = coordinate.into_iter().rev().collect::<Vec<_>>();
        keyed_devices.push((key, device.clone()));
    }
    // sort_by is stable. Caching each reversed key before sorting is important:
    // a provider is called once per item in the source second pass, rather
    // than once per comparison.
    keyed_devices.sort_by(|left, right| left.0.cmp(&right.0));
    Ok((
        keyed_devices
            .into_iter()
            .map(|(_, device)| device)
            .collect(),
        CoordinateBounds {
            x: bounds.0,
            y: bounds.1,
            z: bounds.2,
        },
    ))
}

fn max_mesh_shape<S: MeshShapeInput + ?Sized>(mesh_shape: &S) -> Result<BigInt, SourceError> {
    let length = mesh_shape.shape_len()?;
    if length == 0 {
        return Err(empty_max_error());
    }
    let mut maximum = mesh_shape.shape_at(0)?;
    for index in 1..length {
        let value = mesh_shape.shape_at(index)?;
        if value > maximum {
            maximum = value;
        }
    }
    Ok(maximum)
}

fn shape_tuple(values: &[BigInt]) -> String {
    let Some(first) = values
        .iter()
        .position(|value| value.sign() != num_bigint::Sign::Minus)
    else {
        return "()".to_owned();
    };
    let mut rendered = values[first].to_string();
    for value in &values[first + 1..] {
        if value.sign() == num_bigint::Sign::Minus {
            rendered.push_str(",newaxis");
        } else {
            rendered.push(',');
            rendered.push_str(&value.to_string());
        }
    }
    if first == 0 && values.len() == 1 {
        format!("({rendered},)")
    } else {
        format!("({rendered})")
    }
}

fn shape_list(values: &[BigInt]) -> String {
    let mut rendered = String::from("[");
    for (index, value) in values.iter().enumerate() {
        if index != 0 {
            rendered.push_str(", ");
        }
        rendered.push_str(&value.to_string());
    }
    rendered.push(']');
    rendered
}

fn reshape_size_mismatch(values: &[BigInt], len: usize) -> SourceError {
    source_value_error(format!(
        "cannot reshape array of size {len} into shape {}",
        shape_tuple(values)
    ))
}

fn shape_usizes(values: &[BigInt], len: usize) -> Result<Vec<usize>, SourceError> {
    const MAX_DIMS: usize = 64;
    if values.len() > MAX_DIMS {
        return Err(source_value_error(format!(
            "maximum supported dimension for an ndarray is currently {MAX_DIMS}, found {}",
            values.len()
        )));
    }

    // NumPy's PyArray_IntpConverter converts every dimension to signed
    // `npy_intp` before `_fix_unknown_dimension` examines negatives or
    // computes the product.  Keep the arbitrary-precision input until that
    // exact boundary, then retain the converted values for diagnostics.
    let converted = values
        .iter()
        .map(|value| {
            isize::try_from(value)
                .map(BigInt::from)
                .map_err(|_| source_value_error("Maximum allowed dimension exceeded"))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut product = BigInt::from(1_u8);
    let mut unknown = None;
    let max_intp = BigInt::from(isize::MAX);
    for (index, value) in converted.iter().enumerate() {
        if value.sign() == num_bigint::Sign::Minus {
            if unknown.replace(index).is_some() {
                return Err(source_value_error("can only specify one unknown dimension"));
            }
        } else {
            let next = &product * value;
            if next > max_intp {
                return Err(reshape_size_mismatch(&converted, len));
            }
            product = next;
        }
    }

    let original = BigInt::from(len);
    let mut normalized = converted;
    if let Some(index) = unknown {
        if product == BigInt::from(0_u8) || (&original % &product) != BigInt::from(0_u8) {
            return Err(reshape_size_mismatch(values, len));
        }
        normalized[index] = &original / &product;
    } else if product != original {
        return Err(reshape_size_mismatch(values, len));
    }

    normalized
        .iter()
        .map(|value| {
            usize::try_from(value).map_err(|_| {
                source_value_error(format!(
                    "shape dimension is too large for this host: {value}"
                ))
            })
        })
        .collect()
}

fn c_strides(shape: &[usize]) -> Vec<isize> {
    let mut strides = vec![1_isize; shape.len()];
    for index in (0..shape.len()).rev().skip(1) {
        strides[index] = strides[index + 1].saturating_mul(shape[index + 1] as isize);
    }
    strides
}

impl<D> DeviceGrid<D> {
    pub fn from_vec(values: Vec<D>, shape: &[usize]) -> Result<Self, SourceError> {
        let expected = shape
            .iter()
            .try_fold(1usize, |size, &dim| size.checked_mul(dim));
        if expected != Some(values.len()) {
            return Err(source_value_error(format!(
                "cannot reshape array of size {} into shape {shape:?}",
                values.len()
            )));
        }
        let grid = Self {
            storage: Rc::new(RefCell::new(GridStorage {
                values: values.into_iter().map(Rc::new).collect(),
            })),
            offset: 0,
            shape: shape.to_vec(),
            strides: c_strides(shape),
        };
        grid.validate_layout()?;
        Ok(grid)
    }

    /// Build a view over caller-owned C-order storage with signed ndarray
    /// strides. `offset` identifies the logical element at index zero.
    pub fn from_strided(
        values: Vec<D>,
        shape: &[usize],
        offset: usize,
        strides: &[isize],
    ) -> Result<Self, SourceError> {
        if shape.len() != strides.len() {
            return Err(source_value_error("grid shape and stride ranks differ"));
        }
        let grid = Self {
            storage: Rc::new(RefCell::new(GridStorage {
                values: values.into_iter().map(Rc::new).collect(),
            })),
            offset,
            shape: shape.to_vec(),
            strides: strides.to_vec(),
        };
        grid.validate_layout()?;
        Ok(grid)
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Clone the current flat-zero handle while the storage borrow is held
    /// only for this lookup. Callers perform fallible metadata access after
    /// this method returns, outside the `RefCell` guard.
    pub fn first_handle(&self) -> Result<Rc<D>, SourceError> {
        self.validate_layout()?;
        if self.is_empty() {
            return Err(index_error(format!(
                "index 0 is out of bounds for axis 0 with size {}",
                self.len()
            )));
        }
        let storage = self.storage.borrow();
        self.view(&storage.values)?
            .iter()
            .next()
            .cloned()
            .ok_or_else(|| {
                index_error(format!(
                    "index 0 is out of bounds for axis 0 with size {}",
                    self.len()
                ))
            })
    }

    pub fn strides(&self) -> &[isize] {
        &self.strides
    }

    pub fn len(&self) -> usize {
        if self.shape.contains(&0) {
            return 0;
        }
        let mut length = 1_usize;
        for &dimension in &self.shape {
            length = length
                .checked_mul(dimension)
                .expect("validated grid shape product");
        }
        length
    }

    pub fn is_empty(&self) -> bool {
        self.shape.contains(&0)
    }

    pub fn storage_id(&self) -> *const () {
        Rc::as_ptr(&self.storage).cast()
    }

    fn validate_layout(&self) -> Result<(), SourceError> {
        let storage_len = self.storage.borrow().values.len();
        let has_empty_dimension = self.shape.contains(&0);
        let mut element_count = usize::from(!has_empty_dimension);
        for &dim in &self.shape {
            if dim > isize::MAX as usize {
                return Err(source_value_error("grid dimension exceeds ndarray limits"));
            }
            if !has_empty_dimension {
                element_count = element_count
                    .checked_mul(dim)
                    .ok_or_else(|| source_value_error("grid shape size overflow"))?;
            }
        }
        if element_count > isize::MAX as usize || storage_len > isize::MAX as usize {
            return Err(source_value_error("grid layout exceeds ndarray limits"));
        }
        if self.is_empty() {
            if self.offset > storage_len {
                return Err(source_value_error("grid view exceeds its backing storage"));
            }
            return Ok(());
        }
        let mut min_offset = self.offset as i128;
        let mut max_offset = self.offset as i128;
        for (&dim, &stride) in self.shape.iter().zip(&self.strides) {
            if stride.unsigned_abs() > isize::MAX as usize {
                return Err(source_value_error("grid stride exceeds ndarray limits"));
            }
            let delta = (dim.saturating_sub(1) as i128)
                .checked_mul(stride as i128)
                .ok_or_else(|| source_value_error("grid stride span overflow"))?;
            if delta < 0 {
                min_offset = min_offset
                    .checked_add(delta)
                    .ok_or_else(|| source_value_error("grid stride span overflow"))?;
            } else {
                max_offset = max_offset
                    .checked_add(delta)
                    .ok_or_else(|| source_value_error("grid stride span overflow"))?;
            }
        }
        if (self.is_empty() && self.offset > storage_len)
            || (!self.is_empty()
                && (min_offset < 0 || max_offset < min_offset || max_offset >= storage_len as i128))
        {
            return Err(source_value_error("grid view exceeds its backing storage"));
        }
        if max_offset
            .checked_sub(min_offset)
            .is_none_or(|span| span > isize::MAX as i128)
        {
            return Err(source_value_error("grid stride span exceeds ndarray limits"));
        }
        Ok(())
    }

    fn view<'a>(&self, values: &'a [Rc<D>]) -> Result<ArrayView<'a, Rc<D>, IxDyn>, SourceError> {
        self.validate_layout()?;
        let (base_offset, encoded_strides) = self.positive_layout()?;
        if base_offset > values.len() {
            return Err(source_value_error("grid view offset exceeds backing storage"));
        }
        let shape = IxDyn(&self.shape).strides(IxDyn(&encoded_strides));
        // Safety: validate_layout proves the nonzero shape product, signed
        // span, absolute strides, and storage bounds fit ndarray/isize rules;
        // positive_layout proves the base offset is in `values`. `Rc<D>` is
        // aligned, and the returned view cannot outlive this slice borrow.
        let mut view =
            unsafe { ArrayView::from_shape_ptr(shape, values.as_ptr().add(base_offset)) };
        for (axis, (&dim, &stride)) in self.shape.iter().zip(&self.strides).enumerate() {
            if stride < 0 && dim > 0 {
                view = view.slice_axis_move(Axis(axis), Slice::new(0, None, -1));
            }
        }
        Ok(view)
    }

    fn positive_layout(&self) -> Result<(usize, Vec<usize>), SourceError> {
        let mut base_offset = self.offset as i128;
        let mut strides = Vec::with_capacity(self.strides.len());
        for (&dim, &stride) in self.shape.iter().zip(&self.strides) {
            if stride < 0 {
                let delta = (dim.saturating_sub(1) as i128)
                    .checked_mul(-(stride as i128))
                    .ok_or_else(|| source_value_error("grid stride span overflow"))?;
                base_offset = base_offset
                    .checked_sub(delta)
                    .ok_or_else(|| source_value_error("grid stride span overflow"))?;
            }
            strides.push(stride.unsigned_abs());
        }
        usize::try_from(base_offset)
            .map(|offset| (offset, strides))
            .map_err(|_| source_value_error("grid stride span overflow"))
    }

    pub fn get(&self, index: &[usize]) -> Result<D, SourceError>
    where
        D: Clone,
    {
        let slot = {
            let storage = self.storage.borrow();
            self.view(&storage.values)?
                .get(IxDyn(index))
                .cloned()
                .ok_or_else(|| source_value_error(format!("index {index:?} is out of bounds")))?
        };
        Ok(slot.as_ref().clone())
    }

    pub fn set(&self, index: &[usize], value: D) -> Result<(), SourceError> {
        self.validate_layout()?;
        let target = {
            let storage = self.storage.borrow();
            self.view(&storage.values)?
                .get(IxDyn(index))
                .cloned()
                .ok_or_else(|| source_value_error(format!("index {index:?} is out of bounds")))?
        };
        let old = {
            let mut storage = self.storage.borrow_mut();
            let position = storage
                .values
                .iter()
                .position(|slot| Rc::ptr_eq(slot, &target))
                .ok_or_else(|| source_value_error("grid index is no longer available"))?;
            std::mem::replace(&mut storage.values[position], Rc::new(value))
        };
        drop(old);
        Ok(())
    }

    pub fn to_vec(&self) -> Result<Vec<D>, SourceError>
    where
        D: Clone,
    {
        let slots = {
            let storage = self.storage.borrow();
            self.view(&storage.values)?
                .iter()
                .cloned()
                .collect::<Vec<_>>()
        };
        Ok(slots
            .into_iter()
            .map(|slot| slot.as_ref().clone())
            .collect())
    }

    pub fn reshape<S: MeshShapeInput + ?Sized>(&self, shape: &S) -> Result<Self, SourceError>
    where
        D: Clone,
    {
        let requested = shape_usizes(&shape.shape_values()?, self.len())?;
        let storage = self.storage.borrow();
        let view = self.view(&storage.values)?;
        let slots = view.iter().cloned().collect::<Vec<_>>();
        if let Ok(reshaped) = view.into_shape_with_order(IxDyn(&requested)) {
            let strides = reshaped.strides().to_vec();
            return Ok(Self {
                storage: Rc::clone(&self.storage),
                offset: self.offset,
                shape: requested,
                strides,
            });
        }
        drop(storage);
        let values = slots
            .into_iter()
            .map(|slot| slot.as_ref().clone())
            .collect();
        Self::from_vec(values, &requested)
    }

    pub fn transpose(&self, axes: &[usize]) -> Result<Self, SourceError> {
        if axes.len() != self.shape.len() {
            return Err(source_value_error("transpose permutation has the wrong rank"));
        }
        let mut seen = vec![false; axes.len()];
        for &axis in axes {
            if axis >= axes.len() || std::mem::replace(&mut seen[axis], true) {
                return Err(source_value_error("transpose axes are not a permutation"));
            }
        }
        if self.is_empty() {
            let result = Self {
                storage: Rc::clone(&self.storage),
                offset: self.offset,
                shape: axes.iter().map(|&axis| self.shape[axis]).collect(),
                strides: axes.iter().map(|&axis| self.strides[axis]).collect(),
            };
            result.validate_layout()?;
            return Ok(result);
        }
        let storage = self.storage.borrow();
        let transposed = self.view(&storage.values)?.permuted_axes(axes.to_vec());
        let shape = transposed.shape().to_vec();
        let strides = transposed.strides().to_vec();
        drop(storage);
        let result = Self {
            storage: Rc::clone(&self.storage),
            offset: self.offset,
            shape,
            strides,
        };
        result.validate_layout()?;
        Ok(result)
    }

    pub fn gather_axis(&self, axis: usize, indices: &[usize]) -> Result<Self, SourceError>
    where
        D: Clone,
    {
        if self.shape.is_empty() && axis == 0 {
            return Err(SourceError::new(
                SourceErrorClass::IndexError,
                "too many indices for array: array is 0-dimensional, but 1 were indexed",
            ));
        }
        if axis >= self.shape.len() {
            return Err(source_value_error("gather axis is out of bounds"));
        }
        if let Some(&index) = indices.iter().find(|&&index| index >= self.shape[axis]) {
            return Err(SourceError::new(
                SourceErrorClass::IndexError,
                format!(
                    "index {index} is out of bounds for axis {axis} with size {}",
                    self.shape[axis]
                ),
            ));
        }
        let storage = self.storage.borrow();
        let selected = self.view(&storage.values)?.select(Axis(axis), indices);
        let shape = selected.shape().to_vec();
        let slots = selected.iter().cloned().collect::<Vec<_>>();
        drop(storage);
        let values = slots
            .into_iter()
            .map(|slot| slot.as_ref().clone())
            .collect();
        Self::from_vec(values, &shape)
    }

    pub fn gather(&self, indices: &[usize]) -> Result<Self, SourceError>
    where
        D: Clone,
    {
        self.gather_axis(0, indices)
    }
}

#[cfg(target_pointer_width = "64")]
type NumpyDefaultInt = i64;
#[cfg(target_pointer_width = "32")]
type NumpyDefaultInt = i32;

enum PhysicalPopulation {
    Signed(NumpyDefaultInt),
    Unsigned(u64),
    Float(f64),
    Object(BigInt),
}

const PY_LONG_DEFAULT_MAX_STR_DIGITS: u32 = 4300;
const PY_LONG_STR_DIGITS_ERROR: &str = "Exceeds the limit (4300 digits) for integer string conversion; use sys.set_int_max_str_digits() to increase the limit";

fn py_long_decimal_limit() -> &'static BigInt {
    static LIMIT: OnceLock<BigInt> = OnceLock::new();
    LIMIT.get_or_init(|| BigInt::from(10_u8).pow(PY_LONG_DEFAULT_MAX_STR_DIGITS))
}

fn source_decimal_string(value: &BigInt) -> Result<String, SourceError> {
    if value.magnitude() >= py_long_decimal_limit().magnitude() {
        return Err(source_value_error(PY_LONG_STR_DIGITS_ERROR));
    }
    Ok(value.to_string())
}

fn source_physical_tuple(values: &[BigInt]) -> Result<String, SourceError> {
    let body = values
        .iter()
        .map(source_decimal_string)
        .collect::<Result<Vec<_>, _>>()?
        .join(", ");
    if values.len() == 1 {
        Ok(format!("({body},)"))
    } else {
        Ok(format!("({body})"))
    }
}

fn source_list(values: &[BigInt]) -> Result<String, SourceError> {
    let body = values
        .iter()
        .map(source_decimal_string)
        .collect::<Result<Vec<_>, _>>()?
        .join(", ");
    Ok(format!("[{body}]"))
}

fn physical_tuple(values: &[BigInt]) -> String {
    let body = values
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    if values.len() == 1 {
        format!("({body},)")
    } else {
        format!("({body})")
    }
}

fn transpose_trick_available_shapes(shapes: &[(&[usize], &[usize])]) -> String {
    let rendered = shapes
        .iter()
        .map(|(shape, _)| {
            let values = shape.iter().copied().map(BigInt::from).collect::<Vec<_>>();
            physical_tuple(&values)
        })
        .collect::<Vec<_>>();
    format!("[{}]", rendered.join(", "))
}

/// Apply the source's contiguous-submesh transpose trick.
pub fn _transpose_trick<S, D>(
    physical_mesh: &DeviceGrid<D>,
    mesh_shape: &S,
) -> Result<DeviceGrid<D>, SourceError>
where
    S: MeshShapeInput + ?Sized,
{
    let mesh_shape = mesh_shape.shape_values()?;
    let topology = physical_mesh.shape();
    let Some((_, available_shapes)) = _TRANSPOSE_TRICKS
        .iter()
        .find(|(known_topology, _)| *known_topology == topology)
    else {
        let topology = topology
            .iter()
            .copied()
            .map(BigInt::from)
            .collect::<Vec<_>>();
        let topology = source_physical_tuple(&topology)?;
        return Err(source_value_error(format!(
            "create_device_mesh cannot create contiguous submeshes for physical mesh topology {}",
            topology
        )));
    };

    let nontrivial_shape = mesh_shape
        .iter()
        .filter(|dimension| **dimension != BigInt::from(1_u8))
        .cloned()
        .collect::<Vec<_>>();
    let Some((_, transpose)) = available_shapes.iter().find(|(known_shape, _)| {
        known_shape.len() == nontrivial_shape.len()
            && known_shape
                .iter()
                .zip(&nontrivial_shape)
                .all(|(known, requested)| BigInt::from(*known) == *requested)
    }) else {
        let topology = topology
            .iter()
            .copied()
            .map(BigInt::from)
            .collect::<Vec<_>>();
        let mesh_shape = source_physical_tuple(&mesh_shape)?;
        let topology = source_physical_tuple(&topology)?;
        return Err(source_value_error(format!(
            "create_device_mesh cannot create contiguous submeshes for mesh_shape {} and physical mesh topology {}. Available mesh_shapes: {}",
            mesh_shape,
            topology,
            transpose_trick_available_shapes(available_shapes)
        )));
    };

    physical_mesh.transpose(transpose)
}

fn physical_device_list(representations: &[String]) -> String {
    format!("[{}]", representations.join(", "))
}

fn physical_extreme<I>(iterator: I, maximum: bool) -> Result<BigInt, SourceError>
where
    I: Iterator<Item = Result<BigInt, SourceError>>,
{
    let mut iterator = iterator;
    let mut result = iterator.next().ok_or_else(|| {
        source_value_error(if maximum {
            "max() arg is an empty sequence"
        } else {
            "min() arg is an empty sequence"
        })
    })??;
    for value in iterator {
        let value = value?;
        if (maximum && value > result) || (!maximum && value < result) {
            result = value;
        }
    }
    Ok(result)
}

fn numpy_population_product(
    dims: &[BigInt],
    cores_per_chip: &BigInt,
) -> Result<PhysicalPopulation, SourceError> {
    // Infer the common Python-int representation before reducing. In
    // particular, a later unsigned value must not retroactively reinterpret a
    // prefix already multiplied in signed arithmetic.
    let all_signed = dims
        .iter()
        .all(|value| NumpyDefaultInt::try_from(value).is_ok());
    let all_unsigned = dims
        .iter()
        .all(|value| value.sign() != num_bigint::Sign::Minus && u64::try_from(value).is_ok());
    let any_object = dims
        .iter()
        .any(|value| NumpyDefaultInt::try_from(value).is_err() && u64::try_from(value).is_err());

    if any_object {
        let mut product = dims
            .iter()
            .fold(BigInt::from(1_u8), |product, value| product * value);
        product *= cores_per_chip;
        return Ok(PhysicalPopulation::Object(product));
    }

    if all_signed {
        let mut product = 1_i128;
        for dimension in dims {
            product = product.wrapping_mul(
                NumpyDefaultInt::try_from(dimension).expect("all_signed was checked above") as i128,
            );
        }
        let cores = NumpyDefaultInt::try_from(cores_per_chip).map_err(|_| {
            overflow_error("Python integer too large to convert to NumPy default integer")
        })?;
        return Ok(PhysicalPopulation::Signed(
            (product as NumpyDefaultInt).wrapping_mul(cores),
        ));
    }

    if all_unsigned {
        let mut product = 1_u64;
        for dimension in dims {
            product = product
                .wrapping_mul(u64::try_from(dimension).expect("all_unsigned was checked above"));
        }
        let cores = u64::try_from(cores_per_chip).map_err(|_| {
            overflow_error("Python integer too large to convert to NumPy unsigned integer")
        })?;
        return Ok(PhysicalPopulation::Unsigned(product.wrapping_mul(cores)));
    }

    // A signed/unsigned Python-int mix has no exact fixed-width integer dtype;
    // NumPy resolves this host reduction through float64.
    let mut product = 1.0_f64;
    for dimension in dims {
        product *= dimension.to_string().parse::<f64>().unwrap_or_else(|_| {
            if dimension.sign() == num_bigint::Sign::Minus {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        });
    }
    product *= cores_per_chip
        .to_string()
        .parse::<f64>()
        .unwrap_or_else(|_| {
            if cores_per_chip.sign() == num_bigint::Sign::Minus {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        });
    Ok(PhysicalPopulation::Float(product))
}

fn physical_population_matches(population: &PhysicalPopulation, length: usize) -> bool {
    match population {
        PhysicalPopulation::Signed(value) => BigInt::from(*value) == BigInt::from(length),
        PhysicalPopulation::Unsigned(value) => *value == length as u64,
        PhysicalPopulation::Float(value) => *value == length as f64,
        PhysicalPopulation::Object(value) => *value == BigInt::from(length),
    }
}

fn physical_population_integer(population: &PhysicalPopulation) -> Option<BigInt> {
    match population {
        PhysicalPopulation::Signed(value) => Some(BigInt::from(*value)),
        PhysicalPopulation::Unsigned(value) => Some(BigInt::from(*value)),
        PhysicalPopulation::Object(value) => Some(value.clone()),
        PhysicalPopulation::Float(_) => None,
    }
}

fn physical_population_float(population: &PhysicalPopulation) -> f64 {
    match population {
        PhysicalPopulation::Signed(value) => *value as f64,
        PhysicalPopulation::Unsigned(value) => *value as f64,
        PhysicalPopulation::Float(value) => *value,
        PhysicalPopulation::Object(value) => value.to_string().parse().unwrap_or_else(|_| {
            if value.sign() == num_bigint::Sign::Minus {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        }),
    }
}

fn physical_populations_equal(left: &PhysicalPopulation, right: &PhysicalPopulation) -> bool {
    if matches!(left, PhysicalPopulation::Float(_)) || matches!(right, PhysicalPopulation::Float(_))
    {
        physical_population_float(left) == physical_population_float(right)
    } else {
        physical_population_integer(left) == physical_population_integer(right)
    }
}

fn physical_population_equals_bigint(population: &PhysicalPopulation, value: &BigInt) -> bool {
    match population {
        PhysicalPopulation::Signed(number) => BigInt::from(*number) == *value,
        PhysicalPopulation::Unsigned(number) => BigInt::from(*number) == *value,
        PhysicalPopulation::Object(number) => number == value,
        PhysicalPopulation::Float(number) => {
            let value = value.to_string().parse::<f64>().unwrap_or_else(|_| {
                if value.sign() == num_bigint::Sign::Minus {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }
            });
            *number == value
        }
    }
}

fn physical_host_dimension(value: &BigInt) -> Result<usize, SourceError> {
    if value.sign() == num_bigint::Sign::Minus {
        return Err(source_value_error("negative dimensions are not allowed"));
    }
    let max_intp = BigInt::from(NumpyDefaultInt::MAX);
    if value > &max_intp {
        return Err(source_value_error("Maximum allowed dimension exceeded"));
    }
    usize::try_from(value).map_err(|_| source_value_error("Maximum allowed dimension exceeded"))
}

fn physical_coordinate_index(
    coordinate: &BigInt,
    minimum: &BigInt,
    dimension: usize,
) -> Result<usize, SourceError> {
    let normalized = coordinate - minimum;
    if normalized.sign() == num_bigint::Sign::Minus {
        let distance =
            usize::try_from(-normalized).map_err(|_| index_error("index out of bounds"))?;
        return dimension
            .checked_sub(distance)
            .filter(|&index| index < dimension)
            .ok_or_else(|| index_error("index out of bounds"));
    }
    let index = usize::try_from(normalized).map_err(|_| index_error("index out of bounds"))?;
    if index >= dimension {
        return Err(index_error("index out of bounds"));
    }
    Ok(index)
}

fn physical_place_index(
    shape: &[usize],
    coords: &[BigInt],
    minimums: &[BigInt],
    core: Option<(BigInt, BigInt, usize)>,
) -> Result<Vec<usize>, SourceError> {
    let mut indices = Vec::with_capacity(shape.len());
    let coordinate_axes = shape.len() - usize::from(core.is_some());
    for axis in 0..coordinate_axes {
        let coordinate = coords
            .get(axis)
            .ok_or_else(|| index_error("tuple index out of range"))?;
        indices.push(physical_coordinate_index(
            coordinate,
            &minimums[axis],
            shape[axis],
        )?);
    }
    if let Some((core_value, minimum_core, dimension)) = core {
        indices.push(physical_coordinate_index(
            &core_value,
            &minimum_core,
            dimension,
        )?);
    }
    Ok(indices)
}

/// Rearrange a live sequence of TPU devices into its source physical object
/// grid. Each metadata phase is intentionally reacquired independently.
pub fn _get_physical_tpu_mesh<I, D>(devices: &I) -> Result<DeviceGrid<D>, SourceError>
where
    I: PhysicalDeviceInput<D> + ?Sized,
    D: Clone,
{
    let device_kind = devices.first_device_kind()?;
    let coordinates = devices
        .physical_coordinates()?
        .collect::<Result<Vec<_>, _>>()?;
    let coord_size = coordinates
        .first()
        .ok_or_else(|| index_error("list index out of range"))?
        .len();

    let mut max_coords = Vec::with_capacity(coord_size);
    for axis in 0..coord_size {
        let values = coordinates.iter().map(|coords| {
            coords
                .get(axis)
                .cloned()
                .ok_or_else(|| index_error("tuple index out of range"))
        });
        max_coords.push(physical_extreme(values, true)?);
    }
    let mut min_coords = Vec::with_capacity(coord_size);
    for axis in 0..coord_size {
        let values = coordinates.iter().map(|coords| {
            coords
                .get(axis)
                .cloned()
                .ok_or_else(|| index_error("tuple index out of range"))
        });
        min_coords.push(physical_extreme(values, false)?);
    }
    let dims = max_coords
        .iter()
        .zip(&min_coords)
        .map(|(high, low)| high - low + 1_u8)
        .collect::<Vec<_>>();

    let max_core = physical_extreme(devices.physical_core_on_chip()?, true)?;
    let min_core = physical_extreme(devices.physical_core_on_chip()?, false)?;
    let cores_per_chip = &max_core - &min_core + 1_u8;

    if dims.len() != 3 {
        return Err(assertion_error(physical_tuple(&dims)));
    }
    let device_len = devices.device_len()?;
    let population = numpy_population_product(&dims, &cores_per_chip)?;
    if !physical_population_matches(&population, device_len) {
        let representations = devices.physical_device_representations()?;
        let dims = source_physical_tuple(&dims)?;
        let cores_per_chip = source_decimal_string(&cores_per_chip)?;
        return Err(assertion_error(format!(
            "jax_devices={} dims={} cores_per_chip={}",
            physical_device_list(&representations),
            dims,
            cores_per_chip,
        )));
    }

    let output_shape = if device_kind == _TPU_V2 || device_kind == _TPU_V3 {
        dims[..2]
            .iter()
            .map(physical_host_dimension)
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .chain(std::iter::once(physical_host_dimension(&cores_per_chip)?))
            .collect::<Vec<_>>()
    } else if device_kind == _TPU_7X
        || device_kind == _TPU_7
        || device_kind == _TPU_8I
        || ((device_kind == _TPU_V5P || device_kind == _TPU_V5)
            && cores_per_chip == BigInt::from(2_u8))
    {
        dims.iter()
            .map(physical_host_dimension)
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .chain(std::iter::once(physical_host_dimension(&cores_per_chip)?))
            .collect::<Vec<_>>()
    } else {
        dims.iter()
            .map(physical_host_dimension)
            .collect::<Result<Vec<_>, _>>()?
    };

    let slot_count = output_shape.iter().try_fold(1_usize, |size, &dimension| {
        size.checked_mul(dimension)
            .ok_or_else(|| overflow_error("physical mesh shape exceeds host limits"))
    })?;
    let mut raw_slots = Vec::new();
    raw_slots
        .try_reserve_exact(slot_count)
        .map_err(|_| memory_error("unable to allocate physical mesh object grid"))?;
    raw_slots.resize_with(slot_count, || None::<D>);
    let mut slots = ndarray::ArrayD::from_shape_vec(IxDyn(&output_shape), raw_slots)
        .map_err(|_| source_value_error("physical mesh shape does not match object grid"))?;

    for placement in devices.physical_placements()? {
        let device = placement?;
        let coords = devices.physical_coordinates_for_device(&device)?;
        let core_axis = if device_kind == _TPU_V2 || device_kind == _TPU_V3 {
            let z = coords
                .get(2)
                .ok_or_else(|| index_error("tuple index out of range"))?;
            if *z != BigInt::from(0_u8) {
                let repr = devices.physical_device_repr(&device)?;
                return Err(assertion_error(repr));
            }
            let core = devices.physical_core_on_chip_for_device(&device)?;
            Some((core, min_core.clone(), output_shape[2]))
        } else if device_kind == _TPU_7X
            || device_kind == _TPU_7
            || device_kind == _TPU_8I
            || ((device_kind == _TPU_V5P || device_kind == _TPU_V5)
                && cores_per_chip == BigInt::from(2_u8))
        {
            let core = devices.physical_core_on_chip_for_device(&device)?;
            Some((
                core,
                min_core.clone(),
                *output_shape.last().expect("core axis exists"),
            ))
        } else {
            let core = devices.physical_core_on_chip_for_device(&device)?;
            if core != BigInt::from(0_u8) {
                let diagnostic_core = devices.physical_core_for_device(&device)?;
                let diagnostic_core = source_decimal_string(&diagnostic_core)?;
                let repr = devices.physical_device_repr(&device)?;
                return Err(assertion_error(format!(
                    "Creating meshes for TPU >v3 requires one device per chip (\"megacore\" mode). Got device id {diagnostic_core} for a device of kind {device_kind}: {repr}."
                )));
            }
            None
        };
        let indices = physical_place_index(&output_shape, &coords, &min_coords, core_axis)?;
        slots[IxDyn(&indices)] = Some(device);
    }

    let mut has_hole = false;
    for slot in slots.iter() {
        match slot {
            None => has_hole = true,
            Some(device) => {
                if devices.physical_compare_none(device)? {
                    has_hole = true;
                }
            }
        }
    }
    if has_hole {
        let representations = devices.physical_device_representations()?;
        return Err(assertion_error(format!(
            "Constructed mesh contains a \"hole\"; probable cause: coordinates of jax_devices are not a contiguous cuboid: {}",
            physical_device_list(&representations)
        )));
    }

    let values = slots
        .into_iter()
        .map(|slot| slot.expect("hole check completed"))
        .collect::<Vec<_>>();
    DeviceGrid::from_vec(values, &output_shape)
}

/// Create a device mesh for the source TPU7x/TPU7 small topologies.
pub fn _7x_create_device_mesh<S, I, D>(
    mesh_shape: &S,
    devices: &I,
) -> Result<Option<DeviceGrid<D>>, SourceError>
where
    S: MeshShapeInput + ?Sized,
    I: PhysicalDeviceInput<D> + ?Sized,
    D: Clone,
{
    let device_len = devices.device_len()?;
    if device_len % 8 != 0 || device_len > 32 {
        return Ok(None);
    }

    let physical_mesh = _get_physical_tpu_mesh(devices)?;
    if physical_mesh.shape()[0] > 2 || physical_mesh.shape()[1] > 2 {
        return Ok(None);
    }

    let mut indices = Vec::with_capacity(device_len);
    for offset in (0..device_len).step_by(8) {
        indices.extend(
            _7X_TRAY_2x2x2_RING_ORDER
                .iter()
                .map(|&index| index + offset),
        );
    }
    let device_mesh = devices.as_device_grid()?;
    let device_mesh = device_mesh.gather(&indices)?;
    Ok(Some(device_mesh.reshape(mesh_shape)?))
}

pub fn _tpu_v2_v3_create_device_mesh<S, I, D>(
    mesh_shape: &S,
    devices: &I,
) -> Result<DeviceGrid<D>, SourceError>
where
    S: MeshShapeInput + ?Sized,
    I: DeviceInput<D> + ?Sized,
    D: Clone,
{
    let device_len = devices.device_len()?;
    if device_len == 8 {
        let device_mesh = devices.as_device_grid()?;
        let device_mesh = device_mesh.gather(&_TRAY_RING_ORDER[..])?;
        return device_mesh.reshape(mesh_shape);
    }

    let shape_len = mesh_shape.shape_len()?;
    if shape_len == 0 {
        return Err(SourceError::new(
            SourceErrorClass::IndexError,
            "tuple index out of range",
        ));
    }
    let last = mesh_shape.shape_at(shape_len - 1)?;
    let device_mesh = devices.as_device_grid()?.reshape(mesh_shape)?;
    if last == BigInt::from(8_u8) {
        let rank = device_mesh.shape().len();
        if rank == 0 {
            return Err(SourceError::new(
                SourceErrorClass::IndexError,
                "too many indices for array: array is 0-dimensional, but 1 were indexed",
            ));
        }
        device_mesh.gather_axis(rank - 1, &_TRAY_RING_ORDER[..])
    } else {
        Ok(device_mesh)
    }
}

pub fn _v4i_v8i_create_device_mesh<S, I, D>(
    mesh_shape: &S,
    devices: &I,
) -> Result<Option<DeviceGrid<D>>, SourceError>
where
    S: MeshShapeInput + ?Sized,
    I: DeviceInput<D> + ?Sized,
    D: Clone,
{
    if devices.device_len()? != 4 {
        return Ok(None);
    }
    let device_mesh = devices.as_device_grid()?;
    let device_mesh = device_mesh.gather(&_TRAY_2x2_RING_ORDER[..])?;
    Ok(Some(device_mesh.reshape(mesh_shape)?))
}

/// Coordinate-sorted host mesh handler for TPU v5e, v5 lite, and v6 lite.
pub fn _v5e_create_device_mesh<S, I, D>(
    mesh_shape: &S,
    devices: &I,
) -> Result<Option<DeviceGrid<D>>, SourceError>
where
    S: MeshShapeInput + ?Sized,
    I: DeviceMetadataInput<D> + ?Sized,
    D: Clone,
{
    let (order, bounds) = sorted_metadata_devices(devices)?;
    let bound_x = bounds.x + 1_u8;
    let bound_y = bounds.y + 1_u8;
    let bound_z = bounds.z + 1_u8;

    if bound_x == BigInt::from(2_u8)
        && bound_y == BigInt::from(2_u8)
        && bound_z == BigInt::from(1_u8)
        && devices.device_len()? == 4
    {
        let device_mesh = devices.as_device_grid_in_order(&order)?;
        let device_mesh = device_mesh.gather(&_TRAY_2x2_RING_ORDER[..])?;
        return Ok(Some(device_mesh.reshape(mesh_shape)?));
    }

    if devices.device_len()? == 8 {
        let gather_order = if bound_x == BigInt::from(2_u8)
            && bound_y == BigInt::from(2_u8)
            && bound_z == BigInt::from(2_u8)
        {
            &_V5E_TRAY_IOTA_ORDER[..]
        } else {
            &_V5E_TRAY_RING_ORDER[..]
        };
        let device_mesh = devices.as_device_grid_in_order(&order)?;
        let device_mesh = device_mesh.gather(gather_order)?;
        return Ok(Some(device_mesh.reshape(mesh_shape)?));
    }

    if bound_x == BigInt::from(4_u8)
        && bound_y == BigInt::from(4_u8)
        && bound_z == BigInt::from(1_u8)
        && devices.device_len()? == 16
        && max_mesh_shape(mesh_shape)? == BigInt::from(devices.device_len()?)
    {
        let device_mesh = devices.as_device_grid_in_order(&order)?;
        let device_mesh = device_mesh.gather(&_TRAY_4x4_RING_ORDER[..])?;
        return Ok(Some(device_mesh.reshape(mesh_shape)?));
    }

    Ok(None)
}

/// Coordinate-sorted host mesh handler for TPU v5p and v5.
pub fn _v5p_create_device_mesh<S, I, D>(
    mesh_shape: &S,
    devices: &I,
) -> Result<Option<DeviceGrid<D>>, SourceError>
where
    S: MeshShapeInput + ?Sized,
    I: DeviceMetadataInput<D> + ?Sized,
    D: Clone,
{
    let (order, bounds) = sorted_metadata_devices(devices)?;
    if bounds.x + 1_u8 == BigInt::from(2_u8)
        && bounds.y + 1_u8 == BigInt::from(2_u8)
        && bounds.z + 1_u8 == BigInt::from(2_u8)
        && devices.device_len()? == 8
    {
        let device_mesh = devices.as_device_grid_in_order(&order)?;
        let device_mesh = device_mesh.gather(&_V5P_2x2x2_ORDER[..])?;
        return Ok(Some(device_mesh.reshape(mesh_shape)?));
    }
    Ok(None)
}

/// Source device-kind handler selected before the platform fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKindHandler {
    TpuV2V3,
    V4iV8i,
    V5e,
    V5p,
    Tpu7x,
}

const DEVICE_KIND_HANDLER_DICT: &[(&str, DeviceKindHandler)] = &[
    (_TPU_V2, DeviceKindHandler::TpuV2V3),
    (_TPU_V3, DeviceKindHandler::TpuV2V3),
    (_TPU_V4_LITE, DeviceKindHandler::V4iV8i),
    (_TPU_V5_LITE, DeviceKindHandler::V5e),
    (_TPU_V5E, DeviceKindHandler::V5e),
    (_TPU_V5P, DeviceKindHandler::V5p),
    (_TPU_V5, DeviceKindHandler::V5p),
    (_TPU_V6_LITE, DeviceKindHandler::V5e),
    (_TPU_7X, DeviceKindHandler::Tpu7x),
    (_TPU_7, DeviceKindHandler::Tpu7x),
    (_TPU_8I, DeviceKindHandler::V4iV8i),
];

type ErasedDeviceKindHandler = Arc<dyn Any + Send + Sync>;
type TypedDeviceKindHandler<D> = Arc<
    dyn Fn(
            &[BigInt],
            &dyn CreateDeviceMeshInput<D>,
            bool,
        ) -> Result<Option<DeviceGrid<D>>, SourceError>
        + Send
        + Sync,
>;

struct DeviceKindHandlerEntry {
    builtin: Option<DeviceKindHandler>,
    custom: IndexMap<TypeId, ErasedDeviceKindHandler>,
}

/// Shared mutable source registry for device-kind handlers.
#[derive(Clone)]
pub struct DeviceKindHandlerRegistry {
    entries: Arc<RwLock<IndexMap<String, DeviceKindHandlerEntry>>>,
}

fn default_device_kind_entries() -> IndexMap<String, DeviceKindHandlerEntry> {
    DEVICE_KIND_HANDLER_DICT
        .iter()
        .map(|(name, handler)| {
            (
                (*name).to_owned(),
                DeviceKindHandlerEntry {
                    builtin: Some(*handler),
                    custom: IndexMap::new(),
                },
            )
        })
        .collect()
}

fn global_device_kind_entries() -> &'static Arc<RwLock<IndexMap<String, DeviceKindHandlerEntry>>> {
    static ENTRIES: OnceLock<Arc<RwLock<IndexMap<String, DeviceKindHandlerEntry>>>> =
        OnceLock::new();
    ENTRIES.get_or_init(|| Arc::new(RwLock::new(default_device_kind_entries())))
}

impl DeviceKindHandlerRegistry {
    pub fn len(&self) -> usize {
        self.entries
            .read()
            .expect("device handler registry poisoned")
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn keys(&self) -> Vec<String> {
        self.entries
            .read()
            .expect("device handler registry poisoned")
            .keys()
            .cloned()
            .collect()
    }

    /// Return built-in entries in current ordered registry order.
    pub fn snapshot(&self) -> Vec<(String, DeviceKindHandler)> {
        self.entries
            .read()
            .expect("device handler registry poisoned")
            .iter()
            .filter_map(|(name, entry)| entry.builtin.map(|handler| (name.clone(), handler)))
            .collect()
    }

    /// Insert or replace a built-in-compatible entry while preserving key order.
    pub fn insert_builtin(&self, name: impl Into<String>, handler: DeviceKindHandler) {
        let name = name.into();
        let mut entries = self
            .entries
            .write()
            .expect("device handler registry poisoned");
        let replaced = {
            let entry = entries
                .entry(name)
                .or_insert_with(|| DeviceKindHandlerEntry {
                    builtin: Some(handler),
                    custom: IndexMap::new(),
                });
            entry.builtin = Some(handler);
            std::mem::take(&mut entry.custom)
        };
        drop(entries);
        drop(replaced);
    }

    /// Register a typed callback for one device type.
    ///
    /// The callback receives the canonical shape, original provider, and the
    /// source `contiguous_submeshes` option. Returning `None` deliberately
    /// falls through to the original platform dispatch.
    pub fn register<D, F>(&self, name: impl Into<String>, handler: F) -> bool
    where
        D: Clone + DeviceKindInput + 'static,
        F: Fn(
                &[BigInt],
                &dyn CreateDeviceMeshInput<D>,
                bool,
            ) -> Result<Option<DeviceGrid<D>>, SourceError>
            + Send
            + Sync
            + 'static,
    {
        let name = name.into();
        let typed: TypedDeviceKindHandler<D> = Arc::new(handler);
        let erased: ErasedDeviceKindHandler = Arc::new(typed);
        let mut entries = self
            .entries
            .write()
            .expect("device handler registry poisoned");
        let entry = entries
            .entry(name)
            .or_insert_with(|| DeviceKindHandlerEntry {
                builtin: None,
                custom: IndexMap::new(),
            });
        let replaced = entry.custom.shift_remove(&TypeId::of::<D>());
        entry.custom.insert(TypeId::of::<D>(), erased);
        drop(entries);
        let existed = replaced.is_some();
        drop(replaced);
        existed
    }

    pub fn remove(&self, name: &str) -> bool {
        let removed = self
            .entries
            .write()
            .expect("device handler registry poisoned")
            .shift_remove(name);
        let existed = removed.is_some();
        drop(removed);
        existed
    }

    pub fn clear(&self) {
        let old = {
            let mut entries = self
                .entries
                .write()
                .expect("device handler registry poisoned");
            std::mem::take(&mut *entries)
        };
        drop(old);
    }

    pub fn restore_defaults(&self) {
        let old = {
            let mut entries = self
                .entries
                .write()
                .expect("device handler registry poisoned");
            std::mem::replace(&mut *entries, default_device_kind_entries())
        };
        drop(old);
    }

    fn lookup<D>(
        &self,
        name: &str,
    ) -> (Option<DeviceKindHandler>, Option<TypedDeviceKindHandler<D>>)
    where
        D: Clone + DeviceKindInput + 'static,
    {
        let entries = self
            .entries
            .read()
            .expect("device handler registry poisoned");
        entries.get(name).map_or((None, None), |entry| {
            let custom = entry
                .custom
                .get(&TypeId::of::<D>())
                .and_then(|handler| handler.clone().downcast::<TypedDeviceKindHandler<D>>().ok())
                .map(|handler| (*handler).clone());
            (entry.builtin, custom)
        })
    }
}

/// Return the globally shared mutable registry; repeated access aliases it.
pub fn device_kind_handler_dict() -> DeviceKindHandlerRegistry {
    DeviceKindHandlerRegistry {
        entries: Arc::clone(global_device_kind_entries()),
    }
}

fn bigint_product(values: &[BigInt]) -> BigInt {
    values
        .iter()
        .fold(BigInt::from(1_u8), |product, value| product * value)
}

struct HandlerDispatch<D> {
    custom: Option<Option<DeviceGrid<D>>>,
    builtin: Option<DeviceKindHandler>,
}

fn registry_dispatch<I, D>(
    registry: &DeviceKindHandlerRegistry,
    kind: Option<&str>,
    shape: &[BigInt],
    provider: &I,
    contiguous: bool,
) -> Result<HandlerDispatch<D>, SourceError>
where
    I: CreateDeviceMeshInput<D>,
    D: Clone + DeviceKindInput + 'static,
{
    let Some(kind) = kind else {
        return Ok(HandlerDispatch {
            custom: None,
            builtin: None,
        });
    };
    let (builtin, custom) = registry.lookup::<D>(kind);
    if let Some(custom) = custom {
        return Ok(HandlerDispatch {
            custom: Some(custom(
                shape,
                provider as &dyn CreateDeviceMeshInput<D>,
                contiguous,
            )?),
            builtin,
        });
    }
    Ok(HandlerDispatch {
        custom: None,
        builtin,
    })
}

/// Creates a performant device mesh from an explicit device provider.
///
/// Device acquisition is provider-owned and occurs before shape conversion,
/// matching the source's `devices = xb.devices()` phase. Use
/// [`create_device_mesh_for_backend`] when the provider is a real PJRT backend.
pub fn create_device_mesh<S, I, D>(
    mesh_shape: &S,
    devices: &I,
    contiguous_submeshes: bool,
    allow_split_physical_axes: bool,
) -> Result<DeviceGrid<D>, SourceError>
where
    S: MeshShapeInput + ?Sized,
    I: CreateDeviceMeshInput<D>,
    D: Clone + DeviceKindInput + 'static,
{
    let new_mesh_shape = match mesh_shape.canonical_axis_sizes()? {
        Some(values) => values,
        None => {
            let source_repr = mesh_shape.source_repr()?;
            return Err(source_value_error(format!(
                "`mesh_shape` passed to `create_device_mesh` should be a sequence of ints. Got {source_repr}"
            )));
        }
    };
    let registry = device_kind_handler_dict();
    create_device_mesh_with_shape(
        &new_mesh_shape,
        devices,
        contiguous_submeshes,
        allow_split_physical_axes,
        move |kind, shape, provider, contiguous| {
            registry_dispatch(&registry, kind, shape, provider, contiguous)
        },
    )
}

/// Create a mesh from devices owned by a real PJRT backend.
///
/// The backend owns device acquisition and lifetime; this adapter only
/// supplies the host-side metadata contract used by `create_device_mesh`.
pub fn create_device_mesh_for_backend<S>(
    mesh_shape: &S,
    backend: &crate::_src::xla_bridge::PjrtBackend,
    contiguous_submeshes: bool,
    allow_split_physical_axes: bool,
) -> Result<DeviceGrid<PjrtDevice>, SourceError>
where
    S: MeshShapeInput + ?Sized,
{
    let devices = backend.devices().map_err(|error| {
        SourceError::with_cause(
            SourceErrorClass::RuntimeError,
            format!("xla_bridge devices failed: {error}"),
            error,
        )
    })?;
    let provider = PjrtDeviceMeshInput::new(&devices);
    create_device_mesh(
        mesh_shape,
        &provider,
        contiguous_submeshes,
        allow_split_physical_axes,
    )
}

fn create_device_mesh_with_shape<I, D, F>(
    new_mesh_shape: &[BigInt],
    devices: &I,
    contiguous_submeshes: bool,
    allow_split_physical_axes: bool,
    dispatch: F,
) -> Result<DeviceGrid<D>, SourceError>
where
    I: CreateDeviceMeshInput<D> + ?Sized,
    D: Clone + DeviceKindInput + 'static,
    F: FnOnce(Option<&str>, &[BigInt], &I, bool) -> Result<HandlerDispatch<D>, SourceError>,
{
    let device_len = DeviceInput::device_len(devices)?;
    if bigint_product(new_mesh_shape) != BigInt::from(device_len) {
        let diagnostic_device_len = DeviceInput::device_len(devices)?;
        let mesh_shape_repr = source_physical_tuple(new_mesh_shape)?;
        return Err(source_value_error(format!(
            "Number of devices {diagnostic_device_len} must equal the product of mesh_shape {mesh_shape_repr}"
        )));
    }

    let last_device = devices.last_device().map_err(|error| {
        if device_len == 0 && error.class == SourceErrorClass::IndexError {
            index_error("list index out of range")
        } else {
            error
        }
    })?;
    let device_kind = last_device.device_kind()?;

    let kind = device_kind.as_deref();
    let dispatch = dispatch(kind, new_mesh_shape, devices, contiguous_submeshes)?;
    let custom_registered = dispatch.custom.is_some();
    if let Some(Some(mesh)) = dispatch.custom {
        return Ok(mesh);
    }
    let builtin = if custom_registered {
        None
    } else {
        dispatch.builtin
    };
    if let Some(handler) = builtin {
        let result = match handler {
            DeviceKindHandler::TpuV2V3 => {
                Some(_tpu_v2_v3_create_device_mesh(&new_mesh_shape, devices)?)
            }
            DeviceKindHandler::V4iV8i => _v4i_v8i_create_device_mesh(&new_mesh_shape, devices)?,
            DeviceKindHandler::V5e => _v5e_create_device_mesh(&new_mesh_shape, devices)?,
            DeviceKindHandler::V5p => _v5p_create_device_mesh(&new_mesh_shape, devices)?,
            DeviceKindHandler::Tpu7x => _7x_create_device_mesh(&new_mesh_shape, devices)?,
        };
        if let Some(result) = result {
            return Ok(result);
        }
    }

    let platform = devices.device_platform(&last_device)?;
    if platform == "tpu" {
        let mut physical_mesh = _get_physical_tpu_mesh(devices)?;
        if contiguous_submeshes {
            physical_mesh = _transpose_trick(&physical_mesh, &new_mesh_shape)?;
        }
        return Ok(_create_device_mesh_for_nd_torus_with_options(
            &physical_mesh,
            &new_mesh_shape,
            allow_split_physical_axes,
        )?
        .0);
    }
    let platform = devices.device_platform(&last_device)?;
    if platform == "gpu" {
        let captured_devices = devices.capture_devices()?;
        let mut keyed_devices = captured_devices
            .into_iter()
            .map(|device| devices.device_id(&device).map(|id| (id, device)))
            .collect::<Result<Vec<_>, _>>()?;
        keyed_devices.sort_by(|left, right| left.0.cmp(&right.0));
        let sorted_devices = keyed_devices
            .into_iter()
            .map(|(_, device)| device)
            .collect::<Vec<_>>();
        return devices
            .as_device_grid_in_order(&sorted_devices)?
            .reshape(&new_mesh_shape);
    }

    DeviceInput::as_device_grid(devices)?.reshape(new_mesh_shape)
}

struct HybridGranuleInput<'a, I: ?Sized, D> {
    source: &'a I,
    devices: &'a [D],
}

impl<'a, I: ?Sized, D> DeviceInput<D> for HybridGranuleInput<'a, I, D>
where
    I: CreateDeviceMeshInput<D>,
    D: Clone + DeviceKindInput + 'static,
{
    fn device_len(&self) -> Result<usize, SourceError> {
        Ok(self.devices.len())
    }

    fn as_device_grid(&self) -> Result<DeviceGrid<D>, SourceError> {
        DeviceGrid::from_vec(self.devices.to_vec(), &[self.devices.len()])
    }
}

impl<'a, I: ?Sized, D> DeviceMetadataInput<D> for HybridGranuleInput<'a, I, D>
where
    I: CreateDeviceMeshInput<D>,
    D: Clone + DeviceKindInput,
{
    fn coordinates(&self) -> Result<DeviceCoordsIter<'_>, SourceError> {
        Ok(Box::new(self.devices.iter().map(|device| {
            self.source
                .physical_coordinates_for_device(device)
                .map(Some)
        })))
    }

    fn capture_devices(&self) -> Result<Vec<D>, SourceError> {
        Ok(self.devices.to_vec())
    }

    fn coordinates_for_devices<'b>(
        &'b self,
        devices: &'b [D],
    ) -> Result<DeviceCoordsIter<'b>, SourceError> {
        Ok(Box::new(devices.iter().map(|device| {
            self.source
                .physical_coordinates_for_device(device)
                .map(Some)
        })))
    }

    fn device_len(&self) -> Result<usize, SourceError> {
        Ok(self.devices.len())
    }

    fn as_device_grid_in_order(&self, devices: &[D]) -> Result<DeviceGrid<D>, SourceError> {
        DeviceGrid::from_vec(devices.to_vec(), &[devices.len()])
    }
}

impl<'a, I: ?Sized, D> PhysicalDeviceInput<D> for HybridGranuleInput<'a, I, D>
where
    I: CreateDeviceMeshInput<D>,
    D: Clone + DeviceKindInput + 'static,
{
    fn first_device_kind(&self) -> Result<String, SourceError> {
        self.devices
            .first()
            .ok_or_else(|| index_error("list index out of range"))?
            .device_kind()
            .map(|kind| kind.unwrap_or_default())
    }

    fn physical_coordinates(&self) -> Result<PhysicalCoordsIter<'_>, SourceError> {
        Ok(Box::new(self.devices.iter().map(|device| {
            self.source.physical_coordinates_for_device(device)
        })))
    }

    fn physical_core_on_chip(&self) -> Result<PhysicalCoreIter<'_>, SourceError> {
        Ok(Box::new(self.devices.iter().map(|device| {
            self.source.physical_core_on_chip_for_device(device)
        })))
    }

    fn physical_placements(&self) -> Result<PhysicalPlacementIter<'_, D>, SourceError> {
        Ok(Box::new(self.devices.iter().cloned().map(Ok)))
    }

    fn physical_coordinates_for_device(&self, device: &D) -> Result<Vec<BigInt>, SourceError> {
        self.source.physical_coordinates_for_device(device)
    }

    fn physical_core_on_chip_for_device(&self, device: &D) -> Result<BigInt, SourceError> {
        self.source.physical_core_on_chip_for_device(device)
    }

    fn physical_core_for_device(&self, device: &D) -> Result<BigInt, SourceError> {
        self.source.physical_core_for_device(device)
    }

    fn physical_device_repr(&self, device: &D) -> Result<String, SourceError> {
        self.source.physical_device_repr(device)
    }

    fn physical_device_representations(&self) -> Result<Vec<String>, SourceError> {
        self.devices
            .iter()
            .map(|device| self.source.physical_device_repr(device))
            .collect()
    }

    fn physical_compare_none(&self, device: &D) -> Result<bool, SourceError> {
        self.source.physical_compare_none(device)
    }
}

impl<'a, I: ?Sized, D> CreateDeviceMeshInput<D> for HybridGranuleInput<'a, I, D>
where
    I: CreateDeviceMeshInput<D>,
    D: Clone + DeviceKindInput + 'static,
{
    fn last_device(&self) -> Result<D, SourceError> {
        self.devices
            .last()
            .cloned()
            .ok_or_else(|| index_error("list index out of range"))
    }

    fn device_platform(&self, device: &D) -> Result<String, SourceError> {
        self.source.device_platform(device)
    }

    fn device_id(&self, device: &D) -> Result<BigInt, SourceError> {
        self.source.device_id(device)
    }
}

fn population_matches_len(population: &PhysicalPopulation, length: usize) -> bool {
    match population {
        PhysicalPopulation::Signed(value) => i128::from(*value) == length as i128,
        PhysicalPopulation::Unsigned(value) => u128::from(*value) == length as u128,
        PhysicalPopulation::Float(value) => *value == length as f64,
        PhysicalPopulation::Object(value) => value == &BigInt::from(length),
    }
}

fn hybrid_block_array<D: Clone>(mesh: &DeviceGrid<D>) -> Result<ArrayD<D>, SourceError> {
    let values = mesh.to_vec()?;
    ArrayD::from_shape_vec(IxDyn(mesh.shape()), values)
        .map_err(|error| source_value_error(error.to_string()))
}

fn hybrid_block_tree<D: Clone>(
    leaves: &[ArrayD<D>],
    dcn_shape: &[usize],
    depth: usize,
    leaf_index: &mut usize,
    result_rank: usize,
    dcn_rank: usize,
) -> Result<ArrayD<D>, SourceError> {
    if depth == dcn_rank {
        let leaf = leaves
            .get(*leaf_index)
            .ok_or_else(|| source_value_error("hybrid block leaf count mismatch"))?
            .clone();
        *leaf_index += 1;
        if leaf.ndim() == result_rank {
            return Ok(leaf);
        }
        let mut padded_shape = vec![1; result_rank - leaf.ndim()];
        padded_shape.extend_from_slice(leaf.shape());
        return leaf
            .into_shape_with_order(IxDyn(&padded_shape))
            .map_err(|error| source_value_error(error.to_string()));
    }

    let children = dcn_shape
        .get(depth)
        .copied()
        .ok_or_else(|| source_value_error("hybrid block nesting depth mismatch"))?;
    let mut nested = Vec::with_capacity(children);
    for _ in 0..children {
        nested.push(hybrid_block_tree(
            leaves,
            dcn_shape,
            depth + 1,
            leaf_index,
            result_rank,
            dcn_rank,
        )?);
    }
    let axis = result_rank - dcn_rank + depth;
    let views = nested.iter().map(|array| array.view()).collect::<Vec<_>>();
    concatenate(Axis(axis), &views).map_err(|error| source_value_error(error.to_string()))
}

/// Construct a hybrid mesh from an explicit provider-backed device sequence.
///
/// Granules are grouped in source order, optionally sorted by their source key,
/// and each group is passed through the same `create_device_mesh` core as the
/// ordinary public path. Use [`create_hybrid_device_mesh_for_backend`] for a
/// real PJRT backend.
pub fn create_hybrid_device_mesh<MS, DS, I, D>(
    mesh_shape: &MS,
    dcn_mesh_shape: &DS,
    devices: &I,
    process_is_granule: bool,
    should_sort_granules_by_key: bool,
    allow_split_physical_axes: bool,
) -> Result<DeviceGrid<D>, SourceError>
where
    MS: MeshShapeInput + ?Sized,
    DS: MeshShapeInput + ?Sized,
    I: HybridDeviceMeshInput<D> + ?Sized,
    D: Clone + DeviceKindInput + 'static,
{
    let first_device = devices.first_device()?;
    let attr = if process_is_granule {
        "process_index"
    } else {
        "slice_index"
    };
    match devices.hybrid_granule_key(&first_device, process_is_granule) {
        Ok(_) => {}
        Err(SourceError {
            class: SourceErrorClass::AttributeError,
            ..
        }) => {
            let diagnostic_device = devices.first_device()?;
            let device_repr = devices.physical_device_repr(&diagnostic_device)?;
            return Err(source_value_error(format!(
                "Device {device_repr} does not have attribute {attr}. See `process_is_granule` option."
            )));
        }
        Err(error) => return Err(error),
    }

    let captured_devices = devices.capture_devices()?;
    let mut granule_dict = IndexMap::<BigInt, Vec<D>>::new();
    for device in &captured_devices {
        let key = devices.hybrid_granule_key(device, process_is_granule)?;
        granule_dict.entry(key).or_default().push(device.clone());
    }
    let granules = if should_sort_granules_by_key {
        let mut keys = granule_dict.keys().cloned().collect::<Vec<_>>();
        keys.sort();
        keys.into_iter()
            .map(|key| granule_dict.get(&key).cloned().unwrap_or_default())
            .collect::<Vec<_>>()
    } else {
        granule_dict.into_values().collect::<Vec<_>>()
    };

    let dcn_shape = dcn_mesh_shape.shape_values()?;
    let dcn_population = numpy_population_product(&dcn_shape, &BigInt::from(1_u8))?;
    if !population_matches_len(&dcn_population, granules.len()) {
        let repr = dcn_mesh_shape.source_repr()?;
        return Err(source_value_error(format!(
            "Number of slices {} must equal the product of dcn_mesh_shape {repr}",
            granules.len()
        )));
    }
    let registry = device_kind_handler_dict();
    let per_granule_meshes = granules
        .iter()
        .map(|granule| {
            let registry = registry.clone();
            let granule_input = HybridGranuleInput {
                source: devices,
                devices: granule,
            };
            let new_mesh_shape = match mesh_shape.canonical_axis_sizes()? {
                Some(values) => values,
                None => {
                    let source_repr = mesh_shape.source_repr()?;
                    return Err(source_value_error(format!(
                        "`mesh_shape` passed to `create_device_mesh` should be a sequence of ints. Got {source_repr}"
                    )));
                }
            };
            create_device_mesh_with_shape(
                &new_mesh_shape,
                &granule_input,
                false,
                allow_split_physical_axes,
                move |kind, shape, provider, contiguous| {
                    registry_dispatch(&registry, kind, shape, provider, contiguous)
                },
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let dcn_shape = dcn_mesh_shape.shape_values()?;
    let dcn_shape_usizes = shape_usizes(&dcn_shape, granules.len())?;
    if dcn_shape_usizes.is_empty() {
        return per_granule_meshes
            .into_iter()
            .next()
            .ok_or_else(|| index_error("list index out of range"));
    }
    let leaves = per_granule_meshes
        .iter()
        .map(hybrid_block_array)
        .collect::<Result<Vec<_>, _>>()?;
    let inner_rank = leaves.iter().map(ArrayD::ndim).max().unwrap_or(0);
    let result_rank = inner_rank.max(dcn_shape_usizes.len());
    let mut leaf_index = 0;
    let assembled = hybrid_block_tree(
        &leaves,
        &dcn_shape_usizes,
        0,
        &mut leaf_index,
        result_rank,
        dcn_shape_usizes.len(),
    )?;
    if leaf_index != leaves.len() {
        return Err(source_value_error("hybrid block leaf count mismatch"));
    }
    let assembled = assembled.as_standard_layout().to_owned();
    let output_shape = assembled.shape().to_vec();
    let values = assembled.into_raw_vec_and_offset().0;
    DeviceGrid::from_vec(values, &output_shape)
}

/// Create a hybrid mesh from devices owned by a real PJRT backend.
pub fn create_hybrid_device_mesh_for_backend<MS, DS>(
    mesh_shape: &MS,
    dcn_mesh_shape: &DS,
    backend: &crate::_src::xla_bridge::PjrtBackend,
    process_is_granule: bool,
    should_sort_granules_by_key: bool,
    allow_split_physical_axes: bool,
) -> Result<DeviceGrid<PjrtDevice>, SourceError>
where
    MS: MeshShapeInput + ?Sized,
    DS: MeshShapeInput + ?Sized,
{
    let devices = backend.devices().map_err(|error| {
        SourceError::with_cause(
            SourceErrorClass::RuntimeError,
            format!("xla_bridge devices failed: {error}"),
            error,
        )
    })?;
    let provider = PjrtDeviceMeshInput::new(&devices);
    create_hybrid_device_mesh(
        mesh_shape,
        dcn_mesh_shape,
        &provider,
        process_is_granule,
        should_sort_granules_by_key,
        allow_split_physical_axes,
    )
}

pub fn _get_prime_factors(mut x: BigInt) -> Result<Vec<BigInt>, SourceError> {
    if x <= BigInt::from(0_u8) {
        return Err(SourceError::new(SourceErrorClass::AssertionError, ""));
    }

    let mut factors = Vec::new();
    let mut prime = BigInt::from(2_u8);
    while &prime * &prime <= x {
        while &x % &prime == BigInt::from(0_u8) {
            factors.push(prime.clone());
            x /= &prime;
        }
        prime += 1_u8;
    }
    if x > BigInt::from(1_u8) {
        factors.push(x);
    }
    Ok(factors)
}

fn index_combinations(values: &[usize], choose: usize) -> Vec<Vec<usize>> {
    fn visit(
        values: &[usize],
        choose: usize,
        start: usize,
        current: &mut Vec<usize>,
        output: &mut Vec<Vec<usize>>,
    ) {
        if current.len() == choose {
            output.push(current.clone());
            return;
        }
        let needed = choose - current.len();
        if values.len().saturating_sub(start) < needed {
            return;
        }
        for index in start..=values.len() - needed {
            current.push(values[index]);
            visit(values, choose, index + 1, current, output);
            current.pop();
        }
    }

    let mut output = Vec::new();
    if choose == 0 {
        output.push(Vec::new());
    } else if choose <= values.len() {
        visit(values, choose, 0, &mut Vec::new(), &mut output);
    }
    output
}

/// Assign logical axes to an N-D torus without splitting physical axes.
///
/// The two-argument entry point models the source's default
/// `allow_split_physical_axes=False`.  The option-bearing form makes the
/// optional delegation explicit without evaluating either input more than
/// once in its macro.
pub fn _create_device_mesh_for_nd_torus<S, D>(
    physical_mesh: &DeviceGrid<D>,
    mesh_shape: &S,
) -> Result<(DeviceGrid<D>, ndarray::Array2<i64>), SourceError>
where
    S: MeshShapeInput + ?Sized,
    D: Clone + DeviceKindInput,
{
    _create_device_mesh_for_nd_torus_with_options(physical_mesh, mesh_shape, false)
}

/// Option-bearing implementation of `_create_device_mesh_for_nd_torus`.
pub fn _create_device_mesh_for_nd_torus_with_options<S, D>(
    physical_mesh: &DeviceGrid<D>,
    mesh_shape: &S,
    allow_split_physical_axes: bool,
) -> Result<(DeviceGrid<D>, ndarray::Array2<i64>), SourceError>
where
    S: MeshShapeInput + ?Sized,
    D: Clone + DeviceKindInput,
{
    let physical_shape = physical_mesh.shape().to_vec();
    // The source first builds an assignment list by traversing the live
    // sequence, then separately enumerates it after the metadata branch.
    // Keep these phases independent; stateful providers can change or fail
    // between them.
    let initial_shape = mesh_shape.shape_values()?;
    let initial_rank = initial_shape.len();

    // Match the source short-circuit: no device metadata is read for a
    // non-four-dimensional mesh.  Unknown metadata means the priority map is
    // absent, exactly like getattr(device, "device_kind", None).
    let priority_map = if physical_shape.len() == 4 {
        let first_handle = physical_mesh.first_handle()?;
        match first_handle.device_kind() {
            Ok(Some(kind)) if kind == _TPU_7X || kind == _TPU_7 => Some([1_usize, 2, 3, 0]),
            Ok(_)
            | Err(SourceError {
                class: SourceErrorClass::AttributeError,
                ..
            }) => None,
            Err(error) => return Err(error),
        }
    } else {
        None
    };

    let logical_shape = mesh_shape.shape_values()?;
    let mut assignable_physical_mesh = physical_shape.clone();
    let unit = BigInt::from(1_u8);
    let mut axis_assignment = vec![Vec::<usize>::new(); initial_rank];
    for logical_axis_index in (0..logical_shape.len()).rev() {
        let logical_axis_size = &logical_shape[logical_axis_index];
        let mut assigned = false;
        for num_axes in (1..=physical_shape.len()).rev() {
            let mut candidates = index_combinations(
                &(0..assignable_physical_mesh.len()).collect::<Vec<_>>(),
                num_axes,
            );
            if let Some(priority) = priority_map {
                candidates.sort_by_key(|candidate| {
                    let best = candidate
                        .iter()
                        .map(|&index| priority[index])
                        .min()
                        .expect("non-empty candidate");
                    let total = candidate
                        .iter()
                        .map(|&index| priority[index])
                        .sum::<usize>();
                    (best, total)
                });
            }
            for candidate in candidates {
                let candidate_values = candidate
                    .iter()
                    .map(|&index| BigInt::from(assignable_physical_mesh[index]))
                    .collect::<Vec<_>>();
                let candidate_product = numpy_population_product(&candidate_values, &unit)?;
                if physical_population_equals_bigint(&candidate_product, logical_axis_size) {
                    *axis_assignment
                        .get_mut(logical_axis_index)
                        .ok_or_else(|| index_error("list assignment index out of range"))? =
                        candidate.clone();
                    for &index in &candidate {
                        assignable_physical_mesh[index] = 0;
                    }
                    assigned = true;
                    break;
                }
            }
            if assigned {
                break;
            }
        }

        if !assigned && logical_axis_size > &BigInt::from(1_u8) {
            if allow_split_physical_axes {
                return _create_device_mesh_for_nd_torus_splitting_axes(physical_mesh, mesh_shape);
            }
            return Err(SourceError::new(
                SourceErrorClass::NotImplementedError,
                format!(
                    "Failed to find assignment for logical_axis_index {logical_axis_index} of size {logical_axis_size} with remaining assignable mesh {assignable_physical_mesh:?}. The size of each axis in your logical mesh must be equal to the product of some subset of the physical mesh axis sizes. E.g. logical mesh (4, 16) is compatible with physical mesh 4x4x4 since 4=4 and 16=4x4. If you want to split physical axes, set  allow_split_physical_axes to True."
                ),
            ));
        }
    }

    let mut transpose = Vec::new();
    let output_rank = mesh_shape.shape_len()?;
    let mut assignment = ndarray::Array2::from_elem((physical_shape.len(), output_rank), 1_i64);
    for (logical_axis, physical_axes) in axis_assignment.iter().enumerate() {
        for &physical_axis in physical_axes {
            if logical_axis >= output_rank {
                return Err(index_error(format!(
                    "index {logical_axis} is out of bounds for axis 1 with size {output_rank}"
                )));
            }
            assignment[(physical_axis, logical_axis)] =
                i64::try_from(physical_shape[physical_axis]).map_err(|_| {
                    overflow_error("Python integer too large to convert to NumPy int64")
                })?;
            transpose.push(physical_axis);
        }
    }

    let logical_mesh = physical_mesh.transpose(&transpose)?.reshape(mesh_shape)?;
    Ok((logical_mesh, assignment))
}

/// Assign logical axes to a physical torus while allowing physical-axis splits.
pub fn _create_device_mesh_for_nd_torus_splitting_axes<S, D>(
    physical_mesh: &DeviceGrid<D>,
    mesh_shape: &S,
) -> Result<(DeviceGrid<D>, Array2<i64>), SourceError>
where
    S: MeshShapeInput + ?Sized,
    D: Clone,
{
    let physical_shape = physical_mesh.shape();
    let physical_shape_values = physical_shape
        .iter()
        .copied()
        .map(BigInt::from)
        .collect::<Vec<_>>();
    let unit = BigInt::from(1_u8);
    let physical_device_count = numpy_population_product(&physical_shape_values, &unit)?;
    let logical_product_values = mesh_shape.shape_values()?;
    let logical_device_count = numpy_population_product(&logical_product_values, &unit)?;
    if !physical_populations_equal(&physical_device_count, &logical_device_count) {
        return Err(source_value_error(format!(
            "The number of devices in physical mesh {} does not match the number of devices in logical mesh {}.",
            physical_tuple(&physical_shape_values),
            mesh_shape.shape_repr(&logical_product_values)
        )));
    }

    let logical_shape = mesh_shape.shape_values()?;

    let mut assignment = Array2::from_elem((physical_shape.len(), logical_shape.len()), 1_i64);
    for logical_axis in (0..logical_shape.len()).rev() {
        let logical_axis_size = logical_shape[logical_axis].clone();
        let mut best_assignment = None;
        for candidate in _enumerate_feasible_logical_axis_assignments(
            physical_shape,
            &assignment,
            logical_axis_size,
        ) {
            let candidate = candidate?;
            let is_better = match best_assignment.as_ref() {
                None => true,
                Some(best) => _prefer_first_logical_axis_assignment(
                    &candidate,
                    best,
                    physical_shape,
                    &assignment,
                )?,
            };
            if is_better {
                best_assignment = Some(candidate);
            }
        }
        let best_assignment = best_assignment.ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "int() argument must be a string, a bytes-like object or a real number, not 'NoneType'",
            )
        })?;
        for (physical_axis, &value) in best_assignment.iter().enumerate() {
            assignment[(physical_axis, logical_axis)] = value;
        }
    }

    let logical_mesh = _generate_logical_mesh(physical_mesh, &logical_shape, &assignment)?;
    Ok((logical_mesh, assignment))
}

/// Return whether the first logical-axis assignment is preferred by JAX's
/// split-axis heuristics.
///
/// Products are performed as signed `np.int64` products, including wrapping
/// overflow. An empty product has the source NumPy scalar identity (one), so
/// it compares the same as the empty `float64` product in the source routine.
pub fn _prefer_first_logical_axis_assignment(
    x: &Array1<i64>,
    y: &Array1<i64>,
    physical_mesh_shape: &[usize],
    assignment: &Array2<i64>,
) -> Result<bool, SourceError> {
    let product = |values: &[i64]| {
        values
            .iter()
            .copied()
            .fold(1_i64, |total, value| total.wrapping_mul(value))
    };

    let whole_axis_product = |values: &Array1<i64>| -> Result<i64, SourceError> {
        let mut selected = Vec::new();
        for (index, &value) in values.iter().enumerate() {
            let shape = physical_mesh_shape
                .get(index)
                .ok_or_else(|| index_error("tuple index out of range"))?;
            if usize::try_from(value).ok() == Some(*shape) {
                selected.push(value);
            }
        }
        Ok(product(&selected))
    };

    let x_whole_axis_size = whole_axis_product(x)?;
    let y_whole_axis_size = whole_axis_product(y)?;
    if x_whole_axis_size != y_whole_axis_size {
        return Ok(x_whole_axis_size > y_whole_axis_size);
    }

    let whole_axis_count = |values: &Array1<i64>| -> Result<usize, SourceError> {
        let mut count = 0;
        for (index, &value) in values.iter().enumerate() {
            let shape = physical_mesh_shape
                .get(index)
                .ok_or_else(|| index_error("tuple index out of range"))?;
            if usize::try_from(value).ok() == Some(*shape) && value > 1 {
                count += 1;
            }
        }
        Ok(count)
    };

    let x_num_whole_axes = whole_axis_count(x)?;
    let y_num_whole_axes = whole_axis_count(y)?;
    if x_num_whole_axes != y_num_whole_axes {
        return Ok(x_num_whole_axes > y_num_whole_axes);
    }

    // Keep the source's literal predicate. Although the source comment calls
    // this a non-overlap score, it multiplies candidate entries at indices
    // whose already-assigned row product is greater than one.
    let assigned_physical_mesh_shape = assignment
        .axis_iter(Axis(0))
        .map(|row| product(&row.iter().copied().collect::<Vec<_>>()))
        .collect::<Vec<_>>();
    let selected_product = |values: &Array1<i64>| -> Result<i64, SourceError> {
        let mut selected = Vec::new();
        for (index, &value) in values.iter().enumerate() {
            if *assigned_physical_mesh_shape.get(index).ok_or_else(|| {
                index_error(format!(
                    "index {index} is out of bounds for axis 0 with size {}",
                    assigned_physical_mesh_shape.len()
                ))
            })? > 1
            {
                selected.push(value);
            }
        }
        Ok(product(&selected))
    };

    let x_non_overlapping_axis_size = selected_product(x)?;
    let y_non_overlapping_axis_size = selected_product(y)?;
    if x_non_overlapping_axis_size != y_non_overlapping_axis_size {
        return Ok(x_non_overlapping_axis_size > y_non_overlapping_axis_size);
    }

    Ok(x.iter().cmp(y.iter()).is_gt())
}

/// Generate a logical device mesh from a physical mesh and int64 assignment.
///
/// Label construction, physical reshape, stable triple sort, transpose, and
/// final reshape intentionally follow `_generate_logical_mesh` order.
pub fn _generate_logical_mesh<S, D>(
    physical_mesh: &DeviceGrid<D>,
    logical_mesh_shape: &S,
    assignment: &Array2<i64>,
) -> Result<DeviceGrid<D>, SourceError>
where
    S: MeshShapeInput + ?Sized,
    D: Clone,
{
    let physical_rank = physical_mesh.shape().len();
    let assignment_shape = assignment.raw_dim();

    let physical_rank_i64 = i64::try_from(physical_rank)
        .map_err(|_| overflow_error("physical mesh rank does not fit in int64"))?;

    let broadcast_error = |source_shape: [usize; 2]| {
        let source_shape = source_shape
            .into_iter()
            .map(BigInt::from)
            .collect::<Vec<_>>();
        let requested_shape = [assignment_shape[0], assignment_shape[1]]
            .into_iter()
            .map(BigInt::from)
            .collect::<Vec<_>>();
        source_value_error(format!(
            "operands could not be broadcast together with remapped shapes [original->remapped]: {} and requested shape {}",
            shape_tuple(&source_shape),
            shape_tuple(&requested_shape)
        ))
    };

    let physical_indices = Array1::from_iter(0_i64..physical_rank_i64)
        .insert_axis(Axis(1))
        .broadcast(assignment_shape)
        .ok_or_else(|| broadcast_error([physical_rank, 1]))?
        .iter()
        .copied()
        .collect::<Vec<_>>();
    // Match the source's observable order: the physical broadcast is complete
    // before a fallible logical-shape provider is probed.
    let logical_rank = logical_mesh_shape.shape_len()?;
    let logical_rank_i64 = i64::try_from(logical_rank)
        .map_err(|_| overflow_error("logical mesh rank does not fit in int64"))?;
    let logical_indices = Array1::from_iter(0_i64..logical_rank_i64)
        .insert_axis(Axis(0))
        .broadcast(assignment_shape)
        .ok_or_else(|| broadcast_error([1, logical_rank]))?
        .iter()
        .copied()
        .collect::<Vec<_>>();

    let assignment_values = assignment
        .as_standard_layout()
        .iter()
        .copied()
        .map(BigInt::from)
        .collect::<Vec<_>>();
    let reshaped = physical_mesh.reshape(&assignment_values)?;

    let mut triples = logical_indices
        .into_iter()
        .zip(physical_indices)
        .enumerate()
        .map(|(original_position, (logical_axis, physical_axis))| {
            (logical_axis, physical_axis, original_position)
        })
        .collect::<Vec<_>>();
    if triples.is_empty() {
        return Err(source_value_error(
            "not enough values to unpack (expected 3, got 0)",
        ));
    }
    triples.sort();
    let transpose_axes = triples
        .into_iter()
        .map(|(_, _, original_position)| original_position)
        .collect::<Vec<_>>();
    let transposed = reshaped.transpose(&transpose_axes)?;

    let logical_shape_values = logical_mesh_shape.shape_values()?;
    transposed.reshape(&logical_shape_values)
}

fn floor_divide_int64(numerator: i64, denominator: i64) -> i64 {
    if denominator == 0 {
        // NumPy's integer floor-divide loop returns zero and records a
        // divide-by-zero floating status; the caller emits the shared
        // RuntimeWarning after the vectorized operation completes.
        return 0;
    }
    if numerator == i64::MIN && denominator == -1 {
        return i64::MIN;
    }
    let quotient = numerator / denominator;
    if ((numerator > 0) != (denominator > 0)) && quotient.wrapping_mul(denominator) != numerator {
        quotient - 1
    } else {
        quotient
    }
}

fn floor_float_to_bigint(value: f64) -> Result<BigInt, SourceError> {
    if value.is_nan() {
        return Err(assertion_error(""));
    }
    debug_assert!(value.is_finite());
    let value = value.floor();
    if value >= 0.0 {
        Ok(BigInt::from(value as u128))
    } else {
        Ok(BigInt::from(value as i128))
    }
}

/// Factor a value that reached the source helper as a NumPy floating scalar.
///
/// The Python helper keeps `prime` as an arbitrary-precision integer, while
/// the NumPy scalar supplies the comparison, remainder, and division
/// operations.  Keeping that split matters for non-finite values: `+inf`
/// passes the source assertion and enters the trial loop.  Its first scalar
/// remainder is invalid and follows NumPy's warning policy; with an error
/// policy this returns before the otherwise unbounded source loop continues.
fn float_prime_factors(mut value: f64) -> Result<Vec<BigInt>, SourceError> {
    if value.is_nan() || value <= 0.0 {
        return Err(assertion_error(""));
    }

    let mut factors = Vec::new();
    let mut prime = BigInt::from(2_u8);
    loop {
        // Python computes p*p as an integer, then NumPy performs the scalar
        // comparison.  Every finite path that reaches this adapter has a
        // representable p; the f64 conversion models that scalar comparison.
        let prime_float = prime.to_string().parse::<f64>().unwrap_or(f64::INFINITY);
        if prime_float * prime_float > value {
            break;
        }

        loop {
            let remainder = value % prime_float;
            if remainder.is_nan() {
                warn_with_source_cause(
                    "invalid value encountered in scalar remainder",
                    "RuntimeWarning",
                )?;
            }
            if remainder != 0.0 {
                break;
            }
            factors.push(prime.clone());
            value /= prime_float;
        }
        prime += 1_u8;
    }
    if value > 1.0 {
        factors.push(floor_float_to_bigint(value)?);
    }
    Ok(factors)
}

fn warn_with_source_cause(message: &str, category: &str) -> Result<(), SourceError> {
    super::deprecations::warn_with_category(message, category, 1_u8).map_err(|error| {
        SourceError::with_cause(
            SourceErrorClass::RuntimeWarning,
            error.message.clone(),
            error,
        )
    })
}

fn emit_floor_divide_warnings(
    divide_by_zero: bool,
    overflow: bool,
    invalid: bool,
) -> Result<(), SourceError> {
    if divide_by_zero {
        super::deprecations::warn_with_category(
            "divide by zero encountered in floor_divide",
            "RuntimeWarning",
            1_u8,
        )
        .map_err(|error| {
            SourceError::with_cause(
                SourceErrorClass::RuntimeWarning,
                error.message.clone(),
                error,
            )
        })?;
    }
    if overflow {
        super::deprecations::warn_with_category(
            "overflow encountered in floor_divide",
            "RuntimeWarning",
            1_u8,
        )
        .map_err(|error| {
            SourceError::with_cause(
                SourceErrorClass::RuntimeWarning,
                error.message.clone(),
                error,
            )
        })?;
    }
    if invalid {
        warn_with_source_cause(
            "invalid value encountered in floor_divide",
            "RuntimeWarning",
        )?;
    }
    Ok(())
}

fn one_dimensional_broadcast_error(left: usize, right: usize) -> SourceError {
    source_value_error(format!(
        "operands could not be broadcast together with shapes ({left},) ({right},)"
    ))
}

fn broadcast_length(left: usize, right: usize) -> Result<usize, SourceError> {
    if left == right {
        Ok(left)
    } else if left == 1 {
        Ok(right)
    } else if right == 1 {
        Ok(left)
    } else {
        Err(one_dimensional_broadcast_error(left, right))
    }
}

fn cpython_axis_tuple_hash(value: &[usize]) -> u64 {
    cpython_tuple_hash64(value.iter().map(|&axis| axis as u64))
}

enum CpythonTupleSlot {
    Empty,
    Occupied { hash: u64, value: Vec<usize> },
}

struct CpythonTupleSet {
    slots: Vec<CpythonTupleSlot>,
    used: usize,
    fill: usize,
}

impl CpythonTupleSet {
    fn new() -> Self {
        Self {
            slots: (0..8).map(|_| CpythonTupleSlot::Empty).collect(),
            used: 0,
            fill: 0,
        }
    }

    fn insert(&mut self, value: Vec<usize>) {
        let hash = cpython_axis_tuple_hash(&value);
        let mask = self.slots.len() - 1;
        let mut index = (hash as usize) & mask;
        let mut perturb = hash;
        loop {
            for _ in 0..9 {
                match &self.slots[index] {
                    CpythonTupleSlot::Empty => {
                        self.slots[index] = CpythonTupleSlot::Occupied { hash, value };
                        self.used += 1;
                        self.fill += 1;
                        if self.fill.saturating_mul(5) >= mask.saturating_mul(3) {
                            self.resize();
                        }
                        return;
                    }
                    CpythonTupleSlot::Occupied {
                        hash: existing_hash,
                        value: existing_value,
                    } if *existing_hash == hash && *existing_value == value => return,
                    CpythonTupleSlot::Occupied { .. } => {
                        index = (index + 1) & mask;
                    }
                }
            }
            perturb >>= 5;
            index = (index
                .wrapping_mul(5)
                .wrapping_add(1)
                .wrapping_add(perturb as usize))
                & mask;
        }
    }

    fn resize(&mut self) {
        let requested = self.used.saturating_mul(4);
        let mut size = 8_usize;
        while size <= requested {
            size = size.saturating_mul(2);
        }
        let old_slots = std::mem::replace(
            &mut self.slots,
            (0..size).map(|_| CpythonTupleSlot::Empty).collect(),
        );
        self.fill = 0;
        self.used = 0;
        for slot in old_slots {
            if let CpythonTupleSlot::Occupied { hash, value } = slot {
                self.insert_rehashed(hash, value);
            }
        }
    }

    fn insert_rehashed(&mut self, hash: u64, value: Vec<usize>) {
        let mask = self.slots.len() - 1;
        let mut index = (hash as usize) & mask;
        let mut perturb = hash;
        loop {
            for _ in 0..9 {
                if matches!(self.slots[index], CpythonTupleSlot::Empty) {
                    self.slots[index] = CpythonTupleSlot::Occupied { hash, value };
                    self.used += 1;
                    self.fill += 1;
                    return;
                }
                index = (index + 1) & mask;
            }
            perturb >>= 5;
            index = (index
                .wrapping_mul(5)
                .wrapping_add(1)
                .wrapping_add(perturb as usize))
                & mask;
        }
    }

    fn into_values(self) -> Vec<Vec<usize>> {
        self.slots
            .into_iter()
            .filter_map(|slot| match slot {
                CpythonTupleSlot::Empty => None,
                CpythonTupleSlot::Occupied { value, .. } => Some(value),
            })
            .collect()
    }
}

fn insert_axis_combinations(
    set: &mut CpythonTupleSet,
    source: &[usize],
    remaining: usize,
    start: usize,
    current: &mut Vec<usize>,
) {
    if remaining == 0 {
        set.insert(current.clone());
        return;
    }
    if source.len().saturating_sub(start) < remaining {
        return;
    }
    let last = source.len() - remaining;
    for position in start..=last {
        current.push(source[position]);
        insert_axis_combinations(set, source, remaining - 1, position + 1, current);
        current.pop();
    }
}

struct FeasibleEnumeratorState {
    factors: Vec<BigInt>,
    assignments_by_factor: Vec<Vec<Vec<usize>>>,
    next_indices: Vec<usize>,
    physical_rank: usize,
    exhausted: bool,
}

pub struct FeasibleLogicalAxisAssignments<'a> {
    physical_mesh_shape: &'a [usize],
    assignment: &'a Array2<i64>,
    logical_axis_size: BigInt,
    state: Option<FeasibleEnumeratorState>,
    failed: bool,
}

impl<'a> FeasibleLogicalAxisAssignments<'a> {
    fn initialize(&mut self) -> Result<FeasibleEnumeratorState, SourceError> {
        let logical_factors = _get_prime_factors(self.logical_axis_size.clone())?;
        let mut factor_groups = Vec::<(BigInt, usize, Vec<usize>)>::new();
        for factor in logical_factors {
            if let Some((_, multiplicity, _)) = factor_groups
                .iter_mut()
                .find(|(known_factor, _, _)| *known_factor == factor)
            {
                *multiplicity += 1;
            } else {
                factor_groups.push((factor, 1, Vec::new()));
            }
        }

        let physical_shape_is_uint64 = self
            .physical_mesh_shape
            .iter()
            .any(|&value| value > i64::MAX as usize);
        let row_products = self
            .assignment
            .axis_iter(Axis(0))
            .map(|row| {
                row.iter()
                    .copied()
                    .fold(1_i64, |product, value| product.wrapping_mul(value))
            })
            .collect::<Vec<_>>();
        let output_len = broadcast_length(self.physical_mesh_shape.len(), row_products.len())?;
        enum AvailableDimension {
            Integer(BigInt),
            Float(f64),
        }

        let mut available_values = Vec::with_capacity(output_len);
        let mut divide_by_zero = false;
        let mut overflow = false;
        let mut invalid = false;
        for index in 0..output_len {
            let physical_index = if self.physical_mesh_shape.len() == 1 {
                0
            } else {
                index
            };
            let product = row_products[if row_products.len() == 1 { 0 } else { index }];
            if physical_shape_is_uint64 {
                let physical_value = self.physical_mesh_shape[physical_index] as f64;
                let product_value = product as f64;
                if product == 0 {
                    if physical_value == 0.0 {
                        invalid = true;
                    } else {
                        divide_by_zero = true;
                    }
                }
                let quotient = physical_value / product_value;
                if quotient.is_finite() {
                    // A finite binary64 integer above 2**53 is even. The
                    // source scalar helper removes those powers of two
                    // before its trial prime exceeds 2**53; the remaining
                    // odd value is exactly representable, so exact BigInt
                    // factorization has the same factors as the scalar path.
                    available_values.push(AvailableDimension::Integer(floor_float_to_bigint(
                        quotient,
                    )?));
                } else {
                    available_values.push(AvailableDimension::Float(quotient));
                }
            } else {
                let physical_value = i64::try_from(self.physical_mesh_shape[physical_index])
                    .expect("signed dtype discovery checked above");
                divide_by_zero |= product == 0;
                overflow |= physical_value == i64::MIN && product == -1;
                available_values.push(AvailableDimension::Integer(BigInt::from(
                    floor_divide_int64(physical_value, product),
                )));
            }
        }

        emit_floor_divide_warnings(divide_by_zero, overflow, invalid)?;

        for (index, available) in available_values.into_iter().enumerate() {
            let factors_for_dimension = match available {
                AvailableDimension::Integer(value) => _get_prime_factors(value)?,
                AvailableDimension::Float(value) => float_prime_factors(value)?,
            };
            for factor in factors_for_dimension {
                if let Some((_, _, axes)) = factor_groups
                    .iter_mut()
                    .find(|(known_factor, _, _)| *known_factor == factor)
                {
                    axes.push(index);
                }
            }
        }

        let mut factors = Vec::with_capacity(factor_groups.len());
        let mut assignments_by_factor = Vec::with_capacity(factor_groups.len());
        for (factor, multiplicity, axes) in factor_groups {
            let mut set = CpythonTupleSet::new();
            insert_axis_combinations(&mut set, &axes, multiplicity, 0, &mut Vec::new());
            factors.push(factor);
            assignments_by_factor.push(set.into_values());
        }
        let exhausted = assignments_by_factor.iter().any(Vec::is_empty);
        let next_indices = vec![0; assignments_by_factor.len()];
        Ok(FeasibleEnumeratorState {
            factors,
            assignments_by_factor,
            next_indices,
            physical_rank: self.physical_mesh_shape.len(),
            exhausted,
        })
    }
}

impl Iterator for FeasibleLogicalAxisAssignments<'_> {
    type Item = Result<Array1<i64>, SourceError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        if self.state.is_none() {
            match self.initialize() {
                Ok(state) => self.state = Some(state),
                Err(error) => {
                    self.failed = true;
                    return Some(Err(error));
                }
            }
        }

        let mut factor_error = None;
        let mut output = None;
        {
            let state = self.state.as_mut().expect("initialized above");
            if state.exhausted {
                return None;
            }
            let mut result = Array1::from_elem(state.physical_rank, 1_i64);
            for (factor_index, choices) in state.assignments_by_factor.iter().enumerate() {
                let factor = match i64::try_from(&state.factors[factor_index]) {
                    Ok(factor) => factor,
                    Err(_) => {
                        factor_error = Some(overflow_error(
                            "Python integer too large to convert to NumPy int64",
                        ));
                        break;
                    }
                };
                for &physical_axis in &choices[state.next_indices[factor_index]] {
                    result[physical_axis] = result[physical_axis].wrapping_mul(factor);
                }
            }
            if factor_error.is_none() {
                output = Some(result);
                if state.next_indices.is_empty() {
                    state.exhausted = true;
                } else {
                    let mut advanced = false;
                    for index in (0..state.next_indices.len()).rev() {
                        state.next_indices[index] += 1;
                        if state.next_indices[index] < state.assignments_by_factor[index].len() {
                            advanced = true;
                            break;
                        }
                        state.next_indices[index] = 0;
                    }
                    if !advanced {
                        state.exhausted = true;
                    }
                }
            }
        }
        if let Some(error) = factor_error {
            self.failed = true;
            Some(Err(error))
        } else {
            output.map(Ok)
        }
    }
}

pub fn _enumerate_feasible_logical_axis_assignments<'a, L>(
    physical_mesh_shape: &'a [usize],
    assignment: &'a Array2<i64>,
    logical_axis_size: L,
) -> FeasibleLogicalAxisAssignments<'a>
where
    L: Into<BigInt>,
{
    FeasibleLogicalAxisAssignments {
        physical_mesh_shape,
        assignment,
        logical_axis_size: logical_axis_size.into(),
        state: None,
        failed: false,
    }
}

#[cfg(test)]
mod feasible_enumerator_tests {
    use super::*;
    use crate::_src::deprecations;

    #[test]
    fn signed_floor_divide_matches_numpy_edges() {
        assert_eq!(floor_divide_int64(i64::MIN, -1), i64::MIN);
        assert_eq!(floor_divide_int64(3, -2), -2);
        assert_eq!(floor_divide_int64(-3, 2), -2);
        assert_eq!(floor_divide_int64(3, 2), 1);
    }

    #[test]
    fn combined_floor_divide_warnings_preserve_order_and_cause() {
        let _warning_state = deprecations::test_support::WarningStateGuard::new();
        deprecations::set_warning_filter(deprecations::WarningFilter::Always);
        emit_floor_divide_warnings(true, true, false).unwrap();
        // The warning queue is process-global, so unrelated tests may append
        // their own entries; keep only this call's messages while preserving
        // their order and count.
        let warnings: Vec<_> = deprecations::take_warnings()
            .into_iter()
            .filter(|warning| warning.message.contains("in floor_divide"))
            .collect();
        assert_eq!(warnings.len(), 2);
        assert_eq!(
            warnings[0].message,
            "divide by zero encountered in floor_divide"
        );
        assert_eq!(warnings[1].message, "overflow encountered in floor_divide");

        deprecations::set_warning_filter(deprecations::WarningFilter::Error);
        let error = emit_floor_divide_warnings(true, true, false).unwrap_err();
        assert_eq!(error.class, SourceErrorClass::RuntimeWarning);
        assert!(error.cause().is_some());
    }
}
