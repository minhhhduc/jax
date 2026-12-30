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

mod feasible_enumerator;
mod hybrid_torus;
mod tpu_mesh;

pub use self::feasible_enumerator::*;
pub use self::hybrid_torus::*;
pub use self::tpu_mesh::*;
use self::tpu_mesh::{
    HandlerDispatch, PhysicalPopulation, bigint_product, numpy_population_product,
    physical_population_equals_bigint, physical_populations_equal, physical_tuple,
    registry_dispatch, source_list, source_physical_tuple,
};
