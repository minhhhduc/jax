//! Host-array helpers from `jax._src.mesh_utils`.
//!
//! `DeviceGrid` is deliberately a small compatibility wrapper around
//! `ndarray`: the storage is shared so reshape/transpose views can observe
//! writes through one another, while advanced gathers allocate a new buffer.

use std::cell::RefCell;
use std::collections::HashSet;
use std::fmt;
use std::rc::Rc;

use ndarray::{ArrayView, Axis, IxDyn, ShapeBuilder, Slice};
use num_bigint::BigInt;

use super::core::{SourceError, SourceErrorClass};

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

    fn shape_values(&self) -> Result<Vec<BigInt>, SourceError> {
        let len = self.shape_len()?;
        (0..len).map(|index| self.shape_at(index)).collect()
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
}

impl MeshShapeInput for Vec<BigInt> {
    fn shape_len(&self) -> Result<usize, SourceError> {
        self.as_slice().shape_len()
    }

    fn shape_at(&self, index: usize) -> Result<BigInt, SourceError> {
        self.as_slice().shape_at(index)
    }
}

impl<T: MeshShapeInput + ?Sized> MeshShapeInput for &T {
    fn shape_len(&self) -> Result<usize, SourceError> {
        (**self).shape_len()
    }

    fn shape_at(&self, index: usize) -> Result<BigInt, SourceError> {
        (**self).shape_at(index)
    }

    fn shape_values(&self) -> Result<Vec<BigInt>, SourceError> {
        (**self).shape_values()
    }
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

fn value_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::ValueError, message)
}

fn empty_max_error() -> SourceError {
    value_error("max() arg is an empty sequence")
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
        length if length < 3 => Err(value_error(format!(
            "not enough values to unpack (expected 3, got {length})"
        ))),
        _ => Err(value_error("too many values to unpack (expected 3)")),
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
            .ok_or_else(|| value_error("coordinate sequence ended before captured devices"))??;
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

fn reshape_size_mismatch(values: &[BigInt], len: usize) -> SourceError {
    value_error(format!(
        "cannot reshape array of size {len} into shape {}",
        shape_tuple(values)
    ))
}

fn shape_usizes(values: &[BigInt], len: usize) -> Result<Vec<usize>, SourceError> {
    const MAX_DIMS: usize = 64;
    if values.len() > MAX_DIMS {
        return Err(value_error(format!(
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
                .map_err(|_| value_error("Maximum allowed dimension exceeded"))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut product = BigInt::from(1_u8);
    let mut unknown = None;
    let max_intp = BigInt::from(isize::MAX);
    for (index, value) in converted.iter().enumerate() {
        if value.sign() == num_bigint::Sign::Minus {
            if unknown.replace(index).is_some() {
                return Err(value_error("can only specify one unknown dimension"));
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
                value_error(format!(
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
            return Err(value_error(format!(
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
            return Err(value_error("grid shape and stride ranks differ"));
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

    pub fn strides(&self) -> &[isize] {
        &self.strides
    }

    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.shape.contains(&0)
    }

    pub fn storage_id(&self) -> *const () {
        Rc::as_ptr(&self.storage).cast()
    }

    fn validate_layout(&self) -> Result<(), SourceError> {
        let storage_len = self.storage.borrow().values.len();
        let mut element_count = 1_usize;
        for &dim in &self.shape {
            if dim > isize::MAX as usize {
                return Err(value_error("grid dimension exceeds ndarray limits"));
            }
            if dim != 0 {
                element_count = element_count
                    .checked_mul(dim)
                    .ok_or_else(|| value_error("grid shape size overflow"))?;
            }
        }
        if element_count > isize::MAX as usize || storage_len > isize::MAX as usize {
            return Err(value_error("grid layout exceeds ndarray limits"));
        }
        let mut min_offset = self.offset as i128;
        let mut max_offset = self.offset as i128;
        for (&dim, &stride) in self.shape.iter().zip(&self.strides) {
            if stride.unsigned_abs() > isize::MAX as usize {
                return Err(value_error("grid stride exceeds ndarray limits"));
            }
            let delta = (dim.saturating_sub(1) as i128)
                .checked_mul(stride as i128)
                .ok_or_else(|| value_error("grid stride span overflow"))?;
            if delta < 0 {
                min_offset = min_offset
                    .checked_add(delta)
                    .ok_or_else(|| value_error("grid stride span overflow"))?;
            } else {
                max_offset = max_offset
                    .checked_add(delta)
                    .ok_or_else(|| value_error("grid stride span overflow"))?;
            }
        }
        if (self.is_empty() && self.offset > storage_len)
            || (!self.is_empty()
                && (min_offset < 0 || max_offset < min_offset || max_offset >= storage_len as i128))
        {
            return Err(value_error("grid view exceeds its backing storage"));
        }
        if max_offset
            .checked_sub(min_offset)
            .is_none_or(|span| span > isize::MAX as i128)
        {
            return Err(value_error("grid stride span exceeds ndarray limits"));
        }
        Ok(())
    }

    fn view<'a>(&self, values: &'a [Rc<D>]) -> Result<ArrayView<'a, Rc<D>, IxDyn>, SourceError> {
        self.validate_layout()?;
        let (base_offset, encoded_strides) = self.positive_layout()?;
        if base_offset > values.len() {
            return Err(value_error("grid view offset exceeds backing storage"));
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
                    .ok_or_else(|| value_error("grid stride span overflow"))?;
                base_offset = base_offset
                    .checked_sub(delta)
                    .ok_or_else(|| value_error("grid stride span overflow"))?;
            }
            strides.push(stride.unsigned_abs());
        }
        usize::try_from(base_offset)
            .map(|offset| (offset, strides))
            .map_err(|_| value_error("grid stride span overflow"))
    }

    fn validate_mutable_layout(&self) -> Result<(), SourceError> {
        let storage = self.storage.borrow();
        let view = self.view(&storage.values)?;
        let mut seen = HashSet::new();
        for slot in view.iter() {
            if !seen.insert(Rc::as_ptr(slot)) {
                return Err(value_error("grid view has overlapping elements"));
            }
        }
        drop(storage);
        Ok(())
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
                .ok_or_else(|| value_error(format!("index {index:?} is out of bounds")))?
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
                .ok_or_else(|| value_error(format!("index {index:?} is out of bounds")))?
        };
        self.validate_mutable_layout()?;
        let old = {
            let mut storage = self.storage.borrow_mut();
            let position = storage
                .values
                .iter()
                .position(|slot| Rc::ptr_eq(slot, &target))
                .ok_or_else(|| value_error("grid index is no longer available"))?;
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
            return Err(value_error("transpose permutation has the wrong rank"));
        }
        let mut seen = vec![false; axes.len()];
        for &axis in axes {
            if axis >= axes.len() || std::mem::replace(&mut seen[axis], true) {
                return Err(value_error("transpose axes are not a permutation"));
            }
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
            return Err(value_error("gather axis is out of bounds"));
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
