//! Host-array helpers from `jax._src.mesh_utils`.
//!
//! `DeviceGrid` is deliberately a small compatibility wrapper around
//! `ndarray`: the storage is shared so reshape/transpose views can observe
//! writes through one another, while advanced gathers allocate a new buffer.

use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;

use ndarray::{ArrayView, Axis, IxDyn, ShapeBuilder};
use num_bigint::BigInt;

use super::core::{SourceError, SourceErrorClass};

pub const _TRAY_RING_ORDER: &[usize; 8] = &[0, 1, 2, 3, 6, 7, 4, 5];
#[allow(non_upper_case_globals)]
pub const _TRAY_2x2_RING_ORDER: &[usize; 4] = &[0, 1, 3, 2];

struct GridStorage<D> {
    values: Vec<D>,
}

/// A typed host device grid with shared, view-aware storage.
pub struct DeviceGrid<D> {
    storage: Rc<RefCell<GridStorage<D>>>,
    offset: usize,
    shape: Vec<usize>,
    strides: Vec<usize>,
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
        Ok(self.len())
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

fn value_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::ValueError, message)
}

fn shape_usizes(values: &[BigInt], len: usize) -> Result<Vec<usize>, SourceError> {
    let mut product = BigInt::from(1_u8);
    for value in values {
        if value.sign() == num_bigint::Sign::Minus {
            return Err(value_error(format!(
                "negative dimensions are not allowed: {value}"
            )));
        }
        product *= value;
    }
    if product != BigInt::from(len) {
        return Err(value_error(format!(
            "cannot reshape array of size {len} into shape {values:?}"
        )));
    }
    values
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

fn c_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1_usize; shape.len()];
    for index in (0..shape.len()).rev().skip(1) {
        strides[index] = strides[index + 1].saturating_mul(shape[index + 1]);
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
            storage: Rc::new(RefCell::new(GridStorage { values })),
            offset: 0,
            shape: shape.to_vec(),
            strides: c_strides(shape),
        };
        grid.validate_layout()?;
        Ok(grid)
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn storage_id(&self) -> *const () {
        Rc::as_ptr(&self.storage).cast()
    }

    fn validate_layout(&self) -> Result<(), SourceError> {
        let storage_len = self.storage.borrow().values.len();
        let max_offset = self.shape.iter().zip(&self.strides).try_fold(
            self.offset,
            |offset, (&dim, &stride)| {
                if dim == 0 {
                    Some(offset)
                } else {
                    offset.checked_add((dim - 1).checked_mul(stride)?)
                }
            },
        );
        if max_offset.is_none_or(|offset| offset >= storage_len && !self.is_empty()) {
            return Err(value_error("grid view exceeds its backing storage"));
        }
        Ok(())
    }

    fn view<'a>(&self, values: &'a [D]) -> Result<ArrayView<'a, D, IxDyn>, SourceError> {
        let values = values
            .get(self.offset..)
            .ok_or_else(|| value_error("grid offset exceeds backing storage"))?;
        ArrayView::from_shape(IxDyn(&self.shape).strides(IxDyn(&self.strides)), values)
            .map_err(|error| value_error(error.to_string()))
    }

    fn logical_offset(&self, index: &[usize]) -> Result<usize, SourceError> {
        if index.len() != self.shape.len()
            || index
                .iter()
                .zip(&self.shape)
                .any(|(&item, &dim)| item >= dim)
        {
            return Err(value_error(format!("index {index:?} is out of bounds")));
        }
        index
            .iter()
            .zip(&self.strides)
            .try_fold(self.offset, |offset, (&item, &stride)| {
                offset
                    .checked_add(
                        item.checked_mul(stride)
                            .ok_or_else(|| value_error("index overflow"))?,
                    )
                    .ok_or_else(|| value_error("index overflow"))
            })
    }

    pub fn get(&self, index: &[usize]) -> Result<D, SourceError>
    where
        D: Clone,
    {
        let offset = self.logical_offset(index)?;
        self.storage
            .borrow()
            .values
            .get(offset)
            .cloned()
            .ok_or_else(|| value_error("index exceeds backing storage"))
    }

    pub fn set(&self, index: &[usize], value: D) -> Result<(), SourceError> {
        let offset = self.logical_offset(index)?;
        let mut storage = self.storage.borrow_mut();
        *storage
            .values
            .get_mut(offset)
            .ok_or_else(|| value_error("index exceeds backing storage"))? = value;
        Ok(())
    }

    pub fn to_vec(&self) -> Result<Vec<D>, SourceError>
    where
        D: Clone,
    {
        let storage = self.storage.borrow();
        Ok(self.view(&storage.values)?.iter().cloned().collect())
    }

    pub fn reshape<S: MeshShapeInput + ?Sized>(&self, shape: &S) -> Result<Self, SourceError>
    where
        D: Clone,
    {
        let requested = shape_usizes(&shape.shape_values()?, self.len())?;
        let storage = self.storage.borrow();
        let view = self.view(&storage.values)?;
        let values = view.iter().cloned().collect::<Vec<_>>();
        if let Ok(reshaped) = view.into_shape_with_order(IxDyn(&requested)) {
            let strides = reshaped
                .strides()
                .iter()
                .map(|&stride| {
                    usize::try_from(stride).map_err(|_| value_error("negative grid stride"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            return Ok(Self {
                storage: Rc::clone(&self.storage),
                offset: self.offset,
                shape: requested,
                strides,
            });
        }
        drop(storage);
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
        let strides = transposed
            .strides()
            .iter()
            .map(|&stride| usize::try_from(stride).map_err(|_| value_error("negative grid stride")))
            .collect::<Result<Vec<_>, _>>()?;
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
        if axis >= self.shape.len() {
            return Err(value_error("gather axis is out of bounds"));
        }
        if indices.iter().any(|&index| index >= self.shape[axis]) {
            return Err(value_error("gather index is out of bounds"));
        }
        let storage = self.storage.borrow();
        let selected = self.view(&storage.values)?.select(Axis(axis), indices);
        let shape = selected.shape().to_vec();
        let values = selected.iter().cloned().collect();
        drop(storage);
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
        return Err(value_error("tuple index out of range"));
    }
    let last = mesh_shape.shape_at(shape_len - 1)?;
    let device_mesh = devices.as_device_grid()?.reshape(mesh_shape)?;
    if last == BigInt::from(8_u8) {
        device_mesh.gather_axis(device_mesh.shape().len() - 1, &_TRAY_RING_ORDER[..])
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
