//! Port of `jax/_src/mesh.py`.
//!
//! Narrowings relative to the source, all driven by the still-unported host
//! layer:
//!
//! * `Mesh.devices` is a source NumPy object array. The port stores a typed
//!   [`MeshDevices`] device list whose shape is supplied explicitly; a device
//!   is any [`MeshDevice`] provider handle.
//! * The source interning of `Mesh`/`AbstractMesh` (and therefore
//!   identity-based equality) depends on `weakref` caches; the port keeps value
//!   equality of the same fields instead, like the other translated dataclasses.
//! * The thread-local resource environment, `with mesh:` context manager,
//!   `_get_local_mesh`, `MeshAxis`/`ShardedMeshAxis` avals and the
//!   `abstract_mesh_context_manager` config state all need the config/host
//!   layers, so they remain provider boundaries rather than silent stubs.

use crate::_src::core::{source_value_error};
use std::fmt;
use std::hash::{Hash, Hasher};

use num_bigint::BigInt;

use super::core::SourceError;

/// Source `AxisType`.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum AxisType {
    Auto,
    Explicit,
    Manual,
}

impl AxisType {
    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Explicit => "Explicit",
            Self::Manual => "Manual",
        }
    }
}

impl fmt::Display for AxisType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}


/// Python tuple repr for already-rendered items (singletons keep a comma).
pub(crate) fn python_tuple<T: std::fmt::Display>(items: &[T]) -> String {
    match items {
        [] => "()".to_owned(),
        [single] => format!("({single},)"),
        items => format!(
            "({})",
            items
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn python_str_tuple(items: &[String]) -> String {
    python_tuple(
        &items
            .iter()
            .map(|item| format!("'{item}'"))
            .collect::<Vec<_>>(),
    )
}

fn axis_types_repr(axis_types: &[AxisType]) -> String {
    python_tuple(
        &axis_types
            .iter()
            .map(|axis_type| axis_type.to_string())
            .collect::<Vec<_>>(),
    )
}

/// Source `_normalize_axis_types`.
pub fn normalize_axis_types(
    axis_names: &[String],
    axis_types: Option<&[AxisType]>,
    default_axis_type: AxisType,
) -> Result<Vec<AxisType>, SourceError> {
    let axis_types = match axis_types {
        None => vec![default_axis_type; axis_names.len()],
        Some(values) => values.to_vec(),
    };
    if axis_names.len() != axis_types.len() {
        return Err(source_value_error(format!(
            "Number of axis names should match the number of axis_types. Got \
             axis_names={} and axis_types={}",
            python_str_tuple(axis_names),
            axis_types_repr(&axis_types)
        )));
    }
    Ok(axis_types)
}

/// Source `all_axis_types_match`.
pub fn all_axis_types_match(axis_types: &[AxisType], ty: AxisType) -> bool {
    !axis_types.is_empty() && axis_types.iter().all(|value| *value == ty)
}

/// Source `any_axis_types_match`.
pub fn any_axis_types_match(axis_types: &[AxisType], ty: AxisType) -> bool {
    !axis_types.is_empty() && axis_types.contains(&ty)
}

/// The shared `BaseMesh` view over axis names and axis types.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct MeshAxisMeta {
    axis_names: Vec<String>,
    axis_types: Vec<AxisType>,
}

impl MeshAxisMeta {
    pub fn new(axis_names: Vec<String>, axis_types: Vec<AxisType>) -> Self {
        Self {
            axis_names,
            axis_types,
        }
    }

    pub fn axis_names(&self) -> &[String] {
        &self.axis_names
    }

    pub fn axis_types(&self) -> &[AxisType] {
        &self.axis_types
    }

    /// Source `are_all_axes_manual`.
    pub fn are_all_axes_manual(&self) -> bool {
        all_axis_types_match(&self.axis_types, AxisType::Manual)
    }

    /// Source `are_all_axes_auto`.
    pub fn are_all_axes_auto(&self) -> bool {
        all_axis_types_match(&self.axis_types, AxisType::Auto)
    }

    /// Source `are_all_axes_explicit`.
    pub fn are_all_axes_explicit(&self) -> bool {
        all_axis_types_match(&self.axis_types, AxisType::Explicit)
    }

    /// Source `_are_all_axes_auto_or_manual`.
    pub fn are_all_axes_auto_or_manual(&self) -> bool {
        !self.axis_types.is_empty()
            && self
                .axis_types
                .iter()
                .all(|value| matches!(value, AxisType::Auto | AxisType::Manual))
    }

    /// Source `are_all_axes_explicit_or_manual`.
    pub fn are_all_axes_explicit_or_manual(&self) -> bool {
        !self.axis_types.is_empty()
            && self
                .axis_types
                .iter()
                .all(|value| matches!(value, AxisType::Explicit | AxisType::Manual))
    }

    /// Source `_any_axis_manual`.
    pub fn any_axis_manual(&self) -> bool {
        any_axis_types_match(&self.axis_types, AxisType::Manual)
    }

    /// Source `_any_axis_auto`.
    pub fn any_axis_auto(&self) -> bool {
        any_axis_types_match(&self.axis_types, AxisType::Auto)
    }

    /// Source `_any_axis_explicit`.
    pub fn any_axis_explicit(&self) -> bool {
        any_axis_types_match(&self.axis_types, AxisType::Explicit)
    }

    /// Source `_any_axis_auto_or_manual`.
    pub fn any_axis_auto_or_manual(&self) -> bool {
        !self.axis_types.is_empty()
            && self
                .axis_types
                .iter()
                .any(|value| matches!(value, AxisType::Auto | AxisType::Manual))
    }

    /// Source `auto_axes`.
    pub fn auto_axes(&self) -> Vec<String> {
        self.axes_of_type(AxisType::Auto)
    }

    /// Source `explicit_axes`.
    pub fn explicit_axes(&self) -> Vec<String> {
        self.axes_of_type(AxisType::Explicit)
    }

    /// Source `manual_axes`.
    pub fn manual_axes(&self) -> Vec<String> {
        self.axes_of_type(AxisType::Manual)
    }

    fn axes_of_type(&self, ty: AxisType) -> Vec<String> {
        self.axis_names
            .iter()
            .zip(self.axis_types.iter())
            .filter(|(_, axis_type)| **axis_type == ty)
            .map(|(name, _)| name.clone())
            .collect()
    }

    /// Source `_name_to_type`.
    pub fn name_to_type(&self) -> Vec<(String, AxisType)> {
        self.axis_names
            .iter()
            .cloned()
            .zip(self.axis_types.iter().copied())
            .collect()
    }

    /// Source `axes`.
    pub fn axes(&self) -> &[String] {
        &self.axis_names
    }
}

/// Source `AbstractDevice`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct AbstractDevice {
    pub device_kind: String,
    pub num_cores: Option<BigInt>,
    pub platform: String,
}

impl AbstractDevice {
    pub fn new(
        device_kind: impl Into<String>,
        num_cores: Option<BigInt>,
        platform: impl Into<String>,
    ) -> Self {
        Self {
            device_kind: device_kind.into(),
            num_cores,
            platform: platform.into(),
        }
    }

    /// Source `_repr`.
    pub fn repr_fields(&self) -> String {
        format!(
            "device_kind={}, num_cores={}, platform={}",
            self.device_kind,
            match &self.num_cores {
                Some(value) => value.to_string(),
                None => "None".to_owned(),
            },
            self.platform
        )
    }
}

impl fmt::Display for AbstractDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AbstractDevice({})", self.repr_fields())
    }
}

/// Source device attributes read by `Mesh`/`abstract_device_from`.
pub trait MeshDevice {
    fn id(&self) -> BigInt;
    fn platform(&self) -> String;
    fn process_index(&self) -> BigInt;
    /// Source `d.process_index == d.client.process_index()`.
    fn is_local(&self) -> bool;
    fn device_kind(&self) -> String;
    /// Source `getattr(device, 'num_cores'|'core_count', None)` by platform.
    fn num_cores(&self) -> Option<BigInt>;
}

/// Source `abstract_device_from`.
pub fn abstract_device_from<D: MeshDevice>(device: Option<&D>) -> Option<AbstractDevice> {
    let device = device?;
    let platform = device.platform();
    let num_cores = if platform == "tpu" || platform == "gpu" {
        device.num_cores()
    } else {
        None
    };
    Some(AbstractDevice {
        device_kind: device.device_kind(),
        num_cores,
        platform,
    })
}

/// Source `_HashableDeviceArray`: a dense device grid with identity fields.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MeshDevices<D> {
    shape: Vec<usize>,
    devices: Vec<D>,
}

impl<D> MeshDevices<D> {
    /// Build a dense device grid. `shape` is the source `devices.shape`.
    pub fn new(shape: Vec<usize>, devices: Vec<D>) -> Result<Self, SourceError> {
        let expected = shape.iter().try_fold(1usize, |size, &dimension| {
            size.checked_mul(dimension)
                .ok_or_else(|| source_value_error("Mesh device array shape overflows usize"))
        })?;
        if expected != devices.len() {
            return Err(source_value_error(format!(
                "Mesh device array shape {shape:?} does not match the {} supplied devices",
                devices.len()
            )));
        }
        Ok(Self { shape, devices })
    }

    /// A flat device list, which NumPy reports as a one-dimensional array.
    pub fn flat(devices: Vec<D>) -> Self {
        Self {
            shape: vec![devices.len()],
            devices,
        }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn devices(&self) -> &[D] {
        &self.devices
    }

    pub fn size(&self) -> usize {
        self.devices.len()
    }
}

impl<D: MeshDevice> MeshDevices<D> {
    pub fn local_devices(&self) -> Vec<&D> {
        self.devices
            .iter()
            .filter(|device| device.is_local())
            .collect()
    }

    pub fn device_ids(&self) -> Vec<BigInt> {
        self.devices.iter().map(MeshDevice::id).collect()
    }
}

impl<D: Hash> Hash for MeshDevices<D> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.shape.hash(state);
        self.devices.hash(state);
    }
}

/// Source `Mesh`: a dense grid of concrete devices named by resource axes.
#[derive(Clone, Debug)]
pub struct Mesh<D> {
    devices: MeshDevices<D>,
    meta: MeshAxisMeta,
    size: usize,
    /// The source empty mesh holds a single `None` device in a rank-0 array.
    empty: bool,
}

impl<D: MeshDevice> Mesh<D> {
    /// Source `Mesh.__new__`.
    pub fn new(
        devices: MeshDevices<D>,
        axis_names: Vec<String>,
        axis_types: Option<&[AxisType]>,
    ) -> Result<Self, SourceError> {
        if devices.shape().len() != axis_names.len() {
            return Err(source_value_error(format!(
                "Mesh requires the ndim of its first argument (`devices`) to equal \
                 the length of its second argument (`axis_names`), but got \
                 devices.ndim == {} and len(axis_names) == {}.",
                devices.shape().len(),
                axis_names.len()
            )));
        }
        let axis_types = normalize_axis_types(&axis_names, axis_types, AxisType::Auto)?;
        let size = devices.size();
        Ok(Self {
            devices,
            meta: MeshAxisMeta::new(axis_names, axis_types),
            size,
            empty: false,
        })
    }

    /// Source `empty_concrete_mesh`.
    pub fn empty_concrete_mesh() -> Self
    where
        D: Clone,
    {
        Self {
            devices: MeshDevices {
                shape: Vec::new(),
                devices: Vec::new(),
            },
            meta: MeshAxisMeta::new(Vec::new(), Vec::new()),
            size: 0,
            empty: true,
        }
    }
}

impl<D> Mesh<D> {
    pub fn meta(&self) -> &MeshAxisMeta {
        &self.meta
    }

    pub fn axis_names(&self) -> &[String] {
        self.meta.axis_names()
    }

    pub fn axis_types(&self) -> &[AxisType] {
        self.meta.axis_types()
    }

    pub fn devices(&self) -> &MeshDevices<D> {
        &self.devices
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// Source `empty`.
    pub fn empty(&self) -> bool {
        self.size == 0
    }

    /// Source `is_scalar`.
    pub fn is_scalar(&self) -> bool {
        self.size == 1 && self.axis_names().is_empty()
    }

    /// Source `axis_sizes` (`devices.shape`).
    pub fn axis_sizes(&self) -> &[usize] {
        self.devices.shape()
    }

    /// Source `shape_tuple`.
    pub fn shape_tuple(&self) -> Vec<(String, usize)> {
        self.axis_names()
            .iter()
            .cloned()
            .zip(self.axis_sizes().iter().copied())
            .collect()
    }

    /// Source `shape` (`OrderedDict` over `shape_tuple`).
    pub fn shape(&self) -> Vec<(String, usize)> {
        self.shape_tuple()
    }

    /// Source `update`.
    pub fn update(
        &self,
        devices: Option<MeshDevices<D>>,
        axis_names: Option<Vec<String>>,
        axis_types: Option<Vec<AxisType>>,
    ) -> Result<Self, SourceError>
    where
        D: MeshDevice + Clone,
    {
        let axis_types = axis_types.unwrap_or_else(|| self.axis_types().to_vec());
        Self::new(
            devices.unwrap_or_else(|| self.devices.clone()),
            axis_names.unwrap_or_else(|| self.axis_names().to_vec()),
            Some(&axis_types),
        )
    }

    /// Source `__repr__`.
    pub fn repr(&self) -> String {
        if self.empty() {
            return "Mesh(axis_sizes=(), axis_names=())".to_owned();
        }
        let sizes = python_tuple(
            &self
                .axis_sizes()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
        );
        format!(
            "Mesh(axis_sizes={sizes}, axis_names={}, axis_types={})",
            python_str_tuple(self.axis_names()),
            axis_types_repr(self.axis_types())
        )
    }
}

impl<D: MeshDevice> Mesh<D> {
    /// Source `abstract_mesh`.
    pub fn abstract_mesh(&self) -> AbstractMesh {
        if self.axis_names().is_empty() {
            return AbstractMesh::empty_abstract_mesh();
        }
        let axis_sizes: Vec<BigInt> = self
            .axis_sizes()
            .iter()
            .map(|size| BigInt::from(*size))
            .collect();
        AbstractMesh::new(
            axis_sizes,
            self.axis_names().to_vec(),
            Some(self.axis_types()),
            abstract_device_from(self.devices.devices().first()),
        )
        .expect("abstract mesh reuses validated axis names")
    }

    /// Source `local_devices`.
    pub fn local_devices(&self) -> Vec<&D> {
        self.devices.local_devices()
    }

    /// Return the smallest contiguous device subcube for one process.
    pub fn local_mesh_for_process(&self, process_index: &BigInt) -> Result<Self, SourceError>
    where
        D: Clone,
    {
        if self.empty() {
            return Ok(self.clone());
        }
        let shape = self.axis_sizes();
        let mut strides = vec![1; shape.len()];
        let mut stride = 1usize;
        for axis in (0..shape.len()).rev() {
            strides[axis] = stride;
            stride = stride
                .checked_mul(shape[axis])
                .ok_or_else(|| source_value_error("mesh shape overflows usize"))?;
        }

        let mut bounds: Option<(Vec<usize>, Vec<usize>)> = None;
        for (index, device) in self.flat_devices().iter().enumerate() {
            if device.process_index() != *process_index {
                continue;
            }
            let coordinates = shape
                .iter()
                .enumerate()
                .map(|(axis, size)| (index / strides[axis]) % size)
                .collect::<Vec<_>>();
            if let Some((lower, upper)) = &mut bounds {
                for axis in 0..shape.len() {
                    lower[axis] = lower[axis].min(coordinates[axis]);
                    upper[axis] = upper[axis].max(coordinates[axis]);
                }
            } else {
                bounds = Some((coordinates.clone(), coordinates));
            }
        }
        let Some((lower, upper)) = bounds else {
            return Err(source_value_error("no devices belong to the requested process"));
        };
        let local_shape = lower
            .iter()
            .zip(&upper)
            .map(|(start, end)| end - start + 1)
            .collect::<Vec<_>>();
        let local_size = local_shape.iter().try_fold(1usize, |size, dim| {
            size.checked_mul(*dim)
                .ok_or_else(|| source_value_error("local mesh shape overflows usize"))
        })?;
        let mut local_strides = vec![1; local_shape.len()];
        let mut local_stride = 1usize;
        for axis in (0..local_shape.len()).rev() {
            local_strides[axis] = local_stride;
            local_stride = local_stride
                .checked_mul(local_shape[axis])
                .ok_or_else(|| source_value_error("local mesh shape overflows usize"))?;
        }
        let contiguous_error = || {
            source_value_error(
                "When passing host local inputs to pjit, devices connected to a single host must form a contiguous subcube of the global device mesh",
            )
        };
        let mut local_devices = Vec::with_capacity(local_size);
        for local_index in 0..local_size {
            let source_index = (0..shape.len()).try_fold(0usize, |index, axis| {
                let coordinate = (local_index / local_strides[axis]) % local_shape[axis];
                index
                    .checked_add((lower[axis] + coordinate) * strides[axis])
                    .ok_or_else(|| source_value_error("mesh device index overflows usize"))
            })?;
            let device = self
                .flat_devices()
                .get(source_index)
                .ok_or_else(contiguous_error)?;
            if device.process_index() != *process_index {
                return Err(contiguous_error());
            }
            local_devices.push(device.clone());
        }
        Self::new(
            MeshDevices::new(local_shape, local_devices)?,
            self.axis_names().to_vec(),
            Some(self.axis_types()),
        )
    }

    /// Source `is_multi_process`.
    pub fn is_multi_process(&self) -> bool {
        self.devices.size() != self.local_devices().len()
    }

    /// Source `device_ids`.
    pub fn device_ids(&self) -> Vec<BigInt> {
        assert!(!self.empty(), "empty mesh has no device ids");
        self.devices.device_ids()
    }

    /// Source `_flat_devices_tuple`.
    pub fn flat_devices(&self) -> &[D] {
        self.devices.devices()
    }
}

impl<D> fmt::Display for Mesh<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.empty() {
            return f.write_str("Mesh()");
        }
        let axes = self
            .shape_tuple()
            .iter()
            .map(|(name, size)| format!("'{name}': {size}"))
            .collect::<Vec<_>>()
            .join(", ");
        write!(
            f,
            "Mesh({axes}, axis_types={})",
            axis_types_repr(self.axis_types())
        )
    }
}

impl<D: PartialEq> PartialEq for Mesh<D> {
    fn eq(&self, other: &Self) -> bool {
        self.empty == other.empty
            && self.size == other.size
            && self.meta == other.meta
            && self.devices == other.devices
    }
}

impl<D: Eq> Eq for Mesh<D> {}

/// Source `AbstractMesh`: axis names and sizes without concrete devices.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct AbstractMesh {
    axis_sizes: Vec<BigInt>,
    meta: MeshAxisMeta,
    abstract_device: Option<AbstractDevice>,
    size: BigInt,
}

impl AbstractMesh {
    /// Source `AbstractMesh.__new__`.
    pub fn new(
        axis_sizes: Vec<BigInt>,
        axis_names: Vec<String>,
        axis_types: Option<&[AxisType]>,
        abstract_device: Option<AbstractDevice>,
    ) -> Result<Self, SourceError> {
        let axis_types = normalize_axis_types(&axis_names, axis_types, AxisType::Explicit)?;
        let size = if axis_sizes.is_empty() {
            BigInt::from(0)
        } else {
            axis_sizes.iter().product()
        };
        Ok(Self {
            axis_sizes,
            meta: MeshAxisMeta::new(axis_names, axis_types),
            abstract_device,
            size,
        })
    }

    /// Source `empty_abstract_mesh`.
    pub fn empty_abstract_mesh() -> Self {
        Self {
            axis_sizes: Vec::new(),
            meta: MeshAxisMeta::new(Vec::new(), Vec::new()),
            abstract_device: None,
            size: BigInt::from(0),
        }
    }

    /// Source `update`.
    pub fn update(
        &self,
        axis_sizes: Option<Vec<BigInt>>,
        axis_names: Option<Vec<String>>,
        axis_types: Option<Vec<AxisType>>,
        abstract_device: Option<Option<AbstractDevice>>,
    ) -> Result<Self, SourceError> {
        let axis_sizes = axis_sizes.unwrap_or_else(|| self.axis_sizes.clone());
        let axis_names = axis_names.unwrap_or_else(|| self.axis_names().to_vec());
        let abstract_device = abstract_device.unwrap_or_else(|| self.abstract_device.clone());
        let axis_types = axis_types.unwrap_or_else(|| self.axis_types().to_vec());
        Self::new(axis_sizes, axis_names, Some(&axis_types), abstract_device)
    }

    /// Source `update_axis_types`.
    pub fn update_axis_types(
        &self,
        name_to_type: &[(String, AxisType)],
    ) -> Result<Self, SourceError> {
        let axis_types = self
            .axis_names()
            .iter()
            .zip(self.axis_types().iter())
            .map(|(name, current)| {
                name_to_type
                    .iter()
                    .find(|(candidate, _)| candidate == name)
                    .map(|(_, ty)| *ty)
                    .unwrap_or(*current)
            })
            .collect();
        self.update(None, None, Some(axis_types), None)
    }

    /// Validate the source `use_abstract_mesh` context swap before changing
    /// the thread-local mesh.
    pub fn validate_context_swap(&self, next: &Self) -> Result<(), SourceError> {
        if !self.empty() && !next.empty() && self.size != next.size {
            return Err(source_value_error(format!(
                "use_abstract_mesh cannot change the size of the mesh. Got new mesh: {next}"
            )));
        }
        Ok(())
    }

    pub fn meta(&self) -> &MeshAxisMeta {
        &self.meta
    }

    pub fn axis_names(&self) -> &[String] {
        self.meta.axis_names()
    }

    pub fn axis_types(&self) -> &[AxisType] {
        self.meta.axis_types()
    }

    pub fn axis_sizes(&self) -> &[BigInt] {
        &self.axis_sizes
    }

    pub fn abstract_device(&self) -> Option<&AbstractDevice> {
        self.abstract_device.as_ref()
    }

    /// Source `size`.
    pub fn size(&self) -> &BigInt {
        &self.size
    }

    /// Source `empty`.
    pub fn empty(&self) -> bool {
        self.size == BigInt::from(0)
    }

    /// Source `abstract_mesh` (itself).
    pub fn abstract_mesh(&self) -> &Self {
        self
    }

    /// Source `shape_tuple`, including `safe_zip`'s strict length check.
    pub fn shape_tuple(&self) -> Result<Vec<(String, BigInt)>, SourceError> {
        if self.axis_names().len() != self.axis_sizes().len() {
            return Err(source_value_error("zip() argument 2 is shorter than argument 1"));
        }
        Ok(self
            .axis_names()
            .iter()
            .cloned()
            .zip(self.axis_sizes().iter().cloned())
            .collect())
    }

    /// Source `shape` (`OrderedDict` over `shape_tuple`).
    pub fn shape(&self) -> Result<Vec<(String, BigInt)>, SourceError> {
        self.shape_tuple()
    }

    /// Source `devices`; `AbstractMesh` never carries devices.
    pub fn devices_error(&self) -> SourceError {
        abstract_mesh_value_error("devices")
    }

    /// Source `device_ids`.
    pub fn device_ids_error(&self) -> SourceError {
        abstract_mesh_value_error("device_ids")
    }

    /// Source `is_multi_process`.
    pub fn is_multi_process_error(&self) -> SourceError {
        abstract_mesh_value_error("is_multi_process")
    }

    /// Source `local_devices`.
    pub fn local_devices_error(&self) -> SourceError {
        abstract_mesh_value_error("local_devices")
    }

    /// Source `local_mesh`.
    pub fn local_mesh_error(&self) -> SourceError {
        abstract_mesh_value_error("local_mesh")
    }

    /// Source `__enter__`.
    pub fn enter_error(&self) -> SourceError {
        abstract_mesh_value_error("__enter__")
    }

    /// Source `__exit__`.
    pub fn exit_error(&self) -> SourceError {
        abstract_mesh_value_error("__exit__")
    }
}

impl fmt::Display for AbstractMesh {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mesh_repr = match self.shape_tuple() {
            Ok(shape) if !shape.is_empty() => shape
                .iter()
                .map(|(name, size)| format!("'{name}': {size}"))
                .collect::<Vec<_>>()
                .join(", "),
            _ => "()".to_owned(),
        };
        let abstract_device = match &self.abstract_device {
            None => String::new(),
            Some(device) => format!(", {}", device.repr_fields()),
        };
        write!(
            f,
            "AbstractMesh({mesh_repr}, axis_types={}{abstract_device})",
            axis_types_repr(self.axis_types())
        )
    }
}

/// Source `_raise_value_error`.
fn abstract_mesh_value_error(name: &str) -> SourceError {
    source_value_error(format!("AbstractMesh does not implement {name}"))
}
